"""
Tests for the cavity-response solvers.

Both ``cavity_response_sparse_matrix`` and
``cavity_response_sparse_matrix_second_order`` live in
``blond.physics.feedbacks.cavity_solvers``.

Both :func:`cavity_response_sparse_matrix` (forward Euler, left-endpoint drive)
and :func:`cavity_response_sparse_matrix_second_order` (trapezoidal /
Crank-Nicolson) integrate the same cavity-envelope ODE and converge to the same
induced voltage. The first is ``O(dt)`` accurate, the second ``O(dt^2)``, so at
coarse profile binning the second-order solver is far closer to the
(essentially exact) multi-turn resonator convolution.

The solvers are driven directly on a static profile -- no ``Beam`` tracking and
no full ``Simulation`` -- with small mock objects.
"""

import os
import unittest
import warnings
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np

from blond import Resonators, StaticProfile, WakeField, backend, mu_minus
from blond.generals.cupy_.no_cupy_import import copy_to_cpu
from blond.physics.feedbacks.beam_current import rf_beam_current
from blond.physics.feedbacks.cavity_feedback import IQCavityFeedbackCoarseGrid
from blond.physics.feedbacks.cavity_solvers import (
    cavity_response_sparse_matrix,
    cavity_response_sparse_matrix_second_order,
)
from blond.physics.impedances.solvers import MultiPassResonatorSolver
from blond.testing.backend_testing import BLonDTestCase

# Package-relative imports: the dirs above ``mucol`` have no __init__.py, so
# these test helpers are not importable by an absolute path under pytest.
from .stubs import StubBeam, StubRFStation
from .support import (
    lab_frame_voltage,
    rel_err,
)

DEBUG_PLOT = False


class TestCavityResponseSolverConvergence(BLonDTestCase):
    """First-order (Euler) vs second-order (Crank-Nicolson) cavity response."""

    def setUp(self):
        """Set up mucol RCS1-like single-cavity parameters."""
        self.R_over_Q = 518.0
        self.Q_L = 1.29e6
        self.t_rf = 1.0e-9
        self.omega_rf = 2.0 * np.pi / self.t_rf
        self.f_res = 1.0 / self.t_rf
        self.circumference = 5990.0
        self.intensity = 2.7e12

    def _smooth_profile(self, n_slices: int) -> StaticProfile:
        """
        A smooth Gaussian bunch on ``n_slices`` bins, with zeroed edges.

        Parameters
        ----------
        n_slices
            Number of profile bins.

        Returns
        -------
        StaticProfile
            Gaussian bunch profile with zeroed leading/trailing bins.
        """
        profile = StaticProfile.from_rad(
            np.pi * 1.5, np.pi * 4.5, n_slices, self.t_rf
        )
        t = copy_to_cpu(profile.hist_x)
        t0 = 0.5 * (t[0] + t[-1])
        hist_y = np.exp(-0.5 * ((t - t0) / (0.08 * self.t_rf)) ** 2)

        # zero edges
        hist_y[:5] = 0.0
        hist_y[-5:] = 0.0
        profile.hist_y[:] = backend.array(hist_y, dtype=backend.float)
        profile.hist_y_to_density_factor = 1.0 / np.sum(hist_y)
        return profile

    def _calculate_induced_voltage(
        self,
        n_slices: int,
        method: Literal["convolution", "first_order", "second_order"],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Induced voltage on ``n_slices`` bins; ``method`` selects the solver.

        ``method`` selects the model: ``"convolution"`` (multi-turn resonator
        convolution), ``"first_order"`` (forward-Euler cavity response) or
        ``"second_order"`` (Crank-Nicolson cavity response).

        Parameters
        ----------
        n_slices
            Number of profile bins.
        method
            Solver to use: ``"convolution"``, ``"first_order"`` or
            ``"second_order"``.

        Returns
        -------
        voltage
            Lab-frame induced voltage on the profile's fine grid.
        hist_x
            Bin-center time base of the profile.
        """
        profile = self._smooth_profile(n_slices)
        t = copy_to_cpu(profile.hist_x)
        stub_beam = StubBeam(self.intensity)

        if method == "convolution":
            solver = MultiPassResonatorSolver(decay_fraction_threshold=1e-12)
            wakefield = WakeField(
                sources=(
                    Resonators(self.R_over_Q * self.Q_L, self.f_res, self.Q_L),
                ),
                solver=solver,
                profile=profile,
                parent_rf_station=StubRFStation(self.omega_rf),
            )
            solver._parent_wakefield = wakefield
            solver._circumference = self.circumference
            solver._maximum_storage_time = 1.0
            solver._last_reference_time = -np.finfo(float).eps
            return copy_to_cpu(solver.calc_induced_voltage(stub_beam)), t

        charges = rf_beam_current(
            beam=stub_beam,
            profile=profile,
            omega_c=self.omega_rf,
            use_lowpass_filter=False,
            dT=0.0,
        )
        solver_fn = {
            "first_order": cavity_response_sparse_matrix,
            "second_order": cavity_response_sparse_matrix_second_order,
        }[method]
        v_ant = solver_fn(
            I_beam=charges
            / profile.hist_step,  # TODO: refactor to include in beam_current calculation
            I_gen=np.zeros(n_slices, dtype=complex),
            V_ant_init=0.0,
            I_gen_init=0.0,
            omega_times_dt=self.omega_rf * profile.hist_step,
            R_over_Q=self.R_over_Q,
            Q_L=self.Q_L,
            relative_detuning=0.0,
        )
        return lab_frame_voltage(v_ant, self.omega_rf, t), t

    def _plot_convergence(self):
        """
        Save a debug plot of solver convergence and low-binning residuals.

        Disabled by default. Enable by setting the module-level
        ``support.DEBUG_PLOTS`` constant to ``"save"`` (write a PNG) or
        ``"show"`` (also open an interactive window).

        Left panel: relative error vs a high-resolution truth as a function of
        the bin count, for forward Euler and Crank-Nicolson, with reference
        ``1/n`` and ``1/n^2`` slopes. Right panel: the residual against the
        convolution solver at coarse binning, showing Euler's systematic bump
        and the near-zero Crank-Nicolson residual.
        """
        v_truth, t_truth = self._calculate_induced_voltage(
            8192, "second_order"
        )
        n_bins = np.array([128, 256, 512, 1024, 2048, 4096])
        err_first_order, err_second_order = [], []
        for n in n_bins:
            v_first_order, t = self._calculate_induced_voltage(
                n, "first_order"
            )
            v_second_order, _ = self._calculate_induced_voltage(
                n, "second_order"
            )
            truth = np.interp(t, t_truth, v_truth)
            err_first_order.append(rel_err(v_first_order, truth))
            err_second_order.append(rel_err(v_second_order, truth))
        err_first_order = np.array(err_first_order)
        err_second_order = np.array(err_second_order)

        n_lo = 256
        v_convolution, t_lo = self._calculate_induced_voltage(
            n_lo, "convolution"
        )
        v_first_order_lo, _ = self._calculate_induced_voltage(
            n_lo, "first_order"
        )
        v_second_order_lo, _ = self._calculate_induced_voltage(
            n_lo, "second_order"
        )
        peak = np.max(np.abs(v_convolution))

        fig, (ax_conv, ax_res) = plt.subplots(1, 2, figsize=(11, 4.5))
        fig.suptitle("Cavity-response solver: Euler vs Crank-Nicolson")
        ax_conv.loglog(
            n_bins,
            err_first_order,
            "o-",
            color="C0",
            label="forward Euler (1st order)",
        )
        ax_conv.loglog(
            n_bins,
            err_second_order,
            "s-",
            color="C1",
            label="Crank-Nicolson (2nd order)",
        )
        ref_first = err_first_order[0] * n_bins[0] / n_bins
        ref_second = err_second_order[0] * (n_bins[0] / n_bins) ** 2
        ax_conv.loglog(
            n_bins, ref_first, "k--", lw=0.8, label=r"$\propto 1/n$"
        )
        ax_conv.loglog(
            n_bins, ref_second, "k:", lw=0.8, label=r"$\propto 1/n^2$"
        )
        ax_conv.set_xlabel("profile bins")
        ax_conv.set_ylabel("rel. error vs truth")
        ax_conv.legend(loc="best")
        ax_conv.grid(True, which="both", alpha=0.3)

        residual_first = (v_first_order_lo - v_convolution) / peak * 100
        residual_second = (v_second_order_lo - v_convolution) / peak * 100
        ax_res.plot(
            t_lo * 1e9, residual_first, color="C0", label="Euler - convolution"
        )
        ax_res.plot(
            t_lo * 1e9,
            residual_second,
            color="C1",
            label="Crank-Nicolson - convolution",
        )
        ax_res.set_xlabel("time [ns]")
        ax_res.set_ylabel("residual [% of peak]")
        ax_res.set_title(f"residual vs convolution at {n_lo} bins")
        ax_res.legend(loc="best")
        ax_res.grid(True, alpha=0.3)

        fig.tight_layout()

        # Debug-save next to this test file (not the repo root); needs ``import os``:
        # plt.savefig(
        #     os.path.join(os.path.dirname(__file__), "residual_vs_convolution.png"),
        #     dpi=200, bbox_inches="tight",
        # )
        plt.show()

    def test_second_order_more_accurate_at_low_binning(self):
        """At coarse binning the CN solver beats Euler by orders of magnitude."""
        n = 256
        v_convolution, _ = self._calculate_induced_voltage(n, "convolution")
        v_first_order, _ = self._calculate_induced_voltage(n, "first_order")
        v_second_order, _ = self._calculate_induced_voltage(n, "second_order")

        err_first_order = rel_err(v_first_order, v_convolution)
        err_second_order = rel_err(v_second_order, v_convolution)

        # Euler is ~1 % here; CN agrees with the convolution far better.
        self.assertGreater(err_first_order, 1e-3)
        self.assertLess(err_second_order, err_first_order / 50.0)

    def test_solver_convergence_orders(self):
        """Euler converges at first order, Crank-Nicolson at second order."""
        # Debug plot (opt-in) before the assertions.
        if DEBUG_PLOT:
            self._plot_convergence()

        # High-resolution truth (the second-order solver on a fine grid).
        v_truth, t_truth = self._calculate_induced_voltage(
            8192, "second_order"
        )

        def err(method, n):
            v, t = self._calculate_induced_voltage(n, method)
            return rel_err(v, np.interp(t, t_truth, v_truth))

        # Error ratio when halving the bin size: ~2 for 1st order, ~4 for 2nd.
        first_order_ratio = err("first_order", 256) / err("first_order", 512)
        second_order_ratio = err("second_order", 256) / err(
            "second_order", 512
        )

        # 1.7 < error_ratio_first_order < 2.5 --> should be 2 (linear)
        self.assertGreater(first_order_ratio, 1.7)
        self.assertLess(first_order_ratio, 2.5)

        # 3.0 < error_ratio_first_order < 4.5 --> should be 4 (quadratic)
        self.assertGreater(second_order_ratio, 3.0)
        self.assertLess(second_order_ratio, 4.5)

    def test_solvers_agree_as_predicted_by_convergence_rate(self):
        """
        The two helpers agree to within their (first-order) convergence gap.

        Both functions integrate the *same* cavity ODE, so the difference
        between their outputs is the difference of their truncation errors.
        The second-order solver is far more accurate, so that difference is
        dominated by the Euler error and is therefore ``O(dt)``: small at fine
        binning, and halving each time the bin count doubles. We check both the
        magnitude and that first-order scaling -- i.e. the two solvers are
        exactly as similar as the convergence rate predicts.
        """

        def rel_diff(n):
            v_first_order, _ = self._calculate_induced_voltage(
                n, "first_order"
            )
            v_second_order, _ = self._calculate_induced_voltage(
                n, "second_order"
            )
            return rel_err(v_first_order, v_second_order)

        diff_256 = rel_diff(256)
        diff_512 = rel_diff(512)

        # Small, but not vanishing, at coarse binning (this is the Euler error).
        self.assertGreater(diff_256, 1e-3)
        self.assertLess(diff_256, 5e-2)
        # Halving the bin size halves the disagreement (first-order scaling).
        self.assertAlmostEqual(diff_256 / diff_512, 2.0, delta=0.4)

    def test_second_order_flag_routes_through_the_class(self):
        """
        The ``second_order_fine_grid_solver_enable`` flag selects the solver.

        With the flag off the class reproduces the first-order solver, with it
        on it reproduces the second-order one (bit-for-bit, ``n_cavities=1``),
        and the second-order result is far closer to the convolution at coarse
        binning.
        """
        n = 256
        smooth_profile = self._smooth_profile(n)
        stub_beam = StubBeam(self.intensity)
        charges = rf_beam_current(
            beam=stub_beam,
            profile=smooth_profile,
            omega_c=self.omega_rf,
            use_lowpass_filter=False,
            dT=0.0,
        )
        i_beam = charges / smooth_profile.hist_step
        omega_times_dt = self.omega_rf * smooth_profile.hist_step

        def create_fdbk_class_and_calc_voltage(second_order):
            feedback = IQCavityFeedbackCoarseGrid(
                profile=smooth_profile,
                R_over_Q=self.R_over_Q,
                Q_L=self.Q_L,
                generator_current_bias=0.0,
                n_cavities=1,
                initial_voltage=0.0,
                n_rf_periods_per_coarse_grid=1,
                delta_omega_cavity_resonance=0.0,
                second_order_fine_grid_solver_enable=second_order,
            )
            feedback.beam_current_fine_grid = i_beam
            feedback.generator_current_fine_grid = np.zeros(n, dtype=complex)
            feedback.cavity_response_fine(
                initial_voltage_fine_grid=0.0,
                initial_generator_current_fine_grid=0.0,
                omega_times_dt_fine_grid=omega_times_dt,
                relative_detuning=0.0,
            )
            return feedback.antenna_voltage_fine_grid

        kwargs = {
            "I_beam": i_beam,
            "I_gen": np.zeros(n, dtype=complex),
            "V_ant_init": 0.0,
            "I_gen_init": 0.0,
            "omega_times_dt": omega_times_dt,
            "R_over_Q": self.R_over_Q,
            "Q_L": self.Q_L,
            "relative_detuning": 0.0,
        }
        np.testing.assert_allclose(
            create_fdbk_class_and_calc_voltage(False),
            cavity_response_sparse_matrix(**kwargs),
        )
        np.testing.assert_allclose(
            create_fdbk_class_and_calc_voltage(True),
            cavity_response_sparse_matrix_second_order(**kwargs),
        )

        v_convolution, t = self._calculate_induced_voltage(n, "convolution")

        def project_voltage_into_lab_frame(v_ant):
            return lab_frame_voltage(v_ant, self.omega_rf, t)

        err_first = rel_err(
            project_voltage_into_lab_frame(
                create_fdbk_class_and_calc_voltage(False)
            ),
            v_convolution,
        )
        err_second = rel_err(
            project_voltage_into_lab_frame(
                create_fdbk_class_and_calc_voltage(True)
            ),
            v_convolution,
        )
        self.assertLess(err_second, err_first / 50.0)


class TestRfBeamCurrentDownsampling(BLonDTestCase):
    """
    Charge conservation of the coarse-grid downsampling in rf_beam_current.

    Regression test for a dropped remainder in the coarse-grid branch of
    :func:`blond.physics.feedbacks.beam_current.rf_beam_current`: all demodulated
    charge after the last coarse-cell boundary used to be silently discarded
    -- up to the *whole* bunch, depending on how the bunch sits relative to
    the cell boundaries (in the multi-turn comparison it was ~45 % with a
    ~25 deg rotated phase centroid). That corrupted the coarse-grid beam
    loading and every quantity propagated from it across turns, while the
    fine grid (and with it every single-turn comparison) stayed correct.

    The invariant under test: re-binning the fine-grid demodulated charge
    onto the coarse grid must count every fine bin exactly once, so the
    complex sums of both arrays must be identical -- wherever the cell
    boundaries fall relative to the bunch.
    """

    def setUp(self):
        """Set up RF and downsampling parameters."""
        self.t_rf = 1.0e-9
        self.omega_rf = 2.0 * np.pi / self.t_rf
        self.intensity = 2.7e12
        self.n_slices = 1024
        # Coarse cells of one RF period each, RCS1-like cell count.
        self.n_points_coarse = 25900

    def _profile_with_bunch_at(self, window_fraction: float) -> StaticProfile:
        """
        A narrow Gaussian bunch centered at a given fraction of the window.

        Parameters
        ----------
        window_fraction
            Bunch-center position as a fraction of the profile window
            (0 = left edge, 1 = right edge).

        Returns
        -------
        StaticProfile
            Profile with the bunch at the requested position.
        """
        profile = StaticProfile.from_rad(
            np.pi * 1.5, np.pi * 4.5, self.n_slices, self.t_rf
        )
        t = copy_to_cpu(profile.hist_x)
        t0 = t[0] + window_fraction * (t[-1] - t[0])
        hist_y = np.exp(-0.5 * ((t - t0) / (0.02 * self.t_rf)) ** 2)
        hist_y[:5] = 0.0
        hist_y[-5:] = 0.0
        profile.hist_y[:] = backend.array(hist_y, dtype=backend.float)
        profile.hist_y_to_density_factor = 1.0 / np.sum(hist_y)
        return profile

    def test_downsampling_conserves_demodulated_charge(self):
        """
        The coarse-grid re-binning conserves the total demodulated charge.

        The window spans 1.5 RF periods, i.e. it crosses coarse-cell
        boundaries (here at 1.0 and 2.0 t_rf). The swept bunch positions
        cover every downsampling segment: fully in the *leading* segment
        before the first boundary (0.08), straddling the first boundary
        (0.2), mid-window inside a cell (0.5) -- all conserved even pre-fix,
        since only charge past the *last* boundary was dropped -- and fully
        in the *trailing* segment after the last boundary (0.9), where
        pre-fix all of the bunch charge was silently discarded.
        """
        for window_fraction in (0.08, 0.2, 0.5, 0.9):
            with self.subTest(window_fraction=window_fraction):
                profile = self._profile_with_bunch_at(window_fraction)
                charges_fine, charges_coarse = rf_beam_current(
                    beam=StubBeam(self.intensity),
                    profile=profile,
                    omega_c=self.omega_rf,
                    use_lowpass_filter=False,
                    dT=0.0,
                    sampling_time=self.t_rf,
                    n_points=self.n_points_coarse,
                )
                sum_fine = np.sum(charges_fine)
                sum_coarse = np.sum(charges_coarse)
                # Guard against a vacuous comparison.
                self.assertGreater(np.abs(sum_fine), 0.0)
                np.testing.assert_allclose(sum_coarse, sum_fine, rtol=1e-9)

    def test_every_fine_bin_lands_in_the_coarse_cell_it_maps_to(self):
        """
        Each fine bin's charge goes to the cell its own time rounds to.

        Global conservation (above) cannot see a bin moved one cell late.
        Here one fine bin at a time carries charge, on both sides of every
        coarse-cell boundary of the window, and must appear in exactly the
        cell ``round((t + dT - T / 2) / T)`` names. The old slicing put the
        last fine bin of each cell into the following one.
        """
        profile = StaticProfile.from_rad(
            np.pi * 1.5, np.pi * 4.5, 48, self.t_rf
        )
        hist_x = copy_to_cpu(profile.hist_x)
        expected_cell = np.round((hist_x - self.t_rf / 2) / self.t_rf).astype(
            int
        )
        boundaries = np.flatnonzero(np.diff(expected_cell))
        # Both neighbours of every boundary, plus the first and last bin.
        bins = sorted(
            {0, len(hist_x) - 1}
            | set(boundaries.tolist())
            | set((boundaries + 1).tolist())
        )
        self.assertGreater(len(boundaries), 0)
        for fine_bin in bins:
            with self.subTest(fine_bin=fine_bin):
                hist_y = np.zeros(len(hist_x))
                hist_y[fine_bin] = 1.0
                profile.hist_y[:] = backend.array(hist_y, dtype=backend.float)
                profile.hist_y_to_density_factor = 1.0
                _, charges_coarse = rf_beam_current(
                    beam=StubBeam(self.intensity),
                    profile=profile,
                    omega_c=self.omega_rf,
                    use_lowpass_filter=False,
                    dT=0.0,
                    sampling_time=self.t_rf,
                    n_points=8,
                )
                charged = np.flatnonzero(np.abs(charges_coarse))
                self.assertEqual(charged.tolist(), [expected_cell[fine_bin]])

    def test_lowpass_filter_attenuates_the_fine_current(self):
        """
        The optional low-pass filter changes the demodulated current.

        The cutoff is 20 MHz against a 1 GHz carrier, so the filtered
        fine-grid current must differ from the unfiltered one and carry
        less energy -- while staying finite and on the same grid.
        """
        profile = self._profile_with_bunch_at(0.5)
        common = {
            "beam": StubBeam(self.intensity),
            "profile": profile,
            "omega_c": self.omega_rf,
            "dT": 0.0,
        }
        unfiltered = rf_beam_current(use_lowpass_filter=False, **common)
        filtered = rf_beam_current(use_lowpass_filter=True, **common)

        self.assertEqual(filtered.shape, unfiltered.shape)
        self.assertTrue(np.all(np.isfinite(filtered)))
        # The filter did something: the arrays differ...
        self.assertFalse(np.allclose(filtered, unfiltered))
        # ...and it attenuated (it is a low-pass on a narrow bunch).
        self.assertLess(np.linalg.norm(filtered), np.linalg.norm(unfiltered))

    def test_sampling_time_without_n_points_is_rejected(self):
        """``sampling_time`` without ``n_points`` cannot size the grid."""
        profile = self._profile_with_bunch_at(0.5)
        with self.assertRaisesRegex(
            TypeError, "n_points is required when sampling_time"
        ):
            rf_beam_current(
                beam=StubBeam(self.intensity),
                profile=profile,
                omega_c=self.omega_rf,
                use_lowpass_filter=False,
                dT=0.0,
                sampling_time=self.t_rf,
                n_points=None,
            )

    def test_raises_when_charged_bins_map_before_turn_zero(self):
        """
        Charge mapping to a negative coarse index raises, not warns.

        A large negative time shift maps the profile to coarse indices
        below zero (``ind_fine < 0``). NumPy negative indexing then
        deposits that charge into the *last* coarse cells -- roughly one
        full forward-segment span late, and out of reach of the
        first-coarse-cell guard, which only inspects cell 0. With
        ``dT = -2 t_rf`` on this fixture the whole bunch maps negative
        (measured: 100 % of ``sum |charges_fine|`` sits in
        negative-mapping bins, and the peak coarse cell was the very last
        one, index 25899 of 25900), so the underflow must be rejected the
        same way the past-the-end overflow already is.

        This test previously pinned the warn-only behaviour; it was
        converted to a raise-test once the charge fraction in the
        negative-mapping bins was measured to be 1.0.
        """
        profile = self._profile_with_bunch_at(0.5)
        with self.assertRaises(ValueError) as cm:
            rf_beam_current(
                beam=StubBeam(self.intensity),
                profile=profile,
                omega_c=self.omega_rf,
                use_lowpass_filter=False,
                dT=-2.0 * self.t_rf,
                sampling_time=self.t_rf,
                n_points=self.n_points_coarse,
            )
        self.assertIn("before the start of the coarse grid", str(cm.exception))

    def test_warns_only_when_negative_bins_carry_no_charge(self):
        """
        An empty negative-mapping tail warns but does not raise.

        Anti-false-positive pin for the underflow guard: a small negative
        ``dT`` pushes the *leading, charge-free* bins of the window below
        the grid start while the bunch itself sits safely inside. Nothing
        is corrupted, so the long-standing warning must survive -- the
        raise is reserved for bins that actually carry charge, using the
        same relative threshold idiom as the first-coarse-cell guard.
        """
        profile = self._profile_over(0.0, 5.0, (3.0,))
        with self.assertWarnsRegex(UserWarning, "before turn time 0"):
            charges_fine, charges_coarse = rf_beam_current(
                beam=StubBeam(self.intensity),
                profile=profile,
                omega_c=self.omega_rf,
                use_lowpass_filter=False,
                dT=-0.1 * self.t_rf,
                sampling_time=self.t_rf,
                n_points=8,
            )
        self.assertGreater(np.abs(np.sum(charges_fine)), 0.0)
        np.testing.assert_allclose(
            np.sum(charges_coarse), np.sum(charges_fine), rtol=1e-9
        )

    def _downsampled(self, profile, **kwargs):
        """
        Call rf_beam_current with the standard downsampling arguments.

        Parameters
        ----------
        profile
            Static profile to demodulate.
        **kwargs
            Extra keyword arguments forwarded to ``rf_beam_current``.

        Returns
        -------
        charges_fine
            Demodulated charge on the fine grid.
        charges_coarse
            Demodulated charge on the coarse grid.
        """
        return rf_beam_current(
            beam=StubBeam(self.intensity),
            profile=profile,
            omega_c=self.omega_rf,
            use_lowpass_filter=False,
            dT=0.0,
            sampling_time=self.t_rf,
            n_points=self.n_points_coarse,
            **kwargs,
        )

    def test_first_coarse_cell_carries_its_own_charge(self):
        """
        A bunch in the first coarse cell is downsampled like any other.

        ``IQCavityFeedbackCoarseGrid`` seeds the fine solve from the
        coarse state BEFORE the first forward cell, so that cell's own
        deposit is not part of its seed and nothing double-counts it. The
        guard that used to reject charge here
        (``forbid_charge_in_first_coarse_cell``) is gone.
        """
        profile = self._profile_with_bunch_at(0.08)
        charges_fine, charges_coarse = self._downsampled(profile)
        self.assertGreater(
            np.abs(charges_coarse[0]),
            0.5 * np.sum(np.abs(charges_fine)),
        )

    def test_first_coarse_cell_guard_is_gone(self):
        """``forbid_charge_in_first_coarse_cell`` is no longer a parameter."""
        profile = self._profile_with_bunch_at(0.08)
        with self.assertRaises(TypeError):
            self._downsampled(profile, forbid_charge_in_first_coarse_cell=True)

    def _downsampled_onto_three_cells(self, profile, **kwargs):
        """
        Call rf_beam_current onto a coarse grid of three cells.

        The ``0.75 .. 2.25 t_rf`` window of ``_profile_with_bunch_at`` then
        maps onto cells 0, 1 and 2, so a bunch late in the window sits in
        the last coarse cell.

        Parameters
        ----------
        profile
            Static profile to demodulate.
        **kwargs
            Extra keyword arguments forwarded to ``rf_beam_current``.

        Returns
        -------
        charges_fine
            Demodulated charge on the fine grid.
        charges_coarse
            Demodulated charge on the coarse grid.
        """
        return rf_beam_current(
            beam=StubBeam(self.intensity),
            profile=profile,
            omega_c=self.omega_rf,
            use_lowpass_filter=False,
            dT=0.0,
            sampling_time=self.t_rf,
            n_points=3,
            **kwargs,
        )

    def test_error_when_last_coarse_cell_populated(self):
        """
        Charge in the last coarse cell raises when forbidden.

        A cell's beam current drives the coarse step that ENDS at its own
        centre, and the first step of the next passage's span -- from this
        passage's last centre to the next first centre -- has no charge of
        its own to drive it. The boundary between two passages must
        therefore stay charge-free, and no reasonable profile window
        reaches the end of the forward coarse segment;
        ``IQCavityFeedbackCoarseGrid`` calls ``rf_beam_current`` with
        ``forbid_charge_in_last_coarse_cell=True``.
        """
        profile = self._profile_with_bunch_at(0.9)
        with self.assertRaises(ValueError) as cm:
            self._downsampled_onto_three_cells(
                profile, forbid_charge_in_last_coarse_cell=True
            )
        self.assertIn("last coarse-grid cell", str(cm.exception))

    def test_no_error_when_last_coarse_cell_empty(self):
        """
        A mid-window bunch leaves the last cell numerically empty.

        Its far Gaussian tail reaches the last cell only at the ~1e-100
        level, so the check must use a relative threshold rather than
        ``!= 0``.
        """
        profile = self._profile_with_bunch_at(0.5)
        charges_fine, charges_coarse = self._downsampled_onto_three_cells(
            profile, forbid_charge_in_last_coarse_cell=True
        )
        self.assertLess(
            np.abs(charges_coarse[-1]),
            1e-9 * np.sum(np.abs(charges_fine)),
        )
        self.assertGreater(np.abs(np.sum(charges_fine)), 0.0)

    def test_last_coarse_cell_guard_is_opt_in(self):
        """Without the flag a populated last cell is accepted."""
        profile = self._profile_with_bunch_at(0.9)
        charges_fine, charges_coarse = self._downsampled_onto_three_cells(
            profile
        )
        self.assertGreater(
            np.abs(charges_coarse[-1]),
            0.5 * np.sum(np.abs(charges_fine)),
        )

    def test_incomplete_capture_is_not_warned_about_here(self):
        """
        Incomplete capture is the profile's report, not this one's.

        ``rf_beam_current`` used to warn when the profile held less than
        the whole beam. That check moved to
        ``ProfileBaseClass._warn_if_beam_not_captured``, which owns both
        the window and the histogram and warns ONCE at fill time. This
        consumer must stay silent about it: it is called once per
        passage, so a copy here would fire against that latch and bury
        the single report. Modeled by a density factor corresponding to
        only half of the macroparticles being inside the window.
        """
        profile = self._profile_with_bunch_at(0.5)
        profile.hist_y_to_density_factor = 0.5 / float(
            np.sum(copy_to_cpu(profile.hist_y))
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self._downsampled(profile)
        self.assertEqual(
            [],
            [
                str(entry.message)
                for entry in caught
                if "inside the profile window" in str(entry.message)
            ],
        )

    def test_no_warning_when_profile_captures_full_beam(self):
        """No particle-loss warning when the window captures everything."""
        profile = self._profile_with_bunch_at(0.5)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self._downsampled(profile)
        self.assertEqual(caught, [])

    def _profile_over(self, cut_left_trf, cut_right_trf, centers_trf):
        """
        Static profile with narrow Gaussian bunches at given t_rf offsets.

        Parameters
        ----------
        cut_left_trf
            Left window edge, in units of ``t_rf``.
        cut_right_trf
            Right window edge, in units of ``t_rf``.
        centers_trf
            Bunch centres, in units of ``t_rf``.

        Returns
        -------
        StaticProfile
            The populated profile.
        """
        profile = StaticProfile(
            cut_left=cut_left_trf * self.t_rf,
            cut_right=cut_right_trf * self.t_rf,
            n_bins=self.n_slices,
        )
        t = copy_to_cpu(profile.hist_x)
        hist_y = np.zeros_like(t)
        for center in centers_trf:
            hist_y += np.exp(
                -0.5 * ((t - center * self.t_rf) / (0.02 * self.t_rf)) ** 2
            )
        hist_y[:5] = 0.0
        hist_y[-5:] = 0.0
        profile.hist_y[:] = backend.array(hist_y, dtype=backend.float)
        profile.hist_y_to_density_factor = 1.0 / np.sum(hist_y)
        return profile

    def test_raises_when_profile_longer_than_coarse_grid(self):
        """
        A window longer than the coarse grid raises instead of wrapping.

        Two bunches 3 t_rf apart in a 5 t_rf window onto a 3-cell grid: the
        trailing bunch's coarse index wrapped onto the leading bunch's cell
        and *overwrote* it, silently losing 50 % of the demodulated charge
        (measured sum_coarse/sum_fine relative error 0.5).
        """
        profile = self._profile_over(0.0, 5.0, (1.5, 4.5))
        with self.assertRaises(ValueError) as cm:
            rf_beam_current(
                beam=StubBeam(self.intensity),
                profile=profile,
                omega_c=self.omega_rf,
                use_lowpass_filter=False,
                dT=0.0,
                sampling_time=self.t_rf,
                n_points=3,
            )
        self.assertIn("longer than", str(cm.exception))

    def test_span_guard_still_raises_after_the_loss_check_moved(self):
        """
        The span guard is independent of where capture is reported.

        The two answer different questions -- "is the beam inside the
        profile?" versus "does the profile fit the span it is re-binned
        onto?" -- and the fold destroys charge even when the whole beam
        is captured. The first question moved to the profile; this one
        stays here and must still raise, including for a profile whose
        capture is incomplete.
        """
        profile = self._profile_over(0.0, 5.0, (1.5, 4.5))
        profile.hist_y_to_density_factor = 0.5 / float(
            np.sum(copy_to_cpu(profile.hist_y))
        )
        with self.assertRaises(ValueError) as cm:
            rf_beam_current(
                beam=StubBeam(self.intensity),
                profile=profile,
                omega_c=self.omega_rf,
                use_lowpass_filter=False,
                dT=0.0,
                sampling_time=self.t_rf,
                n_points=3,
            )
        self.assertIn("longer than", str(cm.exception))

    def test_raises_when_profile_starts_after_coarse_grid(self):
        """A window past the grid raises ValueError, not a bare IndexError."""
        profile = self._profile_over(10.0, 12.0, (11.0,))
        with self.assertRaises(ValueError) as cm:
            rf_beam_current(
                beam=StubBeam(self.intensity),
                profile=profile,
                omega_c=self.omega_rf,
                use_lowpass_filter=False,
                dT=0.0,
                sampling_time=self.t_rf,
                n_points=3,
            )
        self.assertIn("coarse-grid index", str(cm.exception))

    def _uniform_profile(self, cut_right_trf, n_bins, center_trf, width_trf):
        """
        Static profile from 0 with a Gaussian bunch, arbitrary binning.

        Parameters
        ----------
        cut_right_trf
            Right window edge, in units of ``t_rf`` (left edge is 0).
        n_bins
            Number of profile bins (sets ``hist_step``).
        center_trf
            Bunch centre, in units of ``t_rf``.
        width_trf
            Gaussian rms width, in units of ``t_rf``.

        Returns
        -------
        StaticProfile
            The populated profile.
        """
        profile = StaticProfile(
            cut_left=0.0,
            cut_right=cut_right_trf * self.t_rf,
            n_bins=n_bins,
        )
        t = copy_to_cpu(profile.hist_x)
        hist_y = np.exp(
            -0.5
            * ((t - center_trf * self.t_rf) / (width_trf * self.t_rf)) ** 2
        )
        profile.hist_y[:] = backend.array(hist_y, dtype=backend.float)
        profile.hist_y_to_density_factor = 1.0 / np.sum(hist_y)
        return profile

    def test_raises_when_profile_binning_is_coarser_than_the_grid(self):
        """
        A fine grid coarser than the coarse grid desyncs the group counter.

        The downsampling loop walks ``ind_fine`` and assumes it advances by
        at most 1 between adjacent fine bins; the running group counter
        ``i`` *is* the coarse index. When ``hist_step > sampling_time`` the
        rounded index can jump by 2, the counter falls behind, and charge
        lands at the wrong TIME while the total stays conserved -- silent
        corruption. Measured on this fixture (3 t_rf window, 16 bins,
        ``sampling_time = t_rf / 8``, ratio 1.5): all charge went into
        coarse cells 0-7 instead of the true 0-23, i.e. compressed into the
        first third of the window, with the complex total conserved to
        1.8e-16 relative.
        """
        profile = self._uniform_profile(3.0, 16, 1.5, 0.3)
        with self.assertRaises(ValueError) as cm:
            rf_beam_current(
                beam=StubBeam(self.intensity),
                profile=profile,
                omega_c=self.omega_rf,
                use_lowpass_filter=False,
                dT=0.0,
                sampling_time=self.t_rf / 8,
                n_points=32,
            )
        message = str(cm.exception)
        self.assertIn("coarser than the coarse grid", message)
        self.assertIn("n_rf_periods_per_coarse_grid", message)

    def test_binning_just_finer_than_the_grid_is_accepted(self):
        """
        Anti-false-positive pin for the binning guard.

        Sub-stepping (``n_rf_periods_per_coarse_grid < 1``) shrinks
        ``sampling_time``, so a legitimate profile can approach the bound
        from below. The worst ratio measured over the whole
        ``tests/unittests/physics/`` tree is 0.12 (the n = 0.25
        sub-stepped grid-geometry cases in ``test_rf_center_grid.py``), so
        a ratio of ~0.94 here sits far beyond any real configuration and
        must still be accepted -- and still conserve charge.
        """
        profile = self._uniform_profile(3.0, 26, 1.5, 0.3)
        sampling_time = self.t_rf / 8
        ratio = float(profile.hist_step) / sampling_time
        self.assertLess(ratio, 1.0)
        self.assertGreater(ratio, 0.9)
        charges_fine, charges_coarse = rf_beam_current(
            beam=StubBeam(self.intensity),
            profile=profile,
            omega_c=self.omega_rf,
            use_lowpass_filter=False,
            dT=0.0,
            sampling_time=sampling_time,
            n_points=32,
        )
        self.assertGreater(np.abs(np.sum(charges_fine)), 0.0)
        np.testing.assert_allclose(
            np.sum(charges_coarse), np.sum(charges_fine), rtol=1e-9
        )

    def test_long_window_that_fits_still_conserves_charge(self):
        """
        The guard must not fire on a long-but-fitting window.

        Anti-false-positive pin: the same 5 t_rf two-bunch window that the
        3-cell grid rejects is perfectly valid on an 8-cell grid, and must
        keep conserving charge. This is the geometry
        ``test_multibunch_beam_loading`` relies on -- an ~8 t_rf window on a
        13-cell grid, the widest legitimate window/span ratio in the suite
        (0.62) -- so the threshold may not creep below it.
        """
        profile = self._profile_over(0.0, 5.0, (1.5, 4.5))
        charges_fine, charges_coarse = rf_beam_current(
            beam=StubBeam(self.intensity),
            profile=profile,
            omega_c=self.omega_rf,
            use_lowpass_filter=False,
            dT=0.0,
            sampling_time=self.t_rf,
            n_points=8,
        )
        self.assertGreater(np.abs(np.sum(charges_fine)), 0.0)
        np.testing.assert_allclose(
            np.sum(charges_coarse), np.sum(charges_fine), rtol=1e-9
        )


class TestRfBeamCurrentDemodulationPhase(BLonDTestCase):
    """
    ``demodulation_phase`` states the frame ``dT`` would otherwise derive.

    ``dT`` carries two roles: it rotates the demodulation carrier by
    ``dT * omega_c``, and it shifts the fine-to-coarse binning, which
    follows physical sample times. The coarse-grid caller needs the frame
    to be exactly the convention value ``pi`` -- the grid is built to
    deliver it, but the product of a tail measured against one carrier
    with the next segment's carrier only approximates it -- while the
    binning must keep following the real tail. Stating the phase separates
    the two: given, it replaces the ``dT``-derived rotation and nothing
    else, and ``carrier_phase_offset`` still adds on top of it.
    """

    def setUp(self):
        """RF, bunch and coarse-grid parameters."""
        self.t_rf = 1.0e-9
        self.omega_rf = 2.0 * np.pi / self.t_rf
        self.intensity = 2.7e12
        self.n_points_coarse = 4
        # A tail of a third of an RF period: a frame far from pi, so the
        # stated and the derived rotation cannot coincide by accident.
        self.dT = self.t_rf / 3.0
        profile = StaticProfile.from_rad(
            np.pi * 1.5, np.pi * 4.5, 1024, self.t_rf
        )
        times = copy_to_cpu(profile.hist_x)
        centre = times[0] + 0.5 * (times[-1] - times[0])
        hist_y = np.exp(-0.5 * ((times - centre) / (0.02 * self.t_rf)) ** 2)
        hist_y[:5] = 0.0
        hist_y[-5:] = 0.0
        profile.hist_y[:] = backend.array(hist_y, dtype=backend.float)
        profile.hist_y_to_density_factor = 1.0 / np.sum(hist_y)
        self.profile = profile

    def _current(self, **kwargs):
        """
        Fine and coarse demodulated beam current for one set of options.

        Parameters
        ----------
        **kwargs
            Overrides forwarded to ``rf_beam_current``.

        Returns
        -------
        charges_fine, charges_coarse
            The demodulated fine-grid and coarse-grid currents.
        """
        options = {
            "beam": StubBeam(self.intensity),
            "profile": self.profile,
            "omega_c": self.omega_rf,
            "use_lowpass_filter": False,
            "dT": self.dT,
            "sampling_time": self.t_rf,
            "n_points": self.n_points_coarse,
        }
        options.update(kwargs)
        return rf_beam_current(**options)

    def test_the_stated_phase_replaces_the_derived_rotation(self):
        """The envelope turns by the stated phase instead of ``dT * w``."""
        derived_fine, _ = self._current()
        stated_fine, _ = self._current(demodulation_phase=np.pi)
        rotation = np.exp(1j * (np.pi - self.dT * self.omega_rf))
        np.testing.assert_allclose(
            stated_fine, derived_fine * rotation, rtol=1e-12, atol=0.0
        )
        # Non-vacuous: the two frames really differ on this fixture.
        self.assertFalse(np.allclose(stated_fine, derived_fine))

    def test_the_binning_still_follows_the_time(self):
        """Only the phase moves: the coarse cells keep their charge."""
        _, derived_coarse = self._current()
        _, stated_coarse = self._current(demodulation_phase=np.pi)
        np.testing.assert_allclose(
            np.abs(stated_coarse), np.abs(derived_coarse), rtol=1e-12
        )
        # Non-vacuous: the binning does move when the TIME changes.
        _, shifted_coarse = self._current(
            dT=self.dT + self.t_rf, demodulation_phase=np.pi
        )
        self.assertFalse(
            np.allclose(np.abs(shifted_coarse), np.abs(stated_coarse))
        )

    def test_the_carrier_phase_offset_still_adds_on_top(self):
        """The caller's carrier phase is independent of the frame."""
        offset = -0.37
        stated_fine, _ = self._current(demodulation_phase=np.pi)
        both_fine, _ = self._current(
            demodulation_phase=np.pi, carrier_phase_offset=offset
        )
        np.testing.assert_allclose(
            both_fine, stated_fine * np.exp(1j * offset), rtol=1e-12, atol=0.0
        )


class TestRfBeamCurrentCounterRotating(BLonDTestCase):
    """
    Direction-signed charge in the RF beam current.

    In the symmetric muon-collider ring the counter-rotating mu-minus beam has
    *opposite charge and opposite direction*, so its gap (RF beam) current has
    the **same sign** as the co-rotating mu-plus beam and both beams see the
    same beam loading. ``rf_beam_current``
    therefore uses ``beam.signed_charge_with_direction()`` (charge negated for a
    counter-rotating beam) on the source side, matching the RF-kick and
    wake-kick conventions. For co-rotating beams the signed charge equals the
    plain particle charge, so co-rotating behaviour is bit-unchanged.

    The full sign matrix is pinned: flipping *either* charge *or* direction
    alone flips the current; flipping both restores it.
    """

    def setUp(self):
        """Set up RF parameters and a shared mid-window bunch profile."""
        self.t_rf = 1.0e-9
        self.omega_rf = 2.0 * np.pi / self.t_rf
        self.intensity = 2.7e12
        # Mid-window Gaussian: keeps the first coarse cell charge-free for
        # the partial (mucol) downsampling path.
        profile = StaticProfile.from_rad(
            np.pi * 1.5, np.pi * 4.5, 1024, self.t_rf
        )
        t = copy_to_cpu(profile.hist_x)
        t0 = t[0] + 0.5 * (t[-1] - t[0])
        hist_y = np.exp(-0.5 * ((t - t0) / (0.02 * self.t_rf)) ** 2)
        hist_y[:5] = 0.0
        hist_y[-5:] = 0.0
        profile.hist_y[:] = backend.array(hist_y, dtype=backend.float)
        profile.hist_y_to_density_factor = 1.0 / np.sum(hist_y)
        self.profile = profile

    def _fine_current(self, beam) -> np.ndarray:
        """
        Fine-grid RF beam charge from the base-class ``rf_beam_current``.

        Parameters
        ----------
        beam
            Beam (stub) to compute the current for.

        Returns
        -------
        numpy.ndarray
            Complex fine-grid RF beam charge.
        """
        return rf_beam_current(
            beam=beam,
            profile=self.profile,
            omega_c=self.omega_rf,
            use_lowpass_filter=False,
            dT=0.0,
        )

    def _partial_currents(self, beam) -> tuple[np.ndarray, np.ndarray]:
        """
        Fine and coarse RF beam charge from the mucol forward-pass path.

        Parameters
        ----------
        beam
            Beam (stub) to compute the current for.

        Returns
        -------
        charges_fine
            Complex fine-grid RF beam charge.
        charges_coarse
            Complex coarse-grid RF beam charge.
        """
        return rf_beam_current(
            beam=beam,
            profile=self.profile,
            omega_c=self.omega_rf,
            sampling_time=self.t_rf,
            n_points=8,
            dT=0.0,
        )

    def test_counter_rotating_mu_minus_matches_co_rotating_mu_plus(self):
        """
        The CR mu-minus current is bit-identical to the mu-plus current.

        Opposite charge x opposite direction = same gap current: the
        symmetric-ring requirement. Before the direction-signed charge this
        was exactly sign-flipped, so this test pins the fix on both the
        fine-only and the coarse (forward-pass) ``rf_beam_current``
        paths.
        """
        beam_plus = StubBeam(self.intensity)
        beam_minus_cr = StubBeam(
            self.intensity, particle_type=mu_minus, is_counter_rotating=True
        )

        np.testing.assert_array_equal(
            self._fine_current(beam_minus_cr), self._fine_current(beam_plus)
        )

        fine_plus, coarse_plus = self._partial_currents(beam_plus)
        fine_minus, coarse_minus = self._partial_currents(beam_minus_cr)
        np.testing.assert_array_equal(fine_minus, fine_plus)
        np.testing.assert_array_equal(coarse_minus, coarse_plus)
        # Non-degenerate: there is real current to compare.
        self.assertGreater(np.max(np.abs(fine_plus)), 0.0)

    def test_co_rotating_mu_minus_flips_the_sign(self):
        """
        A co-rotating mu-minus beam still flips the current sign.

        Ordinary opposite-charge physics (same direction) must be untouched
        by the direction handling: charge alone flips the current.
        """
        beam_plus = StubBeam(self.intensity)
        beam_minus = StubBeam(self.intensity, particle_type=mu_minus)
        np.testing.assert_array_equal(
            self._fine_current(beam_minus), -self._fine_current(beam_plus)
        )
        fine_plus, coarse_plus = self._partial_currents(beam_plus)
        fine_minus, coarse_minus = self._partial_currents(beam_minus)
        np.testing.assert_array_equal(fine_minus, -fine_plus)
        np.testing.assert_array_equal(coarse_minus, -coarse_plus)

    def test_counter_rotating_mu_plus_flips_the_sign(self):
        """
        A counter-rotating mu-plus beam flips the current sign.

        Direction alone flips the gap current (same charge, opposite
        traversal) -- the complementary corner of the sign matrix.
        """
        beam_plus = StubBeam(self.intensity)
        beam_plus_cr = StubBeam(self.intensity, is_counter_rotating=True)
        np.testing.assert_array_equal(
            self._fine_current(beam_plus_cr), -self._fine_current(beam_plus)
        )

    def test_co_rotating_signed_charge_is_the_plain_charge(self):
        """
        For a co-rotating beam the signed charge is the plain charge.

        This is the bit-identity guarantee for co-rotating beams: the
        source-side switch to ``signed_charge_with_direction()`` changes
        nothing for any co-rotating beam.
        """
        beam_plus = StubBeam(self.intensity)
        self.assertEqual(
            beam_plus.signed_charge_with_direction(),
            beam_plus.particle_type.charge,
        )
        beam_minus = StubBeam(self.intensity, particle_type=mu_minus)
        self.assertEqual(
            beam_minus.signed_charge_with_direction(),
            beam_minus.particle_type.charge,
        )


@unittest.skipIf(
    os.environ.get("BLOND_BACKEND_MODE", "").lower() == "cuda",
    "the reference values were recorded on the host backend; CuPy's linspace "
    "differs from NumPy's in the last digit, which can move a boundary bin",
)
class TestUnifiedRfBeamCurrentMigrationPin(BLonDTestCase):
    """
    Migration pin: the unified ``rf_beam_current`` coarse path.

    The values below were recorded by driving the pre-merge
    ``rf_beam_current_partial`` (the timing-class forward-pass variant that
    was folded into ``rf_beam_current``) on this exact fixture, with ``dT``
    and ``carrier_phase_offset`` both nonzero and the first-coarse-cell
    guard active. The unified function must reproduce them up to rounding:
    this pins the merged coarse path (bin-centre offset
    ``sampling_time / 2``, carrier-phase rotation, downsampling loop,
    remainder handling) to the pre-merge behaviour.

    Not bit for bit: ``exp``, ``cos`` and ``sin`` round differently in the
    last digit between NumPy builds and CPUs. The tolerance is far below
    the effect of one fine bin in the wrong coarse cell, which changes the
    tail cells 0 and 2 by factors of 4 to 9.

    The pin is host-only: the profile's bin centres are built with
    ``backend.linspace``, whose CuPy result differs from NumPy's in ~16 % of
    the bins by up to 2.2e-16 relative, so a bin on a cell boundary may
    fall into the neighbouring cell there.
    """

    # The Gaussian's tail is exp(-470): a relative error of 1e-16 in the
    # exponent grows to about 5e-14 there.
    rtol = 1e-12

    def setUp(self):
        """Set up the recorded fixture: mid-window Gaussian, 1024 bins."""
        self.t_rf = 1.0e-9
        self.omega_rf = 2.0 * np.pi / self.t_rf
        self.intensity = 2.7e12
        profile = StaticProfile.from_rad(
            np.pi * 1.5, np.pi * 4.5, 1024, self.t_rf
        )
        t = copy_to_cpu(profile.hist_x)
        t0 = t[0] + 0.5 * (t[-1] - t[0])
        hist_y = np.exp(-0.5 * ((t - t0) / (0.02 * self.t_rf)) ** 2)
        hist_y[:5] = 0.0
        hist_y[-5:] = 0.0
        profile.hist_y[:] = backend.array(hist_y, dtype=backend.float)
        profile.hist_y_to_density_factor = 1.0 / np.sum(hist_y)
        self.profile = profile

    def test_unified_coarse_path_matches_recorded_partial_output(self):
        """The unified function reproduces the recorded outputs."""
        charges_fine, charges_coarse = rf_beam_current(
            beam=StubBeam(self.intensity),
            profile=self.profile,
            omega_c=self.omega_rf,
            sampling_time=self.t_rf,
            n_points=8,
            dT=0.1 * self.t_rf,
            carrier_phase_offset=0.123,
        )

        # Fine-grid checksums, recorded from the pre-merge partial path.
        np.testing.assert_allclose(
            np.sum(charges_fine),
            complex(-5.859266402363611e-07, 6.272885835455287e-07),
            rtol=self.rtol,
        )
        np.testing.assert_allclose(
            np.sum(np.abs(charges_fine)),
            8.651753823599999e-07,
            rtol=self.rtol,
        )
        np.testing.assert_allclose(
            charges_fine[512],
            complex(-1.71594303215507e-08, 1.8541071115626816e-08),
            rtol=self.rtol,
        )

        # Full coarse grid (8 cells), re-recorded after the per-bin
        # re-binning fix (each fine bin goes to the cell its own time maps
        # to). The pre-merge path split each cell one fine bin early and
        # recorded cell 0 = (1.5735508303327867e-205 - 2.74e-206j) and
        # cell 2 = (1.0237497371457826e-94 - 1.96e-95j): the far tails,
        # where one boundary bin moved. Cell 1 moved by one ULP (summation
        # order). The fine grid above is unchanged.
        recorded_coarse = np.array(
            [
                complex(1.4255260490748633e-204, -2.619608455430455e-205),
                complex(-5.859266402363616e-07, 6.272885835455278e-07),
                complex(2.358845812284966e-95, -4.729695507330852e-96),
                0.0 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
                0.0 + 0.0j,
            ]
        )
        np.testing.assert_allclose(
            charges_coarse, recorded_coarse, rtol=self.rtol
        )


if __name__ == "__main__":
    unittest.main()
