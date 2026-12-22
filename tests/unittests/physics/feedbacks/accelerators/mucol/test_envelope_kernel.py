"""
Bit-identity tests for the numba coarse-envelope kernel.

The coarse-grid antenna-voltage recursion in
:class:`~blond.physics.feedbacks.cavity_feedback.IQCavityFeedbackCoarseGrid`
is compiled to a numba host kernel
(:func:`~blond.physics.feedbacks.envelope_kernel.envelope_pi_scan`). The kernel
must reproduce the pure-Python per-cell path **byte-for-byte** (complex128
``np.array_equal``), including the exact exponential propagator,
the PI generator-current controller (delay line, conditional anti-windup,
klystron clamp) and the multi-section backfill/forward segment structure.

These tests drive the extracted cell-loop methods
``_circuit_track_cells_kernel`` and ``_circuit_track_cells_python`` directly and
compare the resulting coarse grids (and the controller state) bit-for-bit.
"""

import unittest
import warnings
from unittest.mock import Mock

import numpy as np

from blond import StaticProfile
from blond.physics.feedbacks.cavity_feedback import (
    IQCavityFeedbackCoarseGrid,
)
from blond.physics.feedbacks.generator_current_controller import (
    GeneratorCurrentController,
    GeneratorCurrentPController,
    GeneratorCurrentPIController,
)
from blond.testing.backend_testing import BLonDTestCase

R_OVER_Q = 518.0
Q_L = 1.29e4
T_RF = 1.0e-9
OMEGA_RF = 2.0 * np.pi / T_RF
BIAS = 0.02 + 0.0j


def _make_feedback(
    use_kernel,
    *,
    controller=None,
    voltage_setpoint=None,
    delta_omega_cavity_resonance=0.0,
    generator_current_bias=BIAS,
    controller_update_interval=1,
):
    """
    Build an isolated timing feedback for direct cell-loop driving.

    Parameters
    ----------
    use_kernel
        Value for ``use_numba_envelope_kernel``.
    controller
        Optional PI controller to attach.
    voltage_setpoint
        Explicit IQ voltage setpoint (avoids needing a parent RF station).
    delta_omega_cavity_resonance
        Cavity detuning [rad/s].
    generator_current_bias
        Feedforward generator-current bias; zero (with no controller)
        leaves the generator component undriven.
    controller_update_interval
        Coarse cells per controller update; 1 regulates every cell.

    Returns
    -------
    feedback
        A freshly constructed feedback with ``use_numba_envelope_kernel`` set.
    """
    feedback = IQCavityFeedbackCoarseGrid(
        profile=Mock(StaticProfile),
        R_over_Q=R_OVER_Q,
        Q_L=Q_L,
        generator_current_bias=generator_current_bias,
        n_cavities=1,
        delta_omega_cavity_resonance=delta_omega_cavity_resonance,
        controller=controller,
        voltage_setpoint=voltage_setpoint,
        controller_update_interval=controller_update_interval,
    )
    feedback.use_numba_envelope_kernel = use_kernel
    return feedback


def _seed_single_segment(
    feedback,
    n,
    *,
    v_init,
    i_init,
    beam,
    last_val_generator_current=None,
    v_beam_init=0.0 + 0.0j,
    generator_current=BIAS,
):
    """
    Populate the coarse-grid arrays for a single-segment run.

    Parameters
    ----------
    feedback
        The feedback to seed.
    n
        Number of coarse cells.
    v_init
        Carried generator-sourced antenna voltage seeding cell 0
        (``last_val_ant_voltage_gen``).
    i_init
        Carried generator current seeding cell 0.
    beam
        Forward-grid beam current samples (complex array, length ``n``), or
        None for a no-beam segment.
    last_val_generator_current
        Carried generator current (``last_val_generator_current``); defaults to
        ``i_init``. Pass a value off the bias to exercise the backfill-segment
        drive (the reference drives cells >=1 from the reset-bias grid, cell 0
        from the carried value).
    v_beam_init
        Carried beam-sourced antenna voltage seeding cell 0
        (``last_val_ant_voltage_beam``); defaults to zero.
    generator_current
        Value the generator-current grid is pre-filled with; defaults to
        the bias. Zero leaves the generator component undriven.
    """
    dt = T_RF
    feedback._rf_centers = np.arange(1, n + 1) * dt
    feedback._rf_centers_lengths = np.array([n])
    feedback._residual_time_last_rf_centers_calculation = 0.0
    feedback._last_rf_centers_entry = None
    feedback.antenna_voltage_coarse_grid = np.zeros(n, dtype=complex)
    feedback.antenna_voltage_gen_coarse_grid = np.zeros(n, dtype=complex)
    feedback.antenna_voltage_beam_coarse_grid = np.zeros(n, dtype=complex)
    feedback.generator_current_coarse_grid = np.full(
        n, generator_current, dtype=complex
    )
    feedback._last_val_ant_voltage_gen = v_init
    feedback._last_val_ant_voltage_beam = v_beam_init
    feedback._last_val_ant_voltage = v_init + v_beam_init
    feedback._last_val_generator_current = (
        i_init
        if last_val_generator_current is None
        else last_val_generator_current
    )
    if beam is not None:
        feedback.beam_current_forward_coarse_grid = beam.astype(complex)


def _snapshot(feedback):
    """
    Capture the coarse grids and controller state after a run.

    Parameters
    ----------
    feedback
        The feedback that was driven.

    Returns
    -------
    snapshot
        Dict with copies of the antenna-voltage and generator-current grids
        and, when a controller is attached, its integral and delay line.
    """
    snap = {
        "V": feedback.antenna_voltage_coarse_grid.copy(),
        "V_gen": feedback.antenna_voltage_gen_coarse_grid.copy(),
        "V_beam": feedback.antenna_voltage_beam_coarse_grid.copy(),
        "I": feedback.generator_current_coarse_grid.copy(),
    }
    if feedback._controller is not None:
        snap["integral"] = feedback._controller._integral
        snap["delay"] = list(feedback._controller._delay_line)
    return snap


#: Tolerance for comparing the two paths once the klystron clamp has fired.
#: The clamp scales by ``max_output / |I|``, and numpy's complex ``np.abs``
#: and numba's disagree by one or two ULP, so the clamped current differs at
#: the 1e-16 level (measured: 3.1e-16 worst case over a saturating segment,
#: with the antenna voltages and the PI integral still exactly equal). That
#: is four orders below anything physical -- the output power goes as
#: ``|I|**2``, so ~6e-16 relative -- while still catching any real
#: algorithmic divergence, which would be orders larger.
SATURATED_RTOL = 1.0e-12


def _assert_close(test, kernel_snap, python_snap, rtol=SATURATED_RTOL):
    """
    Assert two run snapshots agree to ``rtol``.

    Parameters
    ----------
    test
        The active ``TestCase`` (for assertions).
    kernel_snap
        Snapshot from the kernel path.
    python_snap
        Snapshot from the pure-Python path.
    rtol
        Relative tolerance.
    """
    for key in ("V", "V_gen", "V_beam", "I"):
        np.testing.assert_allclose(
            kernel_snap[key],
            python_snap[key],
            rtol=rtol,
            err_msg=f"{key} differs between kernel and python paths",
        )
    if "integral" in kernel_snap:
        np.testing.assert_allclose(
            kernel_snap["integral"], python_snap["integral"], rtol=rtol
        )


def _assert_bit_identical(test, kernel_snap, python_snap):
    """
    Assert two run snapshots are byte-for-byte identical.

    Parameters
    ----------
    test
        The active ``TestCase`` (for assertions).
    kernel_snap
        Snapshot from the kernel path.
    python_snap
        Snapshot from the pure-Python path.
    """
    test.assertTrue(
        np.array_equal(kernel_snap["V"], python_snap["V"]),
        msg="antenna voltage differs between kernel and python paths",
    )
    test.assertTrue(
        np.array_equal(kernel_snap["V_gen"], python_snap["V_gen"]),
        msg=(
            "generator-sourced voltage differs between kernel and python paths"
        ),
    )
    test.assertTrue(
        np.array_equal(kernel_snap["V_beam"], python_snap["V_beam"]),
        msg=("beam-sourced voltage differs between kernel and python paths"),
    )
    test.assertTrue(
        np.array_equal(kernel_snap["I"], python_snap["I"]),
        msg="generator current differs between kernel and python paths",
    )
    if "integral" in kernel_snap:
        test.assertEqual(kernel_snap["integral"], python_snap["integral"])
        test.assertTrue(
            np.array_equal(
                np.asarray(kernel_snap["delay"]),
                np.asarray(python_snap["delay"]),
            )
        )


class TestEnvelopeKernelBitIdentity(BLonDTestCase):
    """The numba kernel reproduces the Python cell loop byte-for-byte."""

    def _run_single_segment(
        self,
        use_kernel,
        *,
        no_beam,
        controller_kw=None,
        delta_omega_cavity_resonance=0.0,
        n=64,
        v_init=3.0e7 + 1.0e6j,
        last_val_generator_current=None,
        v_beam_init=0.0 + 0.0j,
        generator_frame_rotation=None,
        kick_frame_rotation=None,
    ):
        """
        Build, seed and drive a single-segment feedback on one path.

        Parameters
        ----------
        use_kernel
            Which path to use.
        no_beam
            Whether the segment carries no beam.
        controller_kw
            Kwargs for the PI controller, or None for constant current.
        delta_omega_cavity_resonance
            Cavity detuning [rad/s].
        n
            Number of coarse cells.
        v_init
            Carried antenna voltage seeding cell 0.
        last_val_generator_current
            Carried generator current; defaults to the bias. A value off the
            bias exercises the backfill-segment drive divergence.
        v_beam_init
            Carried beam-sourced antenna voltage seeding cell 0.
        generator_frame_rotation
            Per-passage generator frame rotation to install, or None for
            the neutral default.
        kick_frame_rotation
            Per-passage kick frame rotation to install, or None for the
            neutral default.

        Returns
        -------
        snapshot
            The post-run snapshot (see :func:`_snapshot`).
        """
        controller = None
        setpoint = None
        if controller_kw is not None:
            controller = GeneratorCurrentPIController(**controller_kw)
            setpoint = 3.0e7 + 0.0j
        feedback = _make_feedback(
            use_kernel,
            controller=controller,
            voltage_setpoint=setpoint,
            delta_omega_cavity_resonance=delta_omega_cavity_resonance,
        )
        rng = np.random.default_rng(1234)
        beam = None
        if not no_beam:
            beam = (
                rng.standard_normal(n) + 1j * rng.standard_normal(n)
            ) * 1e-4
        _seed_single_segment(
            feedback,
            n,
            v_init=v_init,
            i_init=BIAS,
            beam=beam,
            last_val_generator_current=last_val_generator_current,
            v_beam_init=v_beam_init,
        )
        if generator_frame_rotation is not None:
            feedback._generator_frame_rotation = generator_frame_rotation
        if kick_frame_rotation is not None:
            feedback._kick_frame_rotation = kick_frame_rotation
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            feedback._circuit_track_cells(
                omega_input=OMEGA_RF,
                no_beam=no_beam,
                start_index=0,
                end_index=n,
            )
        return _snapshot(feedback)

    def _compare_close(self, **kwargs):
        """
        Run one config on both paths and assert agreement to ``rtol``.

        For configurations where the klystron clamp fires; see
        :data:`SATURATED_RTOL`.

        Parameters
        ----------
        **kwargs
            Forwarded to :meth:`_run_single_segment`.
        """
        kernel_snap = self._run_single_segment(True, **kwargs)
        python_snap = self._run_single_segment(False, **kwargs)
        _assert_close(self, kernel_snap, python_snap)

    def _compare(self, **kwargs):
        """
        Run one config on both paths and assert bit identity.

        Parameters
        ----------
        **kwargs
            Forwarded to :meth:`_run_single_segment`.
        """
        kernel_snap = self._run_single_segment(True, **kwargs)
        python_snap = self._run_single_segment(False, **kwargs)
        _assert_bit_identical(self, kernel_snap, python_snap)

    def test_no_beam_constant_current(self):
        """Backfill-style segment: no beam, no controller."""
        self._compare(no_beam=True)

    def test_forward_constant_current(self):
        """Forward segment with beam but constant generator current."""
        self._compare(no_beam=False)

    def test_forward_pi_no_delay(self):
        """Forward segment driving a PI controller (no loop delay)."""
        self._compare(
            no_beam=False,
            controller_kw={
                "gain_proportional": 1e-9,
                "gain_integral": 5e-4,
                "generator_current_bias": BIAS,
            },
        )

    def test_forward_pi_with_delay(self):
        """PI controller with a two-sample loop delay (delay line)."""
        self._compare(
            no_beam=False,
            controller_kw={
                "gain_proportional": 1e-9,
                "gain_integral": 5e-4,
                "generator_current_bias": BIAS,
                "n_delay": 2,
            },
        )

    def test_forward_pi_saturating(self):
        """PI controller hitting the klystron clamp (anti-windup path).

        Compared to a tolerance rather than bit-for-bit: once the clamp
        fires, the two paths scale by ``max_output / |I|`` computed with
        numpy's and numba's complex ``abs`` respectively, which disagree by
        one or two ULP. See :data:`SATURATED_RTOL`.
        """
        self._compare_close(
            no_beam=False,
            controller_kw={
                "gain_proportional": 1e-6,
                "gain_integral": 1e-1,
                "generator_current_bias": BIAS,
                "n_delay": 1,
                "max_output": 0.05,
            },
        )

    def test_forward_pi_saturating_directional(self):
        """The directional anti-windup agrees on both paths, clamp firing.

        To a tolerance, as for the conditional scheme: the one-ULP
        difference of the clamp now also reaches the integral, through the
        direction the kept increment is projected on.
        """
        self._compare_close(
            no_beam=False,
            controller_kw={
                "gain_proportional": 1e-6,
                "gain_integral": 1e-1,
                "generator_current_bias": BIAS,
                "n_delay": 1,
                "max_output": 0.05,
                "anti_windup": "directional",
            },
        )

    def test_the_saturating_case_tells_the_schemes_apart(self):
        """The compiled scan really runs the scheme it was handed.

        The agreement above would also hold if both paths ignored the
        argument, so the same case must differ from the conditional one.
        """
        tuning = {
            "gain_proportional": 1e-6,
            "gain_integral": 1e-1,
            "generator_current_bias": BIAS,
            "n_delay": 1,
            "max_output": 0.05,
        }
        conditional = self._run_single_segment(
            True, no_beam=False, controller_kw=tuning
        )
        directional = self._run_single_segment(
            True,
            no_beam=False,
            controller_kw={**tuning, "anti_windup": "directional"},
        )
        self.assertNotEqual(directional["integral"], conditional["integral"])
        self.assertFalse(np.array_equal(directional["I"], conditional["I"]))

    def test_saturating_segment_is_not_deferred_to_python(self):
        """A saturated segment must be committed from the compiled scan.

        The kernel used to flag any cell at or near the klystron limit and
        have the caller discard the whole segment and re-run it cell by
        cell in Python, because numpy's complex ``np.abs`` -- the old
        spelling of the reference clamp -- disagreed with numba's by one
        or two ULP. Both sides now spell the magnitude as
        ``hypot(real, imag)`` (see ``complex_magnitude``), which agrees
        bit-for-bit over the whole double range, so the detour is gone.

        This matters for runtime, not for physics: with a klystron-limited
        preset the generator saturates on every passage, so *every*
        forward segment used to pay the per-cell Python path.
        """
        controller_kw = {
            "gain_proportional": 1e-6,
            "gain_integral": 1e-1,
            "generator_current_bias": BIAS,
            "n_delay": 1,
            "max_output": 0.05,
        }
        original = IQCavityFeedbackCoarseGrid._circuit_track_cells_python
        calls = []

        def _spy(self, *args, **kwargs):
            calls.append(1)
            return original(self, *args, **kwargs)

        IQCavityFeedbackCoarseGrid._circuit_track_cells_python = _spy
        try:
            kernel_snap = self._run_single_segment(
                True, no_beam=False, controller_kw=controller_kw
            )
        finally:
            IQCavityFeedbackCoarseGrid._circuit_track_cells_python = original

        self.assertEqual(
            len(calls),
            0,
            msg="the kernel still defers a saturated segment to Python",
        )

        python_snap = self._run_single_segment(
            False, no_beam=False, controller_kw=controller_kw
        )
        _assert_close(self, kernel_snap, python_snap)
        # Non-vacuous: the clamp really did fire.
        current = kernel_snap["I"]
        self.assertTrue(
            np.any(
                np.hypot(current.real, current.imag)
                >= controller_kw["max_output"] * (1.0 - 1e-12)
            )
        )

    def test_forward_pi_one_sample_delay(self):
        """PI controller with a one-sample loop delay (below the clamp)."""
        self._compare(
            no_beam=False,
            controller_kw={
                "gain_proportional": 1e-9,
                "gain_integral": 5e-4,
                "generator_current_bias": BIAS,
                "n_delay": 1,
            },
        )

    def test_detuned_pi(self):
        """Non-zero detuning with an active PI controller."""
        self._compare(
            no_beam=False,
            delta_omega_cavity_resonance=-6.7e3,
            controller_kw={
                "gain_proportional": 1e-9,
                "gain_integral": 5e-4,
                "generator_current_bias": BIAS,
                "n_delay": 2,
            },
        )

    def test_no_beam_carried_generator_current_off_bias(self):
        """
        Backfill segment whose carried generator current is off the bias.

        The reference drives the carried cell 0 from ``last_val_generator_``
        ``current`` but every later cell from the reset-bias generator grid;
        a kernel that held the carried value for all cells would diverge.
        This is the normal state of the first backfill segment of a
        multi-section ring on any turn >= 1 after a PI controller has
        regulated the generator current.
        """
        self._compare(
            no_beam=True,
            last_val_generator_current=0.05 + 0.03j,
        )

    def test_split_components_with_frame_rotations(self):
        """
        Both carried components plus non-unit frame rotations.

        The live multi-section / phase-loop condition: the generator and
        beam components carry distinct nonzero state and the per-passage
        rotations are away from unity, so the kernel's composition
        ``V_beam + V_gen * generator_frame_rotation`` must reproduce the
        reference multiply bit-for-bit.
        """
        self._compare(
            no_beam=False,
            v_beam_init=-2.0e6 + 4.0e5j,
            generator_frame_rotation=np.exp(-0.37j),
            kick_frame_rotation=np.exp(0.21j),
        )

    def test_split_components_pi_with_frame_rotations(self):
        """PI regulation of the kick-frame sum under non-unit rotations."""
        self._compare(
            no_beam=False,
            v_beam_init=-2.0e6 + 4.0e5j,
            generator_frame_rotation=np.exp(-0.37j),
            kick_frame_rotation=np.exp(0.21j),
            controller_kw={
                "gain_proportional": 1e-9,
                "gain_integral": 5e-4,
                "generator_current_bias": BIAS,
                "n_delay": 2,
            },
        )

    def _run_multi_section(
        self,
        use_kernel,
        *,
        last_val_generator_current=BIAS,
        backfill_phases=None,
        forward_phase=0.0,
    ):
        """
        Drive a backfill + forward two-segment layout on one path.

        Parameters
        ----------
        use_kernel
            Which path to use.
        last_val_generator_current
            Carried generator current seeding the run (off the bias exercises
            the backfill-segment drive divergence).
        backfill_phases
            Accumulated phase [rad] of each of the 20 backfill cells,
            installed as their per-cell generator and kick frame rotations;
            None installs none, so every cell takes the per-passage scalars.
        forward_phase
            Accumulated phase [rad] of the forward span, installed as the
            per-passage rotations; only used with ``backfill_phases``.

        Returns
        -------
        snapshot
            The post-run snapshot.
        """
        n_backfill, n_frwrd = 20, 44
        n = n_backfill + n_frwrd
        controller = GeneratorCurrentPIController(
            gain_proportional=1e-9,
            gain_integral=5e-4,
            generator_current_bias=BIAS,
            n_delay=2,
        )
        feedback = _make_feedback(
            use_kernel, controller=controller, voltage_setpoint=3.0e7 + 0.0j
        )
        dt = T_RF
        feedback._rf_centers = np.arange(1, n + 1) * dt
        feedback._rf_centers_lengths = np.array([n_backfill, n_frwrd])
        feedback._residual_time_last_rf_centers_calculation = 0.0
        feedback._last_rf_centers_entry = None
        feedback.antenna_voltage_coarse_grid = np.zeros(n, dtype=complex)
        feedback.antenna_voltage_gen_coarse_grid = np.zeros(n, dtype=complex)
        feedback.antenna_voltage_beam_coarse_grid = np.zeros(n, dtype=complex)
        feedback.generator_current_coarse_grid = np.full(
            n, BIAS, dtype=complex
        )
        feedback._last_val_ant_voltage_gen = 3.0e7 + 1.0e6j
        feedback._last_val_ant_voltage_beam = -1.5e6 + 2.0e5j
        feedback._last_val_ant_voltage = (
            feedback._last_val_ant_voltage_gen
            + feedback._last_val_ant_voltage_beam
        )
        feedback._last_val_generator_current = last_val_generator_current
        rng = np.random.default_rng(77)
        feedback.beam_current_forward_coarse_grid = (
            (rng.standard_normal(n_frwrd) + 1j * rng.standard_normal(n_frwrd))
            * 1e-4
        ).astype(complex)
        if backfill_phases is not None:
            self.assertEqual(len(backfill_phases), n_backfill)
            # As ``_update_frame_rotations`` builds them: the generator
            # component turns by minus the phase, the kick frame by plus it.
            feedback._cell_generator_frame_rotations = np.exp(
                -1j * np.asarray(backfill_phases)
            )
            feedback._cell_kick_frame_rotations = np.exp(
                1j * np.asarray(backfill_phases)
            )
            feedback._generator_frame_rotation = complex(
                np.exp(-1j * forward_phase)
            )
            feedback._kick_frame_rotation = complex(np.exp(1j * forward_phase))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Backfill (no-beam) segment, then the forward (beam+PI) segment.
            feedback._circuit_track_cells(
                omega_input=OMEGA_RF,
                no_beam=True,
                start_index=0,
                end_index=n_backfill,
            )
            feedback._circuit_track_cells(
                omega_input=OMEGA_RF,
                no_beam=False,
                start_index=n_backfill,
                end_index=n,
            )
        return _snapshot(feedback)

    def test_multi_section_backfill_then_forward(self):
        """Two-segment (backfill + forward) run is bit-identical."""
        kernel_snap = self._run_multi_section(True)
        python_snap = self._run_multi_section(False)
        _assert_bit_identical(self, kernel_snap, python_snap)

    def test_multi_section_carried_state_off_trivial(self):
        """
        Two-segment run with an off-bias carried generator current.

        Reproduces the live multi-section turn >= 1 condition end-to-end:
        the first backfill segment carries a regulated (off-bias)
        generator current, and the divergence must still not appear.
        """
        kernel_snap = self._run_multi_section(
            True,
            last_val_generator_current=0.05 + 0.03j,
        )
        python_snap = self._run_multi_section(
            False,
            last_val_generator_current=0.05 + 0.03j,
        )
        _assert_bit_identical(self, kernel_snap, python_snap)

    def test_multi_section_per_cell_backfill_rotations(self):
        """
        Two-segment run with its own frame rotation on every backfill cell.

        The ramped multi-section condition: each backfill cell is composed
        and regulated with the phase accumulated up to it, rising towards
        the passage's, which the forward span then takes. The kernel gets
        the rotations as per-cell arrays and the reference reads them cell
        by cell; the two must agree bit-for-bit.
        """
        rotations = {
            "backfill_phases": np.linspace(0.0, 0.28, 20),
            "forward_phase": 0.3,
        }
        kernel_snap = self._run_multi_section(True, **rotations)
        python_snap = self._run_multi_section(False, **rotations)
        _assert_bit_identical(self, kernel_snap, python_snap)
        # Non-vacuous: the per-cell kick rotations reach the loop, so the
        # backfill current differs from the passage's rotation on every cell.
        passage_snap = self._run_multi_section(
            False, backfill_phases=np.full(20, 0.3), forward_phase=0.3
        )
        self.assertFalse(
            np.array_equal(python_snap["I"][:20], passage_snap["I"][:20])
        )


class TestUndrivenGeneratorComponentNeedsNoGate(BLonDTestCase):
    """Nothing driving the generator gives exact zeros, not a branch.

    The source split used to carry a ``_generator_active`` gate: while
    nothing could source the generator component -- no controller, zero
    bias, no carried generator current and no carried generator-sourced
    voltage (which an initial or pre-fill voltage seeds) -- its update,
    the kernel's write of its grid and every composition multiply were
    skipped, so that an undriven feedback stayed bit-identical to the
    former single-state recursion.

    It was never a physics switch. With nothing driving it the component
    is identically zero, and both ``0 * rotation`` and ``x + 0`` are exact
    in IEEE double, so the identity the gate protected is a property of
    the arithmetic. These tests pin that property -- with a deliberately
    NON-unity frame rotation, which is what the skipped multiply used --
    and pin the gate itself gone.
    """

    #: A rotation far from unity: if the generator component were not
    #: exactly zero, composing it would be plainly visible.
    FRAME_ROTATION = np.exp(-0.7j)

    def _run_undriven(self, use_kernel, n=64):
        """
        Track one beam-loaded segment with nothing driving the generator.

        Parameters
        ----------
        use_kernel
            Which path to run.
        n
            Number of coarse cells.

        Returns
        -------
        snapshot
            The post-run snapshot (see :func:`_snapshot`).
        """
        feedback = _make_feedback(
            use_kernel, generator_current_bias=0.0 + 0.0j
        )
        rng = np.random.default_rng(4321)
        beam = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 1e-4
        _seed_single_segment(
            feedback,
            n,
            v_init=0.0 + 0.0j,
            i_init=0.0 + 0.0j,
            beam=beam,
            generator_current=0.0 + 0.0j,
            v_beam_init=3.0e7 + 1.0e6j,
        )
        feedback._generator_frame_rotation = self.FRAME_ROTATION
        feedback._kick_frame_rotation = np.conj(self.FRAME_ROTATION)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            feedback._circuit_track_cells(
                omega_input=OMEGA_RF,
                no_beam=False,
                start_index=0,
                end_index=n,
            )
        return _snapshot(feedback)

    def test_the_feedback_has_no_generator_active_gate(self):
        """The gate is gone, on both paths and before any tracking."""
        for use_kernel in (True, False):
            with self.subTest(use_kernel=use_kernel):
                feedback = _make_feedback(
                    use_kernel, generator_current_bias=0.0 + 0.0j
                )
                self.assertFalse(hasattr(feedback, "_generator_active"))

    def test_undriven_generator_component_is_exactly_zero(self):
        """Zero drive from a zero seed propagates to exact zeros."""
        for use_kernel in (True, False):
            with self.subTest(use_kernel=use_kernel):
                snapshot = self._run_undriven(use_kernel)
                np.testing.assert_array_equal(
                    snapshot["V_gen"],
                    np.zeros(len(snapshot["V_gen"]), dtype=complex),
                )

    def test_undriven_sum_is_exactly_the_beam_component(self):
        """The composed sum is the beam component, bit for bit.

        Composing adds ``0 * FRAME_ROTATION``, which is exactly zero, so
        the sum is the beam component even though the rotation is not
        unity -- the equality the retired gate used to assign by branch.
        """
        for use_kernel in (True, False):
            with self.subTest(use_kernel=use_kernel):
                snapshot = self._run_undriven(use_kernel)
                self.assertTrue(
                    np.array_equal(snapshot["V"], snapshot["V_beam"]),
                    msg="composed sum is not the beam component",
                )
                self.assertNotEqual(
                    complex(snapshot["V_beam"][-1]), 0.0 + 0.0j
                )

    def test_undriven_paths_stay_bit_identical(self):
        """The kernel and the reference agree on the undriven segment."""
        _assert_bit_identical(
            self, self._run_undriven(True), self._run_undriven(False)
        )


class TestControllerUpdateInterval(BLonDTestCase):
    """The loop may sample slower than the cavity model steps.

    The coarse grid is the cavity model's step, one RF period per cell by
    default -- 1.3 GHz on an RCS. No LLRF runs that fast. The two rates
    are therefore separate: ``controller_update_interval`` coarse cells
    pass between controller updates, and the command issued at an update
    is held (zero order) over them, which is what a real digital loop
    does between its own samples. The cavity keeps stepping at the fine
    rate underneath.

    The clock is free-running: it counts coarse cells across segment and
    turn boundaries rather than restarting at each span, so a passage
    does not re-phase the LLRF.
    """

    N_CELLS = 24
    INTERVAL = 4
    PI_KW = {
        "gain_proportional": 1e-9,
        "gain_integral": 5e-4,
        "generator_current_bias": BIAS,
    }

    def _run(self, use_kernel, *, interval, controller_kw=None, n=None):
        """
        Drive one regulated segment at a given update interval.

        Parameters
        ----------
        use_kernel
            Which path to run.
        interval
            Coarse cells per controller update.
        controller_kw
            Kwargs for the PI controller; the default PI tuning if None.
        n
            Number of coarse cells.

        Returns
        -------
        snapshot
            The post-run snapshot (see :func:`_snapshot`).
        """
        n = self.N_CELLS if n is None else n
        controller = GeneratorCurrentPIController(
            **(self.PI_KW if controller_kw is None else controller_kw)
        )
        feedback = _make_feedback(
            use_kernel,
            controller=controller,
            voltage_setpoint=3.0e7 + 0.0j,
            controller_update_interval=interval,
        )
        rng = np.random.default_rng(11)
        beam = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 1e-4
        _seed_single_segment(
            feedback, n, v_init=3.0e7 + 1.0e6j, i_init=BIAS, beam=beam
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            feedback._circuit_track_cells(
                omega_input=OMEGA_RF,
                no_beam=False,
                start_index=0,
                end_index=n,
            )
        return _snapshot(feedback)

    def test_the_interval_is_a_constructor_knob(self):
        """The feedback carries the interval and reports it."""
        feedback = _make_feedback(True, controller_update_interval=8)
        self.assertEqual(feedback.controller_update_interval, 8)
        self.assertEqual(_make_feedback(True).controller_update_interval, 1)

    def test_a_non_positive_interval_is_refused(self):
        """Zero or negative cells per update is not a sampling rate."""
        for interval in (0, -1):
            with self.subTest(interval=interval):
                with self.assertRaises(ValueError) as caught:
                    _make_feedback(True, controller_update_interval=interval)
                self.assertIn(
                    "controller_update_interval", str(caught.exception)
                )

    def test_interval_one_is_the_undecimated_loop(self):
        """The default is exactly the every-cell loop it replaces."""
        for use_kernel in (True, False):
            with self.subTest(use_kernel=use_kernel):
                decimated = self._run(use_kernel, interval=1)
                feedback = _make_feedback(
                    use_kernel,
                    controller=GeneratorCurrentPIController(**self.PI_KW),
                    voltage_setpoint=3.0e7 + 0.0j,
                )
                rng = np.random.default_rng(11)
                beam = (
                    rng.standard_normal(self.N_CELLS)
                    + 1j * rng.standard_normal(self.N_CELLS)
                ) * 1e-4
                _seed_single_segment(
                    feedback,
                    self.N_CELLS,
                    v_init=3.0e7 + 1.0e6j,
                    i_init=BIAS,
                    beam=beam,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    feedback._circuit_track_cells(
                        omega_input=OMEGA_RF,
                        no_beam=False,
                        start_index=0,
                        end_index=self.N_CELLS,
                    )
                _assert_bit_identical(self, decimated, _snapshot(feedback))

    def test_the_command_is_held_between_updates(self):
        """The generator current is piecewise constant over the interval."""
        for use_kernel in (True, False):
            with self.subTest(use_kernel=use_kernel):
                current = self._run(use_kernel, interval=self.INTERVAL)["I"]
                blocks = current.reshape(-1, self.INTERVAL)
                for index, block in enumerate(blocks):
                    self.assertTrue(
                        np.all(block == block[0]),
                        msg=f"block {index} is not held: {block}",
                    )
                # Non-vacuous: the held value really moves between blocks.
                self.assertEqual(len(np.unique(blocks[:, 0])), blocks.shape[0])

    def test_the_cavity_still_steps_every_cell(self):
        """Decimating the loop does not decimate the cavity model.

        The antenna voltage must keep moving cell by cell: the beam
        deposits into every coarse cell whatever the loop is doing.
        """
        voltage = self._run(True, interval=self.INTERVAL)["V"]
        steps = np.diff(voltage)
        self.assertEqual(int(np.count_nonzero(steps == 0)), 0)

    def test_the_controller_steps_once_per_interval(self):
        """The control law is evaluated once per update, not per cell."""
        controller = _ProportionalOnlyController(1.0e-9, BIAS)
        feedback = _make_feedback(
            False,
            controller=controller,
            voltage_setpoint=3.0e7 + 0.0j,
            controller_update_interval=self.INTERVAL,
        )
        rng = np.random.default_rng(3)
        beam = (
            rng.standard_normal(self.N_CELLS)
            + 1j * rng.standard_normal(self.N_CELLS)
        ) * 1e-4
        _seed_single_segment(
            feedback,
            self.N_CELLS,
            v_init=3.0e7 + 1.0e6j,
            i_init=BIAS,
            beam=beam,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            feedback._circuit_track_cells(
                omega_input=OMEGA_RF,
                no_beam=False,
                start_index=0,
                end_index=self.N_CELLS,
            )
        self.assertEqual(controller.n_updates, self.N_CELLS // self.INTERVAL)

    def test_the_two_paths_agree_when_decimated(self):
        """Kernel and reference stay bit-identical with the hold."""
        _assert_bit_identical(
            self,
            self._run(True, interval=self.INTERVAL),
            self._run(False, interval=self.INTERVAL),
        )

    def test_the_update_clock_runs_free_across_spans(self):
        """A new span continues the clock instead of re-phasing it.

        Two six-cell spans at an interval of four update at global cells
        0 and 4 in the first and at global cell 8 -- local cell 2 -- in
        the second. A clock that restarted per span would update at local
        0 and 4 instead, i.e. six times per twelve cells rather than
        three.
        """
        controller = _ProportionalOnlyController(1.0e-9, BIAS)
        feedback = _make_feedback(
            False,
            controller=controller,
            voltage_setpoint=3.0e7 + 0.0j,
            controller_update_interval=self.INTERVAL,
        )
        rng = np.random.default_rng(4)
        beam = (rng.standard_normal(12) + 1j * rng.standard_normal(12)) * 1e-4
        _seed_single_segment(
            feedback, 12, v_init=3.0e7 + 1.0e6j, i_init=BIAS, beam=beam
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for start, end in ((0, 6), (6, 12)):
                feedback._circuit_track_cells(
                    omega_input=OMEGA_RF,
                    no_beam=False,
                    start_index=start,
                    end_index=end,
                )
        self.assertEqual(controller.n_updates, 3)
        current = feedback.generator_current_coarse_grid
        changed = 1 + np.flatnonzero(np.diff(current) != 0)
        np.testing.assert_array_equal(changed, np.array([4, 8]))


class TestPerSegmentCoarseStep(BLonDTestCase):
    """
    A segment steps by one bulk step, so ``B`` and ``W`` are per segment.

    The centres of a segment are ``np.arange`` samples of one design
    frequency, so every step after the first is the same physical step; the
    handful of values ``np.diff`` returns differ only by rounding. Both paths
    take the step into the first cell (the segment or turn boundary) and one
    bulk step for every later cell, and a segment whose centres are not
    uniform is refused rather than re-stepped cell by cell.
    """

    V_INIT = 3.0e7 + 1.0e6j
    N_CELLS = 64
    #: The live residual the boundary step of a hand-built grid adds.
    RESIDUAL = 0.2 * T_RF

    def _jittered_feedback(self, use_kernel):
        """
        Feedback on a grid uniform to 1e-13 of an RF period.

        The interior centres are moved off the uniform grid by up to
        ``1e-13 * T_RF``: far below anything physical and inside the
        uniformity tolerance, but -- unlike rounding jitter, which the
        propagator does not resolve -- large enough that stepping by the
        cell-by-cell differences would change the voltage.

        Parameters
        ----------
        use_kernel
            Value for ``use_numba_envelope_kernel``.

        Returns
        -------
        feedback
            The seeded feedback (no beam, not the first turn).
        """
        feedback = _make_feedback(use_kernel)
        _seed_single_segment(
            feedback,
            self.N_CELLS,
            v_init=self.V_INIT,
            i_init=BIAS,
            beam=None,
        )
        offsets = np.random.default_rng(3).uniform(-1.0, 1.0, self.N_CELLS)
        offsets[:2] = 0.0  # the first spacing is the segment's step
        feedback._rf_centers = (
            0.37 * T_RF
            + np.arange(self.N_CELLS) * (T_RF / 1.3)
            + offsets * 1.0e-13 * T_RF
        )
        feedback._residual_time_last_rf_centers_calculation = self.RESIDUAL
        feedback._last_rf_centers_entry = 0.0  # not the first turn
        return feedback

    def test_the_grid_really_jitters(self):
        """Precondition: the cell-by-cell differences are not one value."""
        centers = self._jittered_feedback(False)._rf_centers
        self.assertGreater(len(np.unique(np.diff(centers))), 1)

    def test_every_cell_after_the_first_steps_by_the_bulk_step(self):
        expected = self._jittered_feedback(False)
        centers = expected._rf_centers
        first_step = float(centers[0] + self.RESIDUAL)
        bulk_step = float(centers[1] - centers[0])
        for index in range(self.N_CELLS):
            step = first_step if index == 0 else bulk_step
            expected.cavity_response(
                OMEGA_RF * step,
                coarse_grid_index_to_update=index,
                relative_detuning=0.0,
                no_beam=True,
            )

        for use_kernel in (False, True):
            with self.subTest(use_kernel=use_kernel):
                feedback = self._jittered_feedback(use_kernel)
                feedback._circuit_track_cells(
                    omega_input=OMEGA_RF,
                    no_beam=True,
                    start_index=0,
                    end_index=self.N_CELLS,
                )
                _assert_bit_identical(
                    self, _snapshot(feedback), _snapshot(expected)
                )

    def test_a_non_uniform_segment_is_refused(self):
        for use_kernel in (False, True):
            with self.subTest(use_kernel=use_kernel):
                feedback = self._jittered_feedback(use_kernel)
                feedback._rf_centers = feedback._rf_centers.copy()
                feedback._rf_centers[self.N_CELLS // 2] += 0.3 * T_RF
                with self.assertRaisesRegex(AssertionError, "not uniform"):
                    feedback._circuit_track_cells(
                        omega_input=OMEGA_RF,
                        no_beam=True,
                        start_index=0,
                        end_index=self.N_CELLS,
                    )


class TestDegenerateCoarseSteps(BLonDTestCase):
    """
    First-cell seeding, coincident points and empty segments.

    The per-cell reference loop (``_circuit_track_cells_python``) and its
    vectorised twin (``_coarse_step_sizes``) share the first-cell special
    cases; degenerate (coincident / zero-step) grids must defer the kernel
    path to the reference loop, the only one that duplicates the previous
    cell into the coincident one. A segment's centres are equally spaced,
    so a coincidence is a zero step across the segment boundary, into the
    first cell, whose predecessor is the state carried into the grid.
    """

    V_INIT = 3.0e7 + 1.0e6j

    def _coincident_grid_feedback(self, use_kernel, step_offset=0.0):
        """
        Feedback whose first centre coincides with the carried state.

        The first centre sits at local time zero and the preceding tail is
        ``step_offset``, so the step across the boundary into it is zero.

        Parameters
        ----------
        use_kernel
            Value for ``use_numba_envelope_kernel``.
        step_offset
            The preceding segment's tail [s]; a tiny negative value makes
            the degenerate step a few-ULP negative one instead of an exact
            zero.

        Returns
        -------
        feedback
            The seeded feedback (4 cells, no beam, not the first turn).
        """
        feedback = _make_feedback(use_kernel)
        _seed_single_segment(
            feedback, 4, v_init=self.V_INIT, i_init=BIAS, beam=None
        )
        feedback._rf_centers = np.array(
            [0.0 * T_RF, 1.0 * T_RF, 2.0 * T_RF, 3.0 * T_RF]
        )
        feedback._residual_time_last_rf_centers_calculation = step_offset
        feedback._last_rf_centers_entry = 0.0  # not the first turn
        return feedback

    def test_first_turn_single_cell_segment_uses_own_period_step(self):
        """
        A one-cell first-ever segment steps by its own coarse period.

        With a single centre in the segment there is no next centre to take
        the step proxy from, so the reference loop falls back to this
        segment's own coarse step ``n * t_rf`` at ``omega_input`` -- not the
        (meaningless) local time of the centre.
        """
        feedback = _make_feedback(False)
        _seed_single_segment(
            feedback, 1, v_init=self.V_INIT, i_init=BIAS, beam=None
        )
        # Park the only centre OFF the coarse period so a wrong local-time
        # step would produce a distinguishable voltage.
        feedback._rf_centers = np.array([0.3 * T_RF])
        feedback._circuit_track_cells_python(
            OMEGA_RF, no_beam=True, start_index=0, end_index=1
        )
        step = 2.0 * np.pi / OMEGA_RF  # n_rf_periods_per_coarse_grid == 1
        expected = feedback._advance_coarse_voltage(
            v_prev=self.V_INIT,
            generator_current=BIAS,
            beam_current=0.0,
            omega_times_dt=OMEGA_RF * step,
            relative_detuning=0.0,
        )
        wrong = feedback._advance_coarse_voltage(
            v_prev=self.V_INIT,
            generator_current=BIAS,
            beam_current=0.0,
            omega_times_dt=OMEGA_RF * 0.3 * T_RF,
            relative_detuning=0.0,
        )
        self.assertEqual(feedback.antenna_voltage_coarse_grid[0], expected)
        self.assertNotEqual(
            feedback.antenna_voltage_coarse_grid[0],
            wrong,
            msg="the period proxy is indistinguishable from the local time",
        )

    def test_single_cell_segment_vectorised_step_matches_the_reference(self):
        """The vectorised twin uses the same one-cell period proxy."""
        feedback = _make_feedback(True)
        _seed_single_segment(
            feedback, 1, v_init=self.V_INIT, i_init=BIAS, beam=None
        )
        feedback._rf_centers = np.array([0.3 * T_RF])
        delta_t = feedback._coarse_step_sizes(OMEGA_RF, 0, 1)
        np.testing.assert_array_equal(delta_t, [2.0 * np.pi / OMEGA_RF])

    def test_coincident_points_warn_and_duplicate_the_cell(self):
        """
        A centre coinciding with its predecessor warns and duplicates it.

        A coincident centre carries zero elapsed time, so the correct
        antenna voltage there is the previous state, ``V(t + 0) = V(t)`` --
        for the first cell the state carried into the grid. The cell must
        hold that value, so the following cell advances from the real
        carried voltage.
        """
        feedback = self._coincident_grid_feedback(False)
        with self.assertWarnsRegex(
            UserWarning, "double taking of rf_centers value, duplicating"
        ):
            feedback._circuit_track_cells_python(
                OMEGA_RF, no_beam=True, start_index=0, end_index=4
            )
        # The coincident cell holds the carried state...
        self.assertEqual(feedback.antenna_voltage_coarse_grid[0], self.V_INIT)
        self.assertEqual(feedback.generator_current_coarse_grid[0], BIAS)
        # ...and the next cell advances from it, not from zero.
        self.assertEqual(
            feedback.antenna_voltage_coarse_grid[1],
            feedback._advance_coarse_voltage(
                v_prev=feedback.antenna_voltage_coarse_grid[0],
                generator_current=feedback.generator_current_coarse_grid[0],
                beam_current=0,
                omega_times_dt=OMEGA_RF * T_RF,
                relative_detuning=0.0,
            ),
        )
        self.assertTrue(
            np.all(np.isfinite(feedback.antenna_voltage_coarse_grid))
        )

    def test_few_ulp_negative_step_is_clamped_not_asserted(self):
        """
        A few-ULP negative step is floating-point noise, not an error.

        The reference loop clamps it to zero (then handled as a coincident
        point) instead of tripping the hard ordering assertion.
        """
        # In (-1e-9 * rf_period, 0): well inside the clamp band.
        feedback = self._coincident_grid_feedback(
            False, step_offset=-1e-10 * T_RF
        )
        with self.assertWarnsRegex(
            UserWarning, "double taking of rf_centers value, duplicating"
        ):
            # Must NOT raise AssertionError on the negative step.
            feedback._circuit_track_cells_python(
                OMEGA_RF, no_beam=True, start_index=0, end_index=4
            )
        self.assertEqual(feedback.antenna_voltage_coarse_grid[0], self.V_INIT)
        self.assertNotEqual(feedback.antenna_voltage_coarse_grid[3], 0.0)

    def test_degenerate_segment_defers_the_kernel_to_the_reference(self):
        """
        A zero coarse step makes the kernel take the reference path.

        ``_coarse_step_sizes`` reports the degenerate segment with ``None``
        and ``_circuit_track_cells_kernel`` then runs the pure-Python loop,
        whose duplicate-and-warn behaviour (the warning below) and result
        must appear bit-for-bit.
        """
        kernel_feedback = self._coincident_grid_feedback(True)
        self.assertIsNone(kernel_feedback._coarse_step_sizes(OMEGA_RF, 0, 4))
        with self.assertWarnsRegex(
            UserWarning, "double taking of rf_centers value, duplicating"
        ):
            kernel_feedback._circuit_track_cells_kernel(
                OMEGA_RF, no_beam=True, start_index=0, end_index=4
            )

        python_feedback = self._coincident_grid_feedback(False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            python_feedback._circuit_track_cells_python(
                OMEGA_RF, no_beam=True, start_index=0, end_index=4
            )
        self.assertTrue(
            np.array_equal(
                kernel_feedback.antenna_voltage_coarse_grid,
                python_feedback.antenna_voltage_coarse_grid,
            ),
            msg="kernel fallback differs from the reference path",
        )

    def test_empty_segment_is_a_no_op_on_the_kernel_path(self):
        """``start_index == end_index`` leaves the grids untouched."""
        feedback = _make_feedback(True)
        _seed_single_segment(
            feedback, 4, v_init=self.V_INIT, i_init=BIAS, beam=None
        )
        feedback.antenna_voltage_coarse_grid[:] = 7.0 + 3.0j  # sentinel
        voltage_before = feedback.antenna_voltage_coarse_grid.copy()
        current_before = feedback.generator_current_coarse_grid.copy()
        feedback._circuit_track_cells_kernel(
            OMEGA_RF, no_beam=True, start_index=2, end_index=2
        )
        np.testing.assert_array_equal(
            feedback.antenna_voltage_coarse_grid, voltage_before
        )
        np.testing.assert_array_equal(
            feedback.generator_current_coarse_grid, current_before
        )


class _ProportionalOnlyController(GeneratorCurrentController):
    """
    Minimal non-PI controller implementing only the abstract interface.

    Carries no gains, delay line or error integral, so a feedback that reaches
    for :class:`GeneratorCurrentPIController` internals cannot drive it.
    """

    def __init__(self, gain: float, bias: complex):
        self.gain = gain
        self.bias = bias
        self.n_updates = 0

    def update_generator_current(
        self, error: complex, delta_t: float
    ) -> complex:
        """
        Map the error to a current with a pure proportional law.

        Parameters
        ----------
        error
            Antenna-voltage error of this sample [V].
        delta_t
            Time step of this sample [s]; unused by this law.

        Returns
        -------
        generator_current
            The generator-current command for this sample [A].
        """
        self.n_updates += 1
        return self.bias + self.gain * error


class TestControllerAbstractionContract(BLonDTestCase):
    """Any ``GeneratorCurrentController`` drives the default (kernel) path."""

    N_CELLS = 32

    def _run(self, use_kernel):
        """
        Drive one forward segment with a non-PI controller attached.

        Parameters
        ----------
        use_kernel
            Which path to select.

        Returns
        -------
        voltage, current, n_updates
            The coarse grids and the controller's own update count.
        """
        n = self.N_CELLS
        controller = _ProportionalOnlyController(1.0e-9, BIAS)
        feedback = _make_feedback(
            use_kernel, controller=controller, voltage_setpoint=3.0e7 + 0.0j
        )
        rng = np.random.default_rng(5)
        beam = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 1e-4
        _seed_single_segment(
            feedback, n, v_init=3.0e7 + 1.0e6j, i_init=BIAS, beam=beam
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            feedback._circuit_track_cells(
                omega_input=OMEGA_RF,
                no_beam=False,
                start_index=0,
                end_index=n,
            )
        return (
            feedback.antenna_voltage_coarse_grid.copy(),
            feedback.generator_current_coarse_grid.copy(),
            controller.n_updates,
        )

    def test_non_pi_controller_runs_on_the_default_path(self):
        """The default path honours the interface, not a concrete PI class.

        The abstract controller promises the feedback 'does not need to know
        the control law'. Reaching for PI-only attributes on the compiled path
        broke every other implementation of the interface.
        """
        voltage, current, n_updates = self._run(True)
        self.assertEqual(n_updates, self.N_CELLS)
        self.assertTrue(np.all(np.isfinite(voltage)))
        self.assertTrue(np.all(np.isfinite(current)))

    def test_non_pi_controller_matches_the_python_path(self):
        """A controller without a compiled scan still matches the reference."""
        kernel_voltage, kernel_current, _ = self._run(True)
        python_voltage, python_current, _ = self._run(False)
        self.assertTrue(
            np.array_equal(kernel_voltage, python_voltage),
            msg="antenna voltage differs between kernel and python paths",
        )
        self.assertTrue(
            np.array_equal(kernel_current, python_current),
            msg="generator current differs between kernel and python paths",
        )


class TestProportionalControllerKernel(BLonDTestCase):
    """The P controller's compiled scan reproduces its reference path.

    Byte-for-byte while the klystron clamp is idle; to
    :data:`SATURATED_RTOL` once it fires, where numpy's and numba's complex
    ``abs`` differ by an ULP.
    """

    N_CELLS = 48
    SETPOINT = 3.0e7 + 0.0j

    def _run(
        self, use_kernel, *, interval, max_output, delta_omega_cavity_resonance
    ):
        controller = GeneratorCurrentPController(
            gain_proportional=1.0e-9,
            generator_current_bias=BIAS,
            n_delay=3,
            max_output=max_output,
        )
        feedback = _make_feedback(
            use_kernel,
            controller=controller,
            voltage_setpoint=self.SETPOINT,
            delta_omega_cavity_resonance=delta_omega_cavity_resonance,
            controller_update_interval=interval,
        )
        rng = np.random.default_rng(5)
        beam = (
            rng.standard_normal(self.N_CELLS)
            + 1j * rng.standard_normal(self.N_CELLS)
        ) * 1e-4
        _seed_single_segment(
            feedback,
            self.N_CELLS,
            v_init=3.0e7 + 1.0e6j,
            i_init=BIAS,
            beam=beam,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            feedback._circuit_track_cells(
                omega_input=OMEGA_RF,
                no_beam=False,
                start_index=0,
                end_index=self.N_CELLS,
            )
        return {
            "V": feedback.antenna_voltage_coarse_grid.copy(),
            "V_gen": feedback.antenna_voltage_gen_coarse_grid.copy(),
            "V_beam": feedback.antenna_voltage_beam_coarse_grid.copy(),
            "I": feedback.generator_current_coarse_grid.copy(),
            "delay": list(controller._delay_line),
        }

    def test_kernel_matches_the_reference_path(self):
        for interval in (1, 4):
            for delta_omega_cavity_resonance in (0.0, 2.0e5):
                for max_output in (None, 0.02001):
                    with self.subTest(
                        interval=interval,
                        delta_omega_cavity_resonance=delta_omega_cavity_resonance,
                        max_output=max_output,
                    ):
                        settings = dict(
                            interval=interval,
                            max_output=max_output,
                            delta_omega_cavity_resonance=delta_omega_cavity_resonance,
                        )
                        kernel = self._run(True, **settings)
                        python = self._run(False, **settings)
                        if max_output is None:
                            for key in ("V", "V_gen", "V_beam", "I"):
                                self.assertTrue(
                                    np.array_equal(kernel[key], python[key]),
                                    msg=f"{key} differs between the paths",
                                )
                        else:
                            # Non-vacuous: the clamp really fired.
                            self.assertTrue(
                                np.any(
                                    np.isclose(
                                        np.abs(kernel["I"]),
                                        max_output,
                                        rtol=1e-12,
                                    )
                                )
                            )
                            _assert_close(self, kernel, python)
                        np.testing.assert_allclose(
                            kernel["delay"],
                            python["delay"],
                            rtol=SATURATED_RTOL,
                        )

    def test_runs_on_the_compiled_path(self):
        """It supplies its own scan, so no span falls back to Python."""
        original = IQCavityFeedbackCoarseGrid._circuit_track_cells_python
        calls = []

        def _spy(self, *args, **kwargs):
            calls.append(1)
            return original(self, *args, **kwargs)

        IQCavityFeedbackCoarseGrid._circuit_track_cells_python = _spy
        try:
            self._run(
                True,
                interval=1,
                max_output=None,
                delta_omega_cavity_resonance=0.0,
            )
        finally:
            IQCavityFeedbackCoarseGrid._circuit_track_cells_python = original
        self.assertEqual(len(calls), 0)


class TestCavityModelCarriesNoControlLaw(BLonDTestCase):
    """The envelope kernel is the cavity; the laws close the loop around it.

    Each controller owns a compiled closed-loop scan that composes the
    shared cavity model with its own law. The cavity model itself never
    sees a gain, an integral or a delay line.
    """

    N_CELLS = 40

    def _span(self):
        rng = np.random.default_rng(13)
        n = self.N_CELLS

        def unit(scale):
            return np.exp(1j * scale * rng.standard_normal(n))

        return {
            "voltage_multiplier": (1.0 - 1e-4) * unit(1e-3),
            "drive_weight": (1.0 - 5e-5) * unit(1e-3),
            "omega_times_dt": np.full(n, 2.0 * np.pi),
            "beam_current": 1e-2
            * (rng.standard_normal(n) + 1j * rng.standard_normal(n)),
            "generator_frame_rotation": unit(1e-2),
            "kick_frame_rotation": unit(1e-2),
            "error_frame_rotation": unit(1e-2),
            "beam_step_rotation": np.ones(n, dtype=np.complex128),
        }

    def test_the_cavity_model_module_holds_no_closed_loop(self):
        from blond.physics.feedbacks import envelope_kernel

        self.assertTrue(hasattr(envelope_kernel, "propagate_envelope_cell"))
        self.assertTrue(hasattr(envelope_kernel, "envelope_open_loop_scan"))
        for name in ("envelope_pi_scan", "envelope_p_scan"):
            self.assertFalse(hasattr(envelope_kernel, name), msg=name)

    def test_the_cavity_model_takes_no_control_argument(self):
        import inspect

        from blond.physics.feedbacks.envelope_kernel import (
            envelope_open_loop_scan,
            propagate_envelope_cell,
        )

        for function in (propagate_envelope_cell, envelope_open_loop_scan):
            names = inspect.signature(function.py_func).parameters
            for word in ("gain", "integral", "delay", "setpoint", "max_out"):
                with self.subTest(function=function.__name__, word=word):
                    self.assertFalse(any(word in name for name in names))

    def test_an_empty_cell_leaves_an_empty_cavity_at_positive_zero(self):
        """No beam and no drive keep every component exactly ``+0.0``.

        The beam drive is formed as ``0 - 0.5 I_b``, as in the Python
        reference, which calls one drive function per source with the
        other source's current at zero. The shorter ``-0.5 I_b`` has the
        same value but a ``-0.0`` where the reference has ``+0.0``, and
        that zero survives when an empty cavity is stepped by more than a
        quarter turn (a step rotation with a negative real part turns the
        carried ``+0.0`` into ``-0.0`` first). Pinned over both signs of
        the multiplier's and the weight's imaginary parts, which decide
        where a negative zero survives the complex products.
        """
        from blond.physics.feedbacks.envelope_kernel import (
            propagate_envelope_cell,
        )

        zero = 0.0 + 0.0j
        for step in (0.0, 0.3, 2.0, -2.0):
            for multiplier_sign in (1.0, -1.0):
                for weight_sign in (1.0, -1.0):
                    with self.subTest(
                        step=step,
                        multiplier_sign=multiplier_sign,
                        weight_sign=weight_sign,
                    ):
                        components = propagate_envelope_cell(
                            zero,
                            zero,
                            zero,
                            zero,
                            2.0 * np.pi,
                            complex(1.0 - 1e-4, multiplier_sign * 1e-4),
                            complex(1.0 - 5e-5, weight_sign * 1e-5),
                            R_OVER_Q,
                            1.0 + 0.0j if step == 0.0 else np.exp(1j * step),
                            np.exp(0.3j),
                        )
                        for component in components:
                            self.assertEqual(component, 0.0)
                            self.assertFalse(np.signbit(component.real))
                            self.assertFalse(np.signbit(component.imag))

    def test_both_laws_reduce_to_the_open_loop_cavity_at_zero_gain(self):
        """Closing the loop with no gain adds nothing to the cavity model.

        With both gains zero each law commands the bias at every sample,
        so the closed-loop scans must reproduce the open-loop cavity driven
        by that bias bit for bit -- the check that the shared cavity model
        is what both of them propagate.
        """
        from blond.physics.feedbacks.control_law_kernels import (
            envelope_p_scan,
            envelope_pi_scan,
        )
        from blond.physics.feedbacks.envelope_kernel import (
            envelope_open_loop_scan,
        )

        span = self._span()
        n = self.N_CELLS
        voltage_gen_init = 3.0e7 + 1.0e6j
        voltage_beam_init = -2.0e5 + 4.0e5j

        def outputs():
            return (
                np.empty(n, dtype=np.complex128),
                np.empty(n, dtype=np.complex128),
                np.empty(n, dtype=np.complex128),
                np.full(n, BIAS, dtype=np.complex128),
            )

        open_gen, open_beam, open_sum, open_current = outputs()
        envelope_open_loop_scan(
            span["voltage_multiplier"],
            span["drive_weight"],
            span["omega_times_dt"],
            span["beam_current"],
            open_gen,
            open_beam,
            open_sum,
            open_current,
            voltage_gen_init,
            voltage_beam_init,
            BIAS,
            R_OVER_Q,
            span["generator_frame_rotation"],
            span["beam_step_rotation"],
        )

        def closed(scan, law_state):
            gen, beam, total, current = outputs()
            scan(
                span["voltage_multiplier"],
                span["drive_weight"],
                span["omega_times_dt"],
                span["beam_current"],
                gen,
                beam,
                total,
                current,
                voltage_gen_init,
                voltage_beam_init,
                BIAS,
                R_OVER_Q,
                span["generator_frame_rotation"],
                span["kick_frame_rotation"],
                span["error_frame_rotation"],
                span["beam_step_rotation"],
                3,
                1,
                3.0e7 + 0.0j,
                np.zeros(n, dtype=np.complex128),
                np.zeros(n, dtype=np.complex128),
                OMEGA_RF,
                *law_state,
            )
            return gen, beam, total, current

        pi = closed(
            envelope_pi_scan,
            (
                0.0,
                0.0,
                BIAS,
                np.zeros(2, dtype=np.complex128),
                0,
                0.0 + 0.0j,
                np.inf,
            ),
        )
        p = closed(
            envelope_p_scan,
            (0.0, BIAS, np.zeros(2, dtype=np.complex128), 0, np.inf),
        )
        reference = (open_gen, open_beam, open_sum, open_current)
        for law, result in (("PI", pi), ("P", p)):
            for name, got, expected in zip(
                ("V_gen", "V_beam", "V", "I"), result, reference
            ):
                with self.subTest(law=law, grid=name):
                    self.assertTrue(np.array_equal(got, expected))


if __name__ == "__main__":
    unittest.main()
