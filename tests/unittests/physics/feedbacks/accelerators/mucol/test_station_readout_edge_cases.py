"""
Edge cases of the feedback's station readout that had no coverage.

Three behaviours were added or changed without a test pinning them:

* the zero-parent-voltage guard in
  :meth:`IQCavityFeedbackCoarseGrid._write_station_readout`, which stops a
  harmonic driven at ``V = 0`` from poisoning the summed gap voltage with
  ``NaN``;
* the one-shot warning emitted when a station carries several cavity
  feedbacks whose profile grids differ, since every feedback's per-bin
  corrections are applied on the FIRST feedback's grid;
* the three grids :meth:`InducedVoltageObservationCR.total_voltage` can meet
  -- no feedback, feedback sharing the wakefield's profile, and feedback on
  a different profile -- after that observable was changed to INCLUDE the
  feedback correction instead of refusing the configuration.
"""

import unittest
import warnings
from unittest.mock import Mock, patch

import numpy as np

from blond import (
    Beam,
    BiGaussian,
    ConstantMagneticCycle,
    DriftSimple,
    Ring,
    Simulation,
    SingleHarmonicRFStation,
    StaticProfile,
    backend,
    mu_plus,
)
from blond.generals.cupy_.no_cupy_import import copy_to_cpu
from blond.physics.feedbacks.cavity_feedback import IQCavityFeedbackCoarseGrid
from blond.testing.backend_testing import BLonDTestCase

#: RCS1-like cavity and ring, shared with the sibling beam-loading tests.
R_OVER_Q = 518.0
Q_L = 1.29e4
ALPHA_P = 10.395e-4
CIRCUMFERENCE = 5990.0
ENERGY = 63e9
HARMONIC = 2590
INTENSITY = 2.7e12
V_DESIGN = 30e6
N_SLICES = 256
N_MACROPARTICLES = 1000
N_TURNS = 2


def _feedback(profile):
    """Operating-point feedback on `profile`."""
    return IQCavityFeedbackCoarseGrid(
        profile=profile,
        R_over_Q=R_OVER_Q,
        Q_L=Q_L,
        generator_current_bias=V_DESIGN / (2.0 * R_OVER_Q * Q_L),
        n_cavities=1,
        initial_voltage=V_DESIGN,
        n_rf_periods_per_coarse_grid=1,
        delta_omega_cavity_resonance=0.0,
    )


def _tracked(n_slices=N_SLICES):
    """Track the cheap single-station fixture; return feedback and profile."""
    cycle = ConstantMagneticCycle(
        reference_particle=mu_plus, value=ENERGY, in_unit="total energy"
    )
    t_rev = cycle.get_t_rev_init(CIRCUMFERENCE, particle_type=mu_plus)
    t_rf = t_rev / HARMONIC

    profile = StaticProfile.from_rad(np.pi * 1.5, np.pi * 4.5, n_slices, t_rf)
    feedback = _feedback(profile)
    rf_station = SingleHarmonicRFStation(
        voltage=V_DESIGN,
        phi_rf=0.0,
        harmonic=HARMONIC,
        cavity_feedback=feedback,
    )
    ring = Ring(circumference=CIRCUMFERENCE, check_section_indices=False)
    drift = DriftSimple(
        orbit_length=CIRCUMFERENCE, momentum_compaction_factor=ALPHA_P
    )
    ring.add_elements([drift, rf_station], reorder=False)
    simulation = Simulation(ring=ring, magnetic_cycle=cycle)

    beam = Beam(intensity=INTENSITY, particle_type=mu_plus)
    beam.reference.total_energy = ENERGY
    simulation.prepare_beam(
        beam=beam,
        preparation_routine=BiGaussian(
            n_macroparticles=N_MACROPARTICLES,
            sigma_dt=0.06 * t_rf,
            sigma_dE=1.5e7,
            seed=7,
            reinsertion=True,
        ),
    )
    # The bunch is matched about dt = 0; the profile window covers the
    # second RF period.
    beam._dt.array_local += t_rf
    simulation.run_simulation((beam,), n_turns=N_TURNS, show_progressbar=False)
    return feedback, rf_station, profile


class TestZeroParentVoltageGuard(BLonDTestCase):
    """A harmonic driven at V = 0 must not produce a NaN correction."""

    def test_zero_voltage_gives_a_zero_correction_not_nan(self):
        """The correction is zeroed, so the gap voltage stays finite."""
        feedback, _, _ = _tracked()

        # Same readout, but with the parent station reporting no voltage.
        feedback.get_voltage_from_parent_rf_station = lambda: 0.0
        feedback._write_station_readout()

        correction = copy_to_cpu(
            np.asarray(feedback.relative_voltage_correction)
        )
        self.assertTrue(np.all(np.isfinite(correction)))
        self.assertTrue(
            np.any(copy_to_cpu(feedback.antenna_voltage_fine_grid) != 0.0)
        )
        np.testing.assert_array_equal(correction, np.zeros_like(correction))

    def test_non_zero_voltage_still_divides(self):
        """The guard must not disturb the ordinary path."""
        feedback, station, _ = _tracked()
        voltage = float(station.get_main_harmonic_voltage())

        feedback._write_station_readout()
        guarded = copy_to_cpu(
            np.asarray(feedback.relative_voltage_correction)
        ).copy()

        self.assertGreater(voltage, 0.0)
        magnitude = np.abs(copy_to_cpu(feedback.antenna_voltage_fine_grid))
        np.testing.assert_allclose(guarded, magnitude / voltage, rtol=1e-14)
        # The bunch is in the window, so the correction is not a constant.
        self.assertGreater(np.ptp(guarded), 1e-4)


class TestMultipleFeedbackGridWarning(BLonDTestCase):
    """Several feedbacks share the FIRST one's grid; say so, once."""

    @staticmethod
    def _warnings_for(second_profile, first_profile):
        """Warnings raised by repeated lookups on a two-feedback station."""
        from blond.physics.rf_station import MultiHarmonicRFStation

        station = Mock()
        station.section_index = 0
        station._multi_feedback_grid_reported = False
        first = Mock()
        first.profile = first_profile
        second = Mock()
        second.profile = second_profile
        station.cavity_feedback_list = [first, second]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(5):  # many turns: the warning is one-shot
                MultiHarmonicRFStation._first_attached_feedback_profile(
                    station
                )
        return [w for w in caught if "profile" in str(w.message).lower()]

    def test_same_grid_is_silent(self):
        """Feedbacks sharing one profile need no warning."""
        _, _, profile = _tracked()
        self.assertEqual(len(self._warnings_for(profile, profile)), 0)

    def test_different_grid_warns_exactly_once(self):
        """A differing grid is reported, and only on the first turn."""
        _, _, profile = _tracked()
        other, _, _ = _tracked(n_slices=N_SLICES // 2)
        self.assertEqual(len(self._warnings_for(other.profile, profile)), 1)

    def test_single_feedback_is_silent(self):
        """One feedback cannot disagree with itself."""
        from blond.physics.rf_station import MultiHarmonicRFStation

        _, _, profile = _tracked()
        station = Mock()
        station.section_index = 0
        station._multi_feedback_grid_reported = False
        only = Mock()
        only.profile = profile
        station.cavity_feedback_list = [only, None]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            found = MultiHarmonicRFStation._first_attached_feedback_profile(
                station
            )
        self.assertIs(found, profile)
        self.assertEqual(
            [w for w in caught if "profile" in str(w.message).lower()], []
        )


class TestTotalVoltageGridResolution(BLonDTestCase):
    """`total_voltage` must include the feedback, on the wakefield's grid."""

    @staticmethod
    def _observable(wake_grid):
        """An observable whose wakefield sits on `wake_grid`."""
        from blond.handle_results.observables_as_elements import (
            InducedVoltageObservationCR,
        )

        wake_field = Mock()
        wake_field.profile = Mock()
        wake_field.profile.hist_x = wake_grid
        observable = InducedVoltageObservationCR.__new__(
            InducedVoltageObservationCR
        )
        observable._wake_field = wake_field
        observable._grid_mismatch_reported = False
        return observable

    def test_no_feedback_uses_the_plain_rf_drive(self):
        """Without a feedback the uncorrected gap voltage is recorded."""
        grid = backend.linspace(0.0, 1e-9, 32)
        observable = self._observable(grid)
        expected = backend.linspace(1.0, 2.0, 32) * 1e6

        parent = Mock()
        parent.any_feedback_not_none = False
        parent.calc_gap_voltage_without_feedbacks = lambda g: expected

        got = observable._rf_gap_voltage_on_profile_grid(parent)
        np.testing.assert_array_equal(copy_to_cpu(got), copy_to_cpu(expected))

    def test_same_grid_uses_the_feedback_values_directly(self):
        """A shared grid needs no interpolation and emits no warning."""
        grid = backend.linspace(0.0, 1e-9, 32)
        observable = self._observable(grid)
        corrected = backend.linspace(3.0, 4.0, 32) * 1e6

        parent = Mock()
        parent.any_feedback_not_none = True
        feedback = Mock()
        feedback.profile = Mock()
        feedback.profile.hist_x = grid  # the very same object
        parent.cavity_feedback_list = [feedback]
        parent.calc_gap_voltage_with_feedbacks = lambda: corrected

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = observable._rf_gap_voltage_on_profile_grid(parent)

        np.testing.assert_array_equal(copy_to_cpu(got), copy_to_cpu(corrected))
        self.assertEqual(
            [w for w in caught if "grid" in str(w.message).lower()], []
        )

    def test_different_grid_interpolates_and_warns_once(self):
        """A differing grid is interpolated, and reported exactly once."""
        wake_grid = backend.linspace(0.0, 1e-9, 64)
        feedback_grid = backend.linspace(0.0, 1e-9, 32)
        observable = self._observable(wake_grid)
        # a straight line, so interpolation is exact and the assertion is
        # about the GRID, not about interpolation error
        corrected = 1e6 + 2e6 * feedback_grid / 1e-9

        parent = Mock()
        parent.any_feedback_not_none = True
        feedback = Mock()
        feedback.profile = Mock()
        feedback.profile.hist_x = feedback_grid
        parent.cavity_feedback_list = [feedback]
        parent.calc_gap_voltage_with_feedbacks = lambda: corrected

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(4):  # many turns: the warning is one-shot
                got = observable._rf_gap_voltage_on_profile_grid(parent)

        got = copy_to_cpu(got)
        self.assertEqual(len(got), len(wake_grid))
        np.testing.assert_allclose(
            got, 1e6 + 2e6 * copy_to_cpu(wake_grid) / 1e-9, rtol=1e-12
        )
        self.assertEqual(
            len([w for w in caught if "grid" in str(w.message).lower()]), 1
        )


class TestPhaseStepInsideTheBunch(BLonDTestCase):
    """
    A step of the RF reference between two occupied coarse cells warns.

    The whole forward span is demodulated with the RF phase at the bunch
    centroid, and the coarse recursion adds each cell's beam current as it
    is. When the phase-loop offset changes between two cells that both
    carry charge, the deposits of the cells on the far side of the step
    are in the wrong frame: they should be rotated by
    ``exp(-1j * (phi_loop[k] - phi_loop[readout]))``. An empty tail hides
    this, an occupied one does not, so the feedback says so once.
    """

    def _feedback(self, beam_current, forward_offsets, n_backfill_cells=3):
        """A tracked feedback with a hand-set forward span."""
        feedback, _, _ = _tracked()
        feedback.beam_current_forward_coarse_grid = np.asarray(
            beam_current, dtype=np.complex128
        )
        feedback._cell_phase_loop_offsets = np.concatenate(
            (np.full(n_backfill_cells, 0.3), forward_offsets)
        )
        feedback._warned_phase_step_crosses_charge = False
        return feedback

    def _warnings_of(self, feedback):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            feedback._warn_if_phase_step_crosses_charge()
        return [str(warning.message) for warning in caught]

    def test_a_step_between_two_occupied_cells_warns(self):
        feedback = self._feedback(
            beam_current=[0.0, 2.0 + 1.0j, 0.5, 0.0],
            forward_offsets=[0.0, 0.0, 0.01, 0.01],
        )
        with self.assertWarns(RuntimeWarning) as caught:
            feedback._warn_if_phase_step_crosses_charge()
        message = str(caught.warning)
        # The size of the step and how much charge sits beyond it.
        self.assertIn("0.01", message)
        self.assertIn("phase", message)

    def test_it_warns_once_per_feedback(self):
        feedback = self._feedback(
            beam_current=[0.0, 2.0, 0.5, 0.0],
            forward_offsets=[0.0, 0.0, 0.01, 0.01],
        )
        self.assertEqual(len(self._warnings_of(feedback)), 1)
        self.assertEqual(self._warnings_of(feedback), [])

    def test_a_step_beside_the_charge_is_silent(self):
        # The loop steps before the bunch and after it, not inside it.
        feedback = self._feedback(
            beam_current=[0.0, 2.0, 0.5, 0.0],
            forward_offsets=[0.0, 0.01, 0.01, 0.02],
        )
        self.assertEqual(self._warnings_of(feedback), [])

    def test_charge_in_one_cell_is_silent_whatever_the_steps(self):
        feedback = self._feedback(
            beam_current=[0.0, 2.0, 0.0, 0.0],
            forward_offsets=[0.0, 0.01, 0.02, 0.03],
        )
        self.assertEqual(self._warnings_of(feedback), [])

    def test_an_empty_cell_between_two_occupied_ones_still_counts(self):
        feedback = self._feedback(
            beam_current=[1.0, 0.0, 0.0, 1.0],
            forward_offsets=[0.0, 0.0, 0.02, 0.02],
        )
        self.assertEqual(len(self._warnings_of(feedback)), 1)

    def test_every_passage_is_checked(self):
        with patch.object(
            IQCavityFeedbackCoarseGrid,
            "_warn_if_phase_step_crosses_charge",
            autospec=True,
        ) as check:
            _tracked()
        # One passage per turn on this one-beam fixture.
        self.assertEqual(check.call_count, N_TURNS)


class TestNegativeStationVoltageIsRefused(BLonDTestCase):
    """
    A negative station voltage is refused at every passage.

    The station kicks with ``V sin(omega_rf t + phi_rf)``, so a negative
    ``V`` is the wave of ``|V|`` a phase of ``pi`` away. The feedback does
    not know that: the readout takes the sign out of the reconstructed
    kick, while the demodulation and the derived controller setpoint do
    not, so the beam loading comes out inverted (the bunch GAINS energy
    from its own wake) and a PI controller drives the cavity to the
    inverted wave. The station constructors already assert
    ``voltage >= 0``; this guard also catches a voltage set afterwards
    and a run under ``python -O``, which strips that assert. The
    supported way to write the wave is ``phi_rf_design + pi``.
    """

    def test_a_passage_at_a_negative_voltage_is_refused(self):
        feedback, rf_station, _ = _tracked()
        rf_station.voltage = -V_DESIGN
        with self.assertRaises(NotImplementedError) as refused:
            feedback._track(beam=Mock())
        self.assertIn("phi_rf_design", str(refused.exception))

    def test_it_is_refused_before_anything_is_tracked(self):
        feedback, rf_station, _ = _tracked()
        cells_tracked = feedback._cells_tracked
        rf_station.voltage = -V_DESIGN
        beam = Mock()
        with self.assertRaises(NotImplementedError):
            feedback._track(beam=beam)
        self.assertEqual(feedback._cells_tracked, cells_tracked)
        self.assertEqual(beam.mock_calls, [])

    def test_a_positive_or_zero_voltage_passes(self):
        feedback, rf_station, _ = _tracked()
        for voltage in (V_DESIGN, 0.0):
            with self.subTest(voltage=voltage):
                rf_station.voltage = voltage
                feedback._refuse_negative_station_voltage()


if __name__ == "__main__":
    unittest.main()


class TestReadoutPhaseReference(BLonDTestCase):
    """
    The readout phase is taken against ``angle(V_station)``, exactly.

    ``phase_correction`` is referenced to the phase of the parent station's
    voltage, a single number: ``0`` for a positive voltage, ``pi`` for a
    negative one. It must be that number, not an average over a grid of
    copies of it, which drifts from ``pi`` by the rounding of the sum.
    """

    def _phase_of_the_fine_grid(self, feedback):
        """
        Per-bin phase of the fine-grid envelope [rad].

        The beam loading of the bunch in the window makes it differ from
        bin to bin; a phase that is zero everywhere would hide a readout
        that never looks at the envelope.
        """
        phase = np.angle(copy_to_cpu(feedback.antenna_voltage_fine_grid))
        self.assertGreater(np.ptp(phase), 1e-3)
        return phase

    def test_a_negative_voltage_is_referenced_to_exactly_pi(self):
        feedback, _, _ = _tracked()
        feedback.get_voltage_from_parent_rf_station = lambda: -V_DESIGN
        fine_grid_phase = self._phase_of_the_fine_grid(feedback)

        # The reference must not depend on the coarse grid's length: an
        # average of n copies of pi is pi only for some n (it is not for
        # the ~1.5e5 cells of a 16-section RCS4 turn).
        for n_coarse_cells in (2590, 150_000):
            with self.subTest(n_coarse_cells=n_coarse_cells):
                feedback.antenna_voltage_coarse_grid = np.zeros(
                    n_coarse_cells, dtype=np.complex128
                )
                feedback._write_station_readout()

                np.testing.assert_array_equal(
                    copy_to_cpu(np.asarray(feedback.phase_correction)),
                    fine_grid_phase - np.pi,
                )

    def test_a_positive_voltage_is_referenced_to_zero(self):
        feedback, _, _ = _tracked()

        feedback._write_station_readout()

        np.testing.assert_array_equal(
            copy_to_cpu(np.asarray(feedback.phase_correction)),
            self._phase_of_the_fine_grid(feedback) - 0.0,
        )
