"""Cavity-feedback timing-class tests that belong to no split-out module.

The IQ-cavity-feedback timing-class grid tests and the RFCenterSegment
tests moved to test_rf_center_grid.py and test_rf_center_segment.py when
the grid builder and value class were split into their own modules. The
diagnostic-switch tests moved to tests/unittests/testing/
test_cavity_feedback.py with the switches, which now live on
``blond.testing.cavity_feedback.DiagnosticIQCavityFeedbackCoarseGrid``.
"""

import importlib
import inspect
import unittest
import warnings
from unittest.mock import Mock

import numpy as np

from blond import (
    Beam,
    ConstantMagneticCycle,
    DriftSimple,
    MultiHarmonicRFStation,
    Ring,
    Simulation,
    SingleHarmonicRFStation,
    StaticProfile,
    mu_plus,
)
from blond.core.backends.mpi_distributed.distributed_array import (
    DistributedArray,
)
from blond.generals.cupy_.no_cupy_import import copy_to_cpu
from blond.physics.feedbacks import cavity_feedback as cavity_feedback_module
from blond.physics.feedbacks.cavity_feedback import IQCavityFeedbackCoarseGrid
from blond.physics.feedbacks.generator_regulation import (
    GeneratorRegulationMixin,
)
from blond.physics.feedbacks.rf_center_grid import RFCenterGridMixin
from blond.testing.backend_testing import BLonDTestCase

HARMONIC = 5
CIRCUMFERENCE = 5
STATION_VOLTAGE = 5e6
INITIAL_ANTENNA_VOLTAGE = 30.0e6

# Design RF period [s] of harmonic HARMONIC at the tracked 63 GeV/c
# (beta ~ 1); the multi-harmonic tests below only place profile windows
# and particles with it, which tolerates the ~1e-6 beta error.
T_RF = CIRCUMFERENCE / 299792458.0 / HARMONIC


def _is_neutral_readout(feedback: IQCavityFeedbackCoarseGrid) -> bool:
    """
    Whether the feedback wrote the no-correction readout.

    Parameters
    ----------
    feedback
        Feedback whose station readout to inspect.

    Returns
    -------
    is_neutral
        True when the station is told unit gain and zero phase, i.e. it
        kicks exactly as if no feedback were attached.
    """
    return bool(
        np.all(feedback.relative_voltage_correction == 1.0)
        and np.all(feedback.phase_correction == 0.0)
    )


def _make_bare_feedback(**feedback_kwargs) -> IQCavityFeedbackCoarseGrid:
    """
    Build a feedback without a simulation, on a mocked profile.

    Parameters
    ----------
    **feedback_kwargs
        Overrides for the :class:`IQCavityFeedbackCoarseGrid`
        constructor defaults.

    Returns
    -------
    feedback
        A feedback instance not attached to any RF station.
    """
    params = {
        "profile": Mock(StaticProfile),
        "R_over_Q": 0.0,
        "Q_L": 100.0,
        "generator_current_bias": 0.0,
        "n_cavities": 1,
        "initial_voltage": INITIAL_ANTENNA_VOLTAGE,
        "n_rf_periods_per_coarse_grid": 1,
    }
    params.update(feedback_kwargs)
    return IQCavityFeedbackCoarseGrid(**params)


class _MultiHarmonicStationStub:
    """
    Parent-station stand-in that is not a SingleHarmonicRFStation.

    Carries per-harmonic arrays, the way a multi-harmonic station does,
    so the RF-parameter properties must index them by ``harmonic_index``.
    """

    def __init__(self):
        self.harmonic = np.array([3.0, 7.0])
        self.omega_rf = np.array([1.1e9, 2.2e9])
        self.delta_phi_rf = None


class TestConstructorHarmonicIndexValidation(BLonDTestCase):
    """
    ``harmonic_index`` handling at feedback construction.

    Mirrors the ``attach_cavity_feedback`` rules: plain ``int``,
    ``np.integer`` and integral ``float`` are accepted (silently), a
    fractional value is a hard error -- a harmonic index is a list
    slot, not a physical quantity to be rounded.
    """

    def test_fractional_harmonic_index_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "1.5"):
            _make_bare_feedback(harmonic_index=1.5)

    def test_integral_float_harmonic_index_is_accepted_silently(
        self,
    ) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            feedback = _make_bare_feedback(harmonic_index=1.0)
        self.assertEqual(feedback.harmonic_index, 1)
        self.assertIs(type(feedback.harmonic_index), int)

    def test_numpy_integer_harmonic_index_is_accepted(self) -> None:
        # np.int64 indexes per-harmonic arrays fine, but is not an
        # ``int``; the coercion must not reject it.
        feedback = _make_bare_feedback(harmonic_index=np.int64(1))
        self.assertEqual(feedback.harmonic_index, 1)

    def test_non_numeric_harmonic_index_raises(self) -> None:
        with self.assertRaises(TypeError):
            _make_bare_feedback(harmonic_index="1")


class TestMultiHarmonicParentResolution(BLonDTestCase):
    """RF-parameter accessors on a multi-harmonic parent station."""

    def _feedback_with_stub_parent(self) -> IQCavityFeedbackCoarseGrid:
        feedback = _make_bare_feedback()
        # Assigned directly: set_parent_rf_station() rejects anything but
        # the real station classes, and only the isinstance dispatch of
        # _resolve_main_harmonic is under test here.
        feedback._parent_rf_station = _MultiHarmonicStationStub()
        feedback.harmonic_index = 1
        return feedback

    def test_harmonic_indexes_the_per_harmonic_array(self) -> None:
        feedback = self._feedback_with_stub_parent()

        self.assertEqual(feedback.harmonic, 7.0)

    def test_resolve_main_harmonic_indexes_the_value(self) -> None:
        # omega_rf goes through _resolve_main_harmonic, which must pick
        # the tracked harmonic out of the per-harmonic array.
        feedback = self._feedback_with_stub_parent()

        self.assertEqual(feedback.omega_rf, 2.2e9)


def _make_two_harmonic_station(
    second_harmonic_voltage: float = 0.5 * STATION_VOLTAGE,
) -> MultiHarmonicRFStation:
    """
    Build the two-harmonic RF station the multi-harmonic tests share.

    Parameters
    ----------
    second_harmonic_voltage
        Voltage [V] of the second harmonic; ``0`` makes the station
        physically degenerate with the single-harmonic one.

    Returns
    -------
    rf_station
        A two-harmonic station at harmonics ``[HARMONIC, 2 * HARMONIC]``
        with no feedback attached yet.
    """
    return MultiHarmonicRFStation(
        n_harmonics=2,
        main_harmonic_idx=0,
        voltage=np.array([STATION_VOLTAGE, second_harmonic_voltage]),
        phi_rf=np.array([0.0, 0.0]),
        harmonic=np.array([HARMONIC, 2 * HARMONIC], dtype=float),
    )


def _run_simulation_turns(rf_station, n_turns: int) -> Beam:
    """
    Track ``n_turns`` of a one-station ring around ``rf_station``.

    Same ring and magnetic cycle as ``_run_one_turn``, but the station
    (and its already-attached feedbacks) is the caller's, and the beam
    carries real intensity with its particles spread INSIDE the profile
    window, so the RF kick, the beam loading and the resulting
    corrections are all non-trivial.

    Parameters
    ----------
    rf_station
        RF station (with feedbacks already attached) to track.
    n_turns
        Number of turns to track.

    Returns
    -------
    beam
        The tracked beam, after ``n_turns``.
    """
    ring = Ring(circumference=CIRCUMFERENCE, check_section_indices=False)
    ring.add_elements(
        [
            rf_station,
            DriftSimple(CIRCUMFERENCE, momentum_compaction_factor=0),
        ]
    )

    beam = Beam(
        intensity=1e12, particle_type=mu_plus, is_counter_rotating=False
    )
    # One RF period into the window (which starts at 0.75 T_RF), well
    # inside the coarse grid and clear of both its ends.
    beam.setup_beam(
        dt=np.linspace(1.1, 1.9, 5) * T_RF,
        dE=np.zeros(5),
    )

    simulation = Simulation(
        ring,
        ConstantMagneticCycle(
            reference_particle=mu_plus, value=63.0e9, in_unit="momentum"
        ),
    )
    simulation.run_simulation(beam, n_turns=n_turns)
    return beam


def _make_full_run_feedback(
    profile: StaticProfile, **feedback_kwargs
) -> IQCavityFeedbackCoarseGrid:
    """
    Build a feedback for the full-simulation multi-harmonic tests.

    Parameters
    ----------
    profile
        Profile the feedback acts on.
    **feedback_kwargs
        Overrides for the constructor defaults.

    Returns
    -------
    feedback
        A feedback instance not attached to any RF station.
    """
    params = {
        "profile": profile,
        "R_over_Q": 518.0,
        "Q_L": 100.0,
        "generator_current_bias": 0.0,
        "n_cavities": 1,
        "initial_voltage": INITIAL_ANTENNA_VOLTAGE,
        "n_rf_periods_per_coarse_grid": 1,
    }
    params.update(feedback_kwargs)
    return IQCavityFeedbackCoarseGrid(**params)


class TestDegenerateMultiHarmonicMatchesSingleHarmonic(BLonDTestCase):
    """
    The physics anchor of the multi-harmonic-station support.

    A two-harmonic station whose second harmonic has zero voltage is
    physically a single-harmonic station, so a feedback regulating slot 0
    must reproduce the equivalent ``SingleHarmonicRFStation`` run to near
    machine precision: same antenna voltage, same corrections, same
    applied kick.
    """

    N_TURNS = 3

    @classmethod
    def _run(cls, multi_harmonic: bool):
        profile = StaticProfile.from_rad(np.pi * 1.5, np.pi * 4.5, 64, T_RF)
        feedback = _make_full_run_feedback(profile)
        if multi_harmonic:
            rf_station = _make_two_harmonic_station(
                second_harmonic_voltage=0.0
            )
            rf_station.attach_cavity_feedback(feedback, harmonic_index=0)
        else:
            rf_station = SingleHarmonicRFStation(
                phi_rf=0.0,
                harmonic=HARMONIC,
                voltage=STATION_VOLTAGE,
                cavity_feedback=feedback,
            )
        beam = _run_simulation_turns(rf_station, n_turns=cls.N_TURNS)
        return feedback, beam

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.shc_feedback, cls.shc_beam = cls._run(multi_harmonic=False)
        cls.mhc_feedback, cls.mhc_beam = cls._run(multi_harmonic=True)

    def test_antenna_voltage_matches(self) -> None:
        np.testing.assert_allclose(
            self.mhc_feedback.antenna_voltage_coarse_grid,
            self.shc_feedback.antenna_voltage_coarse_grid,
            rtol=1e-12,
            atol=0.0,
        )

    def test_corrections_match(self) -> None:
        np.testing.assert_allclose(
            self.mhc_feedback.relative_voltage_correction,
            self.shc_feedback.relative_voltage_correction,
            rtol=1e-12,
            atol=0.0,
        )
        np.testing.assert_allclose(
            self.mhc_feedback.phase_correction,
            self.shc_feedback.phase_correction,
            rtol=1e-12,
            atol=1e-15,
        )

    def test_applied_kick_matches(self) -> None:
        # The kick the beam actually received over the tracked turns.
        np.testing.assert_allclose(
            np.asarray(copy_to_cpu(self.mhc_beam._dE.array_local)),
            np.asarray(copy_to_cpu(self.shc_beam._dE.array_local)),
            rtol=1e-12,
            atol=0.0,
        )
        np.testing.assert_allclose(
            np.asarray(copy_to_cpu(self.mhc_beam._dt.array_local)),
            np.asarray(copy_to_cpu(self.shc_beam._dt.array_local)),
            rtol=1e-12,
            atol=0.0,
        )

    def test_correction_is_real_not_neutral(self) -> None:
        # Guards the anchor against passing vacuously with a switched-off
        # feedback.
        self.assertFalse(_is_neutral_readout(self.mhc_feedback))


class TestNonMainHarmonicAttachment(BLonDTestCase):
    """
    A feedback attached only at a non-zero slot runs end to end.

    Slot 0 stays empty, so every former ``cavity_feedback_list[0]``
    hardcode in ``MultiHarmonicRFStation`` would crash with
    ``'NoneType' object has no attribute 'profile'``; and the coarse grid
    must be built from harmonic 1's design frequency, not harmonic 0's.
    """

    N_TURNS = 2

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        profile = StaticProfile.from_rad(np.pi * 1.5, np.pi * 4.5, 64, T_RF)
        cls.feedback = _make_full_run_feedback(profile, harmonic_index=1)
        cls.rf_station = _make_two_harmonic_station()
        cls.rf_station.attach_cavity_feedback(cls.feedback, harmonic_index=1)
        cls.beam = _run_simulation_turns(cls.rf_station, n_turns=cls.N_TURNS)

    def test_runs_and_applies_a_real_correction(self) -> None:
        self.assertFalse(_is_neutral_readout(self.feedback))

    def test_grid_frequency_is_harmonic_1_design_frequency(self) -> None:
        # The grid must run on THIS feedback's harmonic -- a scalar, not
        # the station's per-harmonic array (whose slot 0 is the main
        # harmonic).
        omega_design = self.rf_station.calc_omega_rf_design(
            self.beam.reference.beta, CIRCUMFERENCE
        )
        self.assertEqual(
            np.ndim(self.feedback._forward_segment_omega_design), 0
        )
        np.testing.assert_allclose(
            self.feedback._forward_segment_omega_design,
            omega_design[1],
            rtol=1e-15,
        )


class TestAttachSetsHarmonicIndexFromSlot(BLonDTestCase):
    """
    The blessed convenience case of slot-authoritative attachment.

    A feedback constructed with the DEFAULT ``harmonic_index`` (0) and
    attached at slot 1 must have its index overwritten from the slot,
    run end to end, and read harmonic 1's RF parameters -- no
    construct-time index bookkeeping required of the user.
    """

    N_TURNS = 2

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        profile = StaticProfile.from_rad(np.pi * 1.5, np.pi * 4.5, 64, T_RF)
        # Deliberately NOT constructed with harmonic_index=1.
        cls.feedback = _make_full_run_feedback(profile)
        cls.rf_station = _make_two_harmonic_station()
        cls.rf_station.attach_cavity_feedback(cls.feedback, harmonic_index=1)
        cls.beam = _run_simulation_turns(cls.rf_station, n_turns=cls.N_TURNS)

    def test_attach_overwrites_the_constructor_index(self) -> None:
        self.assertEqual(self.feedback.harmonic_index, 1)

    def test_runs_and_applies_a_real_correction(self) -> None:
        self.assertFalse(_is_neutral_readout(self.feedback))

    def test_reads_harmonic_1_rf_parameters(self) -> None:
        # The coarse grid must run on the attached slot's harmonic, not
        # on the constructor default's (the main harmonic at slot 0).
        omega_design = self.rf_station.calc_omega_rf_design(
            self.beam.reference.beta, CIRCUMFERENCE
        )
        np.testing.assert_allclose(
            self.feedback._forward_segment_omega_design,
            omega_design[1],
            rtol=1e-15,
        )


class TestHarmonicSlotAgreementIsEnforcedAtRunStart(BLonDTestCase):
    """
    The feedback's ``harmonic_index`` must equal its list slot.

    ``calc_gap_voltage_with_feedbacks`` applies each feedback's
    corrections at its LIST index, while the feedback computes them from
    the RF parameters at its OWN ``harmonic_index``. A disagreement would
    silently apply corrections computed from harmonic A to harmonic B, so
    it is rejected at run start.

    ``attach_cavity_feedback`` now SETS the feedback's index from the
    slot, so a mismatch cannot arise through the attach; the run-start
    guard is reached only by tampering with ``cavity_feedback_list``
    after the attach -- which is what these tests set up, and what the
    attach path cannot see.
    """

    def test_feedback_harmonic_1_in_slot_0_raises(self) -> None:
        feedback = _make_bare_feedback(harmonic_index=1)
        station = _make_two_harmonic_station()
        station.attach_cavity_feedback(feedback, harmonic_index=1)
        station.cavity_feedback_list = [feedback, None]

        with self.assertRaises(ValueError) as raised:
            feedback.on_run_simulation(
                simulation=Mock(), beam=Mock(), n_turns=1
            )

        message = str(raised.exception)
        self.assertIn("harmonic_index=1", message)
        self.assertIn("slot 0", message)
        # The remedy must be followable: re-attaching an already-owned
        # feedback trips the ownership assert, so the message must point
        # at construction-time fixes instead.
        self.assertIn("Construct the feedback with harmonic_index=0", message)
        self.assertNotIn("attach_cavity_feedback", message)

    def test_feedback_harmonic_0_in_slot_1_raises(self) -> None:
        feedback = _make_bare_feedback()
        station = _make_two_harmonic_station()
        station.attach_cavity_feedback(feedback, harmonic_index=0)
        station.cavity_feedback_list = [None, feedback]

        with self.assertRaises(ValueError) as raised:
            feedback.on_run_simulation(
                simulation=Mock(), beam=Mock(), n_turns=1
            )

        message = str(raised.exception)
        self.assertIn("harmonic_index=0", message)
        self.assertIn("slot 1", message)

    def test_matching_slot_passes_the_guard(self) -> None:
        feedback = _make_bare_feedback(harmonic_index=1)
        _make_two_harmonic_station().attach_cavity_feedback(
            feedback, harmonic_index=1
        )

        # Guard only: on_run_simulation would go on to need a real
        # simulation, which the full-tracking tests above provide.
        feedback._validate_multi_harmonic_slot()

    def test_feedback_missing_from_parent_list_raises(self) -> None:
        # A parent whose cavity_feedback_list does not contain this
        # feedback at all (identity check).
        feedback = _make_bare_feedback()
        feedback.set_parent_rf_station(rf_station=_make_two_harmonic_station())

        with self.assertRaises(ValueError) as raised:
            feedback.on_run_simulation(
                simulation=Mock(), beam=Mock(), n_turns=1
            )

        self.assertIn("cavity_feedback_list", str(raised.exception))


def _prepare_hand_built_grid(
    feedback: IQCavityFeedbackCoarseGrid, rf_centers
) -> None:
    """
    Install a hand-built coarse grid and size the IQ arrays for it.

    Parameters
    ----------
    feedback
        Feedback to prepare.
    rf_centers
        Coarse-grid centre times [s] to install.
    """
    feedback._rf_centers = np.asarray(rf_centers, dtype=float)
    feedback._rf_centers_lengths = np.array([len(feedback._rf_centers)])
    feedback.reset_arrays()


class TestRfFrequencyOffsetRefusalIsPerHarmonic(BLonDTestCase):
    """
    Only an offset at the feedback's own harmonic is refused.

    The feedback models the RF at its ``harmonic_index``; an offset on
    another harmonic of a multi-harmonic station does not reach it.
    """

    def _attached_feedback(
        self, delta_omega_rf: list[float]
    ) -> IQCavityFeedbackCoarseGrid:
        """
        Attach a feedback to harmonic 1 of a station with an offset.

        Parameters
        ----------
        delta_omega_rf
            RF-frequency offset per harmonic [rad/s].

        Returns
        -------
        feedback
            The feedback attached at harmonic 1.
        """
        feedback = _make_bare_feedback()
        station = _make_two_harmonic_station()
        station.attach_cavity_feedback(feedback, harmonic_index=1)
        station.delta_omega_rf = np.array(delta_omega_rf)
        return feedback

    def test_offset_on_another_harmonic_is_not_refused(self) -> None:
        feedback = self._attached_feedback(delta_omega_rf=[50.0, 0.0])

        feedback._refuse_rf_frequency_offset()

    def test_offset_on_the_own_harmonic_is_refused(self) -> None:
        feedback = self._attached_feedback(delta_omega_rf=[0.0, 50.0])

        with self.assertRaisesRegex(NotImplementedError, "delta_omega_rf"):
            feedback._refuse_rf_frequency_offset()


class TestCoarseCellStepSizing(BLonDTestCase):
    """Per-cell step sizing of the coarse-grid recursion."""

    # Arbitrary segment frequency; rf_period = 2 pi / omega = 1 s makes
    # the centre times below easy to read.
    omega_input = 2 * np.pi

    def test_single_cell_first_turn_uses_own_coarse_step(self) -> None:
        # First centre ever tracked AND the only centre of the segment:
        # there is no next centre to diff against, so the step proxy must
        # fall back to this segment's own coarse step (n * t_rf).
        single = _make_bare_feedback()
        _prepare_hand_built_grid(single, [0.5])
        single._circuit_track_cells_python(
            self.omega_input, no_beam=True, start_index=0, end_index=1
        )

        # Reference: a two-centre grid whose spacing IS one coarse step;
        # its first cell diffs the two centres and must give the same
        # step, hence the same first-cell voltage.
        step = 2 * np.pi / self.omega_input
        reference = _make_bare_feedback()
        _prepare_hand_built_grid(reference, [0.5, 0.5 + step])
        reference._circuit_track_cells_python(
            self.omega_input, no_beam=True, start_index=0, end_index=2
        )

        self.assertEqual(
            single.antenna_voltage_coarse_grid[0],
            reference.antenna_voltage_coarse_grid[0],
        )
        # Non-vacuous: the cell decayed away from the initial voltage.
        self.assertNotEqual(single.antenna_voltage_coarse_grid[0], 0)
        self.assertNotEqual(
            single.antenna_voltage_coarse_grid[0], INITIAL_ANTENNA_VOLTAGE
        )

    def test_ulp_negative_first_step_is_clamped_and_duplicated(self) -> None:
        # A first-cell step a few ULPs below zero (a centre landing almost
        # exactly on the segment boundary) is floating-point noise, not an
        # ordering violation: it must be clamped to zero and handled as a
        # coincident point, not trip the hard assertion. A coincident FIRST
        # cell has no predecessor in the grid, so the state it duplicates
        # is the value carried over the turn boundary.
        feedback = _make_bare_feedback(
            R_over_Q=518.0, generator_current_bias=0.01
        )
        _prepare_hand_built_grid(feedback, [-1e-12, 1.0])
        feedback._last_rf_centers_entry = 123.0  # not the first turn
        carried_voltage = feedback._last_val_ant_voltage
        carried_current = feedback._last_val_generator_current

        with self.assertWarnsRegex(
            UserWarning, "double taking of rf_centers value"
        ):
            feedback._circuit_track_cells_python(
                self.omega_input, no_beam=True, start_index=0, end_index=2
            )

        # The clamped cell carries the turn-boundary state unchanged...
        self.assertEqual(
            feedback.antenna_voltage_coarse_grid[0], carried_voltage
        )
        self.assertEqual(
            feedback.generator_current_coarse_grid[0], carried_current
        )
        # ...and tracking completed: the next cell was still advanced.
        self.assertNotEqual(feedback.antenna_voltage_coarse_grid[1], 0)

    def test_coincident_centers_warn_and_duplicate_previous(self) -> None:
        # A centre coinciding with the previous one carries zero elapsed
        # time, so the correct antenna voltage there is exactly the
        # previous state: V(t + 0) = V(t). It can only occur at a segment
        # boundary (a segment's own centres are equally spaced), i.e. on the
        # first cell, whose predecessor is the state carried over the turn
        # boundary. The cell must duplicate it, not restart the envelope
        # from V = 0 and destroy the coherent cavity voltage.
        r_over_q = 518.0
        bias = 0.01
        feedback = _make_bare_feedback(
            R_over_Q=r_over_q, generator_current_bias=bias
        )
        _prepare_hand_built_grid(feedback, [0.0, 0.25, 0.5])
        feedback._last_rf_centers_entry = 123.0  # not the first turn
        feedback._residual_time_last_rf_centers_calculation = 0.0
        carried_voltage = feedback._last_val_ant_voltage
        carried_current = feedback._last_val_generator_current

        with self.assertWarnsRegex(
            UserWarning, "double taking of rf_centers value"
        ):
            feedback._circuit_track_cells_python(
                self.omega_input, no_beam=True, start_index=0, end_index=3
            )

        # The coincident cell holds the carried state...
        self.assertEqual(
            feedback.antenna_voltage_coarse_grid[0], carried_voltage
        )
        self.assertNotEqual(feedback.antenna_voltage_coarse_grid[0], 0)
        self.assertEqual(
            feedback.generator_current_coarse_grid[0], carried_current
        )
        # ...so the following cell advances from the CARRIED voltage.
        omega_times_dt = self.omega_input * 0.25
        expected = feedback._advance_coarse_voltage(
            v_prev=feedback.antenna_voltage_coarse_grid[0],
            generator_current=feedback.generator_current_coarse_grid[0],
            beam_current=0,
            omega_times_dt=omega_times_dt,
            relative_detuning=0.0,
        )
        self.assertEqual(feedback.antenna_voltage_coarse_grid[1], expected)
        # Non-vacuous: this is NOT the pure drive term the old
        # propagate-from-zero behaviour produced.
        self.assertNotEqual(
            feedback.antenna_voltage_coarse_grid[1],
            r_over_q * omega_times_dt * bias,
        )

    def test_coincident_last_cell_does_not_poison_the_next_turn(self) -> None:
        # reset_arrays carries antenna_voltage_coarse_grid[-1] into the
        # next turn. A coincident LAST cell must therefore hold the real
        # voltage, not whatever the freshly sized grid held, or the whole
        # next turn starts from a dead cavity. A coincidence is a boundary
        # step, so the last cell is coincident in a one-cell segment.
        feedback = _make_bare_feedback(
            R_over_Q=518.0, generator_current_bias=0.01
        )
        _prepare_hand_built_grid(feedback, [0.0])
        feedback._last_rf_centers_entry = 123.0  # not the first turn
        feedback._residual_time_last_rf_centers_calculation = 0.0

        with self.assertWarnsRegex(
            UserWarning, "double taking of rf_centers value"
        ):
            feedback._circuit_track_cells_python(
                self.omega_input, no_beam=True, start_index=0, end_index=1
            )
        last_voltage = feedback.antenna_voltage_coarse_grid[0]
        last_current = feedback.generator_current_coarse_grid[0]
        feedback.reset_arrays()

        self.assertEqual(feedback._last_val_ant_voltage, last_voltage)
        self.assertEqual(feedback._last_val_generator_current, last_current)
        self.assertNotEqual(feedback._last_val_ant_voltage, 0)

    def test_backfill_cells_hold_the_last_commanded_current(self) -> None:
        # The backfill cells replay an interval that has ALREADY elapsed,
        # during which the klystron kept running at whatever command the
        # controller last issued -- it did not snap back to the feedforward
        # bias. Seeding them with the bias instead discards any standing
        # compensation current the loop holds.
        #
        # Why no existing test caught this: every tracked configuration runs
        # a matched bias at delta_omega_cavity_resonance = 0, where the compensation current
        # the PI settles on IS the bias, so held and bias coincide. They
        # part company exactly when the cavity is detuned, which is the
        # combination the suite never exercised -- so the fixture below
        # deliberately makes held != bias.
        bias = 0.01
        held = 0.037 + 0.011j
        feedback = _make_bare_feedback(generator_current_bias=bias)
        _prepare_hand_built_grid(feedback, [0.25, 0.5, 0.75, 1.0])
        # A previous turn exists, ending on the held command.
        feedback.generator_current_coarse_grid[-1] = held

        feedback.reset_arrays(n_backfill_cells=2)

        np.testing.assert_array_equal(
            feedback.generator_current_coarse_grid[:2], [held, held]
        )
        np.testing.assert_array_equal(
            feedback.generator_current_coarse_grid[2:], [bias, bias]
        )
        # Non-vacuous: filling the whole grid with the bias -- the
        # behaviour before the hold was introduced -- would fail above.
        self.assertNotEqual(held, bias)

    def test_without_backfill_cells_the_grid_is_all_bias(self) -> None:
        # The default (no backfill segments this turn) must leave the whole
        # grid on the feedforward bias, so a constant-current run without a
        # controller stays bit-identical to the pre-hold behaviour.
        bias = 0.01
        feedback = _make_bare_feedback(generator_current_bias=bias)
        _prepare_hand_built_grid(feedback, [0.25, 0.5, 0.75])
        feedback.generator_current_coarse_grid[-1] = 0.5 + 0.25j

        feedback.reset_arrays()

        np.testing.assert_array_equal(
            feedback.generator_current_coarse_grid, [bias, bias, bias]
        )

    def test_vectorised_first_turn_step_matches_reference_path(self) -> None:
        # _coarse_step_sizes is the vectorised twin of the reference loop
        # and must reproduce the first-turn single-cell fallback step.
        feedback = _make_bare_feedback()
        _prepare_hand_built_grid(feedback, [0.5])

        delta_t = feedback._coarse_step_sizes(self.omega_input, 0, 1)

        np.testing.assert_array_equal(delta_t, [2 * np.pi / self.omega_input])

    def test_degenerate_segment_defers_to_the_reference_path(self) -> None:
        # A coincident (zero) step makes the vectorised sizing return
        # None, and the kernel path must then fall back to the reference
        # loop -- reproducing its warning and its result exactly.
        def _degenerate_feedback() -> IQCavityFeedbackCoarseGrid:
            feedback = _make_bare_feedback(
                R_over_Q=518.0, generator_current_bias=0.01
            )
            _prepare_hand_built_grid(feedback, [0.0, 0.25, 0.5])
            feedback._last_rf_centers_entry = 123.0
            feedback._residual_time_last_rf_centers_calculation = 0.0
            return feedback

        kernel = _degenerate_feedback()
        self.assertIsNone(kernel._coarse_step_sizes(self.omega_input, 0, 3))

        with self.assertWarnsRegex(
            UserWarning, "double taking of rf_centers value"
        ):
            kernel._circuit_track_cells_kernel(
                self.omega_input, no_beam=True, start_index=0, end_index=3
            )

        reference = _degenerate_feedback()
        with self.assertWarnsRegex(
            UserWarning, "double taking of rf_centers value"
        ):
            reference._circuit_track_cells_python(
                self.omega_input, no_beam=True, start_index=0, end_index=3
            )

        np.testing.assert_array_equal(
            kernel.antenna_voltage_coarse_grid,
            reference.antenna_voltage_coarse_grid,
        )
        # Non-vacuous: something was tracked.
        self.assertTrue(np.any(kernel.antenna_voltage_coarse_grid != 0))

    def test_kernel_empty_span_is_a_no_op(self) -> None:
        # start_index == end_index: nothing to track. The kernel must
        # return before sizing the (empty) span -- proceeding would index
        # into a zero-length step array -- and leave the grids untouched.
        feedback = _make_bare_feedback()
        _prepare_hand_built_grid(feedback, [0.5, 1.5, 2.5])
        # reset_arrays sizes the grid without initialising it, so compare
        # against what it held before rather than against zeros.
        voltage_before = feedback.antenna_voltage_coarse_grid.copy()

        feedback._circuit_track_cells_kernel(
            self.omega_input, no_beam=True, start_index=2, end_index=2
        )

        np.testing.assert_array_equal(
            feedback.antenna_voltage_coarse_grid, voltage_before
        )


class TestMixinsDeclareTheirHost(BLonDTestCase):
    """
    Both feedback mixins declare the host class they need, machine-checkably.

    ``RFCenterGridMixin`` and ``GeneratorRegulationMixin`` are pure moves out
    of ``IQCavityFeedbackCoarseGrid``: their methods run on a host instance
    and read host state they do not define. That dependency is real either
    way -- the question is only whether it is *stated*. Annotating ``self``
    as the host type states it in the one place a reader and a type checker
    both look, without inventing a protocol, duplicating host attributes on
    the mixin, or turning the mixin into a collaborator that would need the
    same state passed to it explicitly.

    The annotation is postponed (``from __future__ import annotations``) and
    the host is imported only under ``TYPE_CHECKING``, so this costs no
    runtime import and cannot create a cycle -- which the import check below
    pins.
    """

    #: The mixins under contract, and the host they run on.
    HOST = "IQCavityFeedbackCoarseGrid"

    @staticmethod
    def _mixin_functions(mixin) -> dict:
        """
        Every function a mixin defines, properties unwrapped.

        Parameters
        ----------
        mixin
            The mixin class to inspect.

        Returns
        -------
        dict
            Name to underlying function, for the members the mixin itself
            defines (inherited ``object`` members excluded).
        """
        functions = {}
        for name, member in vars(mixin).items():
            if isinstance(member, property):
                member = member.fget
            if callable(member) and not isinstance(member, staticmethod):
                functions[name] = member
        return functions

    def test_every_method_annotates_self_as_the_host(self) -> None:
        # A mixin method whose ``self`` is unannotated silently claims to
        # work on anything, while it in fact reads host state; the reader
        # has to reconstruct the requirement from the attribute accesses.
        for mixin in (RFCenterGridMixin, GeneratorRegulationMixin):
            with self.subTest(mixin=mixin.__name__):
                functions = self._mixin_functions(mixin)
                self.assertTrue(
                    functions, f"no methods found on {mixin.__name__}"
                )

                unannotated = [
                    name
                    for name, function in functions.items()
                    if function.__annotations__.get("self") != self.HOST
                ]
                self.assertEqual(
                    unannotated,
                    [],
                    f"{mixin.__name__} methods do not declare their host: "
                    f"{sorted(unannotated)}",
                )

    def test_host_is_not_imported_at_runtime(self) -> None:
        # The annotation must stay type-checking-only: importing the host
        # at runtime would be a cycle (the host imports the mixins to
        # inherit from them).
        for module in (
            "blond.physics.feedbacks.rf_center_grid",
            "blond.physics.feedbacks.generator_regulation",
        ):
            with self.subTest(module=module):
                source = importlib.import_module(module)
                self.assertFalse(
                    hasattr(source, self.HOST),
                    f"{module} imports {self.HOST} at runtime; keep it "
                    "inside the TYPE_CHECKING block so the annotation "
                    "stays free",
                )


class TestCoarseGridAccessorsAreStatedPublic(BLonDTestCase):
    """The coarse grid has a public read surface, and only a read one.

    ``IQCavityFeedbackObservation`` -- a different class family -- has to
    translate the forward-segment-local beam-current columns into
    whole-turn columns, so it needs the flat grid and the offset between
    the two index origins. It used to reach into ``_rf_centers`` /
    ``_rf_centers_lengths``, i.e. the read was public in everything but
    name. The properties state it.

    They stay read-only: ``_segments`` is the recorded source of truth of
    the grid and ``_rebuild_grid_arrays`` derives the flat arrays from
    it, so a write here would desync the arrays the tracking loop indexes
    from the segment list.
    """

    @staticmethod
    def _feedback_with_backfill() -> IQCavityFeedbackCoarseGrid:
        """
        A feedback holding a 12-cell grid split 8 backfill + 4 forward.

        Returns
        -------
        feedback
            Feedback whose forward offset is a non-trivial 8.
        """
        feedback = _make_bare_feedback()
        _prepare_hand_built_grid(feedback, np.arange(12) * 0.1)
        feedback._rf_centers_lengths = np.array([8, 4])
        return feedback

    def test_rf_centers_returns_the_stored_array(self) -> None:
        feedback = self._feedback_with_backfill()

        self.assertIs(feedback.rf_centers, feedback._rf_centers)

    def test_rf_centers_lengths_returns_the_stored_array(self) -> None:
        feedback = self._feedback_with_backfill()

        self.assertIs(
            feedback.rf_centers_lengths, feedback._rf_centers_lengths
        )

    def test_forward_offset_equals_the_open_coded_expression(self) -> None:
        # The offset every physics consumer open-coded before: whole-turn
        # coarse index minus it is the forward-segment-local index.
        feedback = self._feedback_with_backfill()

        lengths = feedback._rf_centers_lengths
        expected = len(feedback._rf_centers) - lengths[-1]
        self.assertEqual(feedback.forward_offset, expected)
        # Non-vacuous: the grid really does carry a backfill span.
        self.assertEqual(feedback.forward_offset, 8)

    def test_forward_offset_is_a_numpy_integer(self) -> None:
        # The documented return type: subtracting an entry of the
        # integer rf_centers_lengths array yields a NumPy scalar, not a
        # Python int. Callers wanting an int cast it themselves.
        feedback = self._feedback_with_backfill()

        self.assertIsInstance(feedback.forward_offset, np.integer)

    def test_forward_offset_raises_before_the_grid_is_built(self) -> None:
        # The documented Raises: rf_centers_lengths is empty until the
        # first passage fills it, so there is no last segment yet.
        feedback = _make_bare_feedback()

        self.assertEqual(len(feedback.rf_centers_lengths), 0)
        with self.assertRaises(IndexError):
            _ = feedback.forward_offset

    def test_accessor_rejects_assignment(self) -> None:
        # Writing the flat arrays would desync them from _segments;
        # forward_offset is derived from both of them.
        feedback = self._feedback_with_backfill()

        for name in ("rf_centers", "rf_centers_lengths", "forward_offset"):
            with self.subTest(accessor=name):
                with self.assertRaises(AttributeError):
                    setattr(feedback, name, np.zeros(3))


class TestVestigialPhaseOffsetsStayDeleted(BLonDTestCase):
    """``_phase_offset_frwrd``/``_phase_offset_frwrd_next`` are gone.

    Both were pure vestige: the only statements that ever mentioned them
    were writes, in the constructor and again in ``on_run_simulation``,
    and every one of those writes stored exactly ``0``. Nothing in
    ``blond``, the test suite or the downstream muon-collider packages
    ever read either name back, so the pair carried no state and
    influenced no result -- the last live read, a ``np.sin`` argument
    they contributed a constant zero to, had already been removed.

    Absence is pinned rather than merely achieved because the pair was
    deleted once before, on 2026-08-13, and a later branch merge
    resurrected both writes without any test noticing. A silently
    restored write-only attribute is exactly the kind of change that
    re-teaches readers that a phase offset is being tracked here when it
    is not, so the second deletion gets a guard: if the names come back,
    this fails loudly instead of returning green.

    The instance checks catch a resurrected constructor declaration; the
    module-source check additionally catches a write reintroduced
    anywhere else in the module (``on_run_simulation`` being where the
    merge put the second one), which no bare instance would execute.
    """

    def test_phase_offset_frwrd_is_not_an_instance_attribute(self) -> None:
        feedback = _make_bare_feedback()

        self.assertFalse(hasattr(feedback, "_phase_offset_frwrd"))

    def test_phase_offset_frwrd_next_is_not_an_instance_attribute(
        self,
    ) -> None:
        feedback = _make_bare_feedback()

        self.assertFalse(hasattr(feedback, "_phase_offset_frwrd_next"))

    def test_module_source_never_mentions_the_names(self) -> None:
        # Catches a write restored outside __init__ -- on_run_simulation
        # needs a full simulation to run, so no hasattr check would see
        # it. Matching the shorter name covers the _next one too.
        source = inspect.getsource(cavity_feedback_module)

        self.assertNotIn("_phase_offset_frwrd", source)


class TestNoPhaseBetweenBeamAndGeneratorHistories(BLonDTestCase):
    """
    The feedback keeps no phase between two resonance histories.

    A cavity has one resonance, so the beam- and the generator-driven
    component of its voltage ring at the same frequency: the design RF of
    each ring segment plus ``delta_omega_cavity_resonance``. No phase
    between the coarse grid and a carrier of the previous passage exists,
    neither on the feedback nor on its grid segments, and the coarse
    antenna voltage is the envelope of the kick without a further rotation.
    """

    REMOVED_NAMES = (
        "_grid_carrier_phase",
        "_previous_forward_segment_omega_design",
        "_accumulate_registration_phase",
        "_forward_accumulated_phase",
        "_forward_segment_carried_into_turn",
        "_kick_frame_rotation",
        "_cell_kick_frame_rotations",
    )

    def test_feedback_has_none_of_the_removed_names(self) -> None:
        feedback = _make_bare_feedback()

        for name in self.REMOVED_NAMES:
            with self.subTest(name=name):
                self.assertFalse(hasattr(feedback, name))

    def test_module_source_never_mentions_the_removed_names(self) -> None:
        source = inspect.getsource(cavity_feedback_module)

        for name in self.REMOVED_NAMES:
            with self.subTest(name=name):
                self.assertNotIn(name, source)


class TestFeedbackHistogramsItsOwnProfile(BLonDTestCase):
    """
    The coarse-grid feedback histograms its own profile before reading it.

    That is what lets the two-beam placement check exempt its profile
    (``histograms_own_profile``): the declaration must stay true of the
    code, so both are pinned here.
    """

    class _StopAfterHistogram(Exception):
        """Raised in place of the frame check, right after the histogram."""

    def test_the_feedback_declares_it(self) -> None:
        self.assertTrue(_make_bare_feedback().histograms_own_profile)

    def test_the_demodulation_histograms_the_passing_beam_first(self) -> None:
        feedback = _make_bare_feedback()
        feedback.profile.active = True
        feedback._forward_segment_omega_design = 2.0 * np.pi
        beam = Mock()
        calls = []
        feedback.profile.track.side_effect = lambda beam: calls.append(beam)

        def stop(delta_t):
            raise self._StopAfterHistogram

        # The frame check is the first thing after the histogram; stopping
        # there needs no parent station for the demodulation phase.
        feedback._assert_demodulation_frame_aligned = stop
        with self.assertRaises(self._StopAfterHistogram):
            feedback.calculate_rf_beam_current_partial(
                beam=beam,
                n_points=1,
                remaining_delta_t_from_backfill=0.5,
            )

        self.assertEqual(calls, [beam])
