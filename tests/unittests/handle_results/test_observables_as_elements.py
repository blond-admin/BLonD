import os
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from blond import (
    Resonators,
    Ring,
    Simulation,
    StaticProfile,
    WakeField,
    backend,
)
from blond.core.backends.mpi_distributed.distributed_array import (
    DistributedArray,
)
from blond.core.base import DynamicParameter
from blond.core.beam.base import BeamBaseClass
from blond.core.beam.beams import ProbeBeam
from blond.core.reference_clock.reference_clock import ReferenceCoordinates
from blond.core.ring.beam_physics_relevant_elements import (
    BeamPhysicsRelevantElements,
)
from blond.handle_results.helpers import callers_relative_path
from blond.handle_results.observables_as_elements import (
    BeamObservationInRingElement,
    BunchObservationMetaParams,
    InducedVoltageObservationCR,
)
from blond.physics.impedances.solvers import (
    SingleTurnResonatorConvolutionSolver,
)
from blond.physics.rf_station import SingleHarmonicRFStation
from blond.testing.backend_testing import BLonDTestCase

simulation = Mock(Simulation)
simulation.ring = Mock(Ring)
simulation.ring.elements = Mock(BeamPhysicsRelevantElements)
simulation.ring.n_rf_stations = 2
simulation.ring.section_lengths = [250, 250]
simulation.ring.circumference = 500
simulation.turn_counter = DynamicParameter(None)
simulation.turn_counter.value = 0

beam = Mock(BeamBaseClass)
beam.reference = Mock(ReferenceCoordinates)
beam.common_array_size = 4
beam.reference.time = 0.8
beam.reference.total_energy = 11.0
beam.read_partial_dE.return_value = np.arange(4, dtype=float)
beam.read_partial_dt.return_value = np.arange(4, dtype=float) + 0.1
beam.read_partial_flags.return_value = np.ones(4, dtype=int)
beam._is_counter_rotating = True


def _simulation_with(elements: list) -> Mock:
    """Local simulation mock, so turn counter state does not leak."""
    local_simulation = Mock(Simulation)
    local_simulation.ring = Mock(Ring)
    local_simulation.ring.elements = Mock(BeamPhysicsRelevantElements)
    local_simulation.ring.elements.elements = elements
    local_simulation.turn_counter = DynamicParameter(0)
    return local_simulation


class TestBeamObservationInRingElement(BLonDTestCase):
    def setUp(self) -> None:
        self.observation = BeamObservationInRingElement(
            each_turn_i=1,
            section_index=0,
            n_turns=3,
            folder=callers_relative_path("results/", stacklevel=1),
            name="test_obs",
        )
        self.observation.common_filepath = "test"

        simulation.ring.elements = Mock(BeamPhysicsRelevantElements)
        simulation.ring.elements.get_elements.return_value = [self.observation]

        self.observation.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=3,
        )

    def test_recorders_are_initialized(self):
        """Ensure recorders exist and are DenseArrayRecorder instances."""
        for rec_name in [
            "_dEs",
            "_dts",
            "_flags",
            "_reference_time",
            "_reference_total_energy",
        ]:
            self.assertTrue(hasattr(self.observation, rec_name))
            rec = getattr(self.observation, rec_name)
            self.assertEqual(rec._memory.shape[0], 3)

    def test_track_and_retrieve_data(self):
        """Ensure that calling track() stores data and public properties return it."""
        for _ in range(3):
            self.observation.track(beam)

        np.testing.assert_array_equal(
            self.observation.dEs,
            np.tile(beam.read_partial_dE.return_value, (3, 1)),
            err_msg="ΔE values not recorded correctly",
        )

        np.testing.assert_array_equal(
            self.observation.dts,
            np.tile(beam.read_partial_dt.return_value, (3, 1)),
            err_msg="Δt values not recorded correctly",
        )

        np.testing.assert_array_equal(
            self.observation.flags,
            np.tile(beam.read_partial_flags.return_value, (3, 1)),
            err_msg="Flags not recorded correctly",
        )

        np.testing.assert_array_equal(
            self.observation.reference_time,
            np.full(3, beam.reference.time),
            err_msg="Reference time not recorded correctly",
        )

        np.testing.assert_array_equal(
            self.observation.reference_total_energy,
            np.full(3, beam.reference.total_energy),
            err_msg="Reference total energy not recorded correctly",
        )

    def test_ignores_probe_beam(self):
        observation = BeamObservationInRingElement(
            each_turn_i=1,
            folder=callers_relative_path("results/", stacklevel=1),
        )
        observation.common_filepath = "test"

        simulation.ring.elements = Mock(BeamPhysicsRelevantElements)
        simulation.ring.elements.elements = [observation]
        simulation.ring.elements.get_elements.return_value = [observation]

        observation.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=3,
        )

        probe_beam = Mock(spec=ProbeBeam)
        probe_beam.reference = Mock(ReferenceCoordinates)
        probe_beam.common_array_size = 4
        probe_beam.reference.time = 0.8
        probe_beam.reference.total_energy = 11.0
        probe_beam.read_partial_dE.return_value = np.arange(4, dtype=float)
        probe_beam.read_partial_dt.return_value = (
            np.arange(4, dtype=float) + 0.1
        )
        probe_beam.read_partial_flags.return_value = np.ones(4, dtype=int)

        for _ in range(3):
            observation.track(probe_beam)

        self.assertEqual(len(observation._dEs.get_valid_entries()), 0)
        self.assertEqual(len(observation._dts.get_valid_entries()), 0)
        self.assertEqual(
            len(observation._reference_time.get_valid_entries()), 0
        )
        self.assertEqual(
            len(observation._reference_total_energy.get_valid_entries()), 0
        )
        self.assertEqual(len(observation._flags.get_valid_entries()), 0)

    def test_each_turn_i_with_repeated_element(self):
        """The same element placed 5 times in the ring, observed on turns
        0 and 2 of 3 with ``each_turn_i=2``; all ten recordings must
        fit."""
        observation = BeamObservationInRingElement(
            each_turn_i=2,
            section_index=0,
            n_turns=3,
            folder=callers_relative_path("results/", stacklevel=1),
        )
        local_simulation = _simulation_with([observation] * 5)
        local_simulation.ring.elements.get_elements.return_value = [
            observation
        ] * 5
        observation.on_run_simulation(
            simulation=local_simulation,
            beam=beam,
            n_turns=3,
        )

        for turn_i in range(3):
            if not observation.is_active_this_turn(turn_i=turn_i):
                continue
            for _ in range(5):
                observation.track(beam)

        self.assertEqual(len(observation.dEs), 10)


class TestBunchObservationMetaParams(BLonDTestCase):
    def test_ignores_probe_beam(self):
        observation = BunchObservationMetaParams(
            each_turn_i=1,
            folder=callers_relative_path("results/", stacklevel=1),
        )
        observation.common_filepath = "test"

        simulation.ring.elements = Mock(BeamPhysicsRelevantElements)
        simulation.ring.elements.elements = [observation]

        observation.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=3,
        )

        probe_beam = Mock(spec=ProbeBeam)
        probe_beam.reference = Mock(ReferenceCoordinates)
        probe_beam.common_array_size = 4
        probe_beam.reference.time = 0.8
        probe_beam.reference.total_energy = 11.0
        probe_beam.read_partial_dE.return_value = np.arange(4, dtype=float)
        probe_beam.read_partial_dt.return_value = (
            np.arange(4, dtype=float) + 0.1
        )
        probe_beam.read_partial_flags.return_value = np.ones(4, dtype=int)

        for _ in range(3):
            observation.track(probe_beam)

        self.assertEqual(len(observation.sigma_dt), 0)
        self.assertEqual(len(observation.sigma_dE), 0)
        self.assertEqual(len(observation.mean_dt), 0)
        self.assertEqual(len(observation.mean_dE), 0)
        self.assertEqual(len(observation.rms_emittance), 0)

    def test_each_turn_i_not_dividing_n_turns(self):
        """Turns 0, 2, 4 of 5 are observed with ``each_turn_i=2``; all
        three observations must fit into the recorders."""
        observation = BunchObservationMetaParams(
            each_turn_i=2,
            folder=callers_relative_path("results/", stacklevel=1),
        )
        observation.on_run_simulation(
            simulation=_simulation_with([observation]),
            beam=beam,
            n_turns=5,
        )
        observed_beam = Mock(BeamBaseClass)
        observed_beam.reference = Mock(ReferenceCoordinates)
        observed_beam.reference.total_energy = 11.0
        observed_beam.reference.time = 0.0
        observed_beam.intensity = 1.0
        coordinates = backend.arange(4, dtype=backend.float)
        observed_beam._dt = DistributedArray(coordinates)
        observed_beam._dE = DistributedArray(coordinates)
        observed_beam.rms_emittance = 1.0

        for turn_i in range(5):
            if observation.is_active_this_turn(turn_i=turn_i):
                observation.track(observed_beam)

        self.assertEqual(len(observation.mean_dt), 3)


class TestBunchObservationMetaParamsStatistics(BLonDTestCase):
    """
    The recorded statistics are those of the particles.

    Of the whole beam, or of each filled bucket when a list is given.
    """

    def _observation(self, **kwargs) -> BunchObservationMetaParams:
        observation = BunchObservationMetaParams(
            each_turn_i=1,
            folder=callers_relative_path("results/", stacklevel=1),
            **kwargs,
        )
        observation.common_filepath = callers_relative_path(
            "results/test_statistics", stacklevel=1
        )
        observation.on_run_simulation(
            simulation=_simulation_with([observation]), beam=beam, n_turns=2
        )
        return observation

    def _beam_of(self, dt: np.ndarray, dE: np.ndarray):
        passing = Mock(BeamBaseClass)
        passing.reference = Mock(ReferenceCoordinates)
        passing.reference.total_energy = 11.0
        passing.reference.time = 0.0
        passing.intensity = 2.0e12
        passing._dt = DistributedArray(backend.array(dt, dtype=backend.float))
        passing._dE = DistributedArray(backend.array(dE, dtype=backend.float))
        return passing

    def _rf_station(self, omega_rf: float, phi_rf: float):
        rf_station = Mock(SingleHarmonicRFStation)
        rf_station.get_main_harmonic_omega_rf.return_value = omega_rf
        rf_station.get_main_harmonic_phi_rf.return_value = phi_rf
        return rf_station

    def test_records_the_statistics_of_the_beam(self):
        rng = np.random.default_rng(1)
        dt = 1e-6 + rng.normal(scale=1e-9, size=1000)
        dE = rng.normal(scale=1e6, size=1000)
        observation = self._observation()
        observation.track(self._beam_of(dt, dE))

        np.testing.assert_allclose(observation.mean_dt, [dt.mean()])
        np.testing.assert_allclose(observation.sigma_dt, [dt.std()])
        np.testing.assert_allclose(observation.mean_dE, [dE.mean()])
        np.testing.assert_allclose(observation.sigma_dE, [dE.std()])
        emittance = np.sqrt(np.linalg.det(np.cov(dt, dE, bias=True)))
        np.testing.assert_allclose(observation.rms_emittance, [emittance])
        np.testing.assert_array_equal(observation.n_macroparticles, [1000])
        np.testing.assert_array_equal(observation.n_outside_buckets, [0])

    def test_filled_buckets_follow_the_rf(self):
        """One column per bucket, also after the RF period has changed."""
        phi_rf, start_phase = 0.4, -np.pi
        rf_station = self._rf_station(omega_rf=1.0, phi_rf=phi_rf)
        observation = self._observation(
            filled_buckets=[5, 1],
            rf_station=rf_station,
            bucket_start_phase=start_phase,
        )
        rng = np.random.default_rng(1)
        for turn, t_rf in enumerate((5e-9, 4.5e-9)):
            omega_rf = 2 * np.pi / t_rf
            rf_station.get_main_harmonic_omega_rf.return_value = omega_rf
            t_start = (start_phase - phi_rf) / omega_rf
            bunches = [
                t_start + (bucket + rng.uniform(0.01, 0.99, size=n)) * t_rf
                for bucket, n in ((5, 300), (1, 200), (3, 7))
            ]
            dt = np.concatenate(bunches)
            observation.track(
                self._beam_of(dt, rng.normal(scale=1e6, size=dt.size))
            )
            self.assertEqual(observation.mean_dt.shape, (turn + 1, 2))
            np.testing.assert_allclose(
                observation.mean_dt[turn], [b.mean() for b in bunches[:2]]
            )
            np.testing.assert_allclose(
                observation.sigma_dt[turn], [b.std() for b in bunches[:2]]
            )
            np.testing.assert_array_equal(
                observation.n_macroparticles[turn], [300, 200]
            )
            self.assertEqual(observation.n_outside_buckets[turn], 7)

    def test_filled_buckets_of_an_empty_beam(self):
        observation = self._observation(
            filled_buckets=[0, 1], rf_station=self._rf_station(1e9, 0.0)
        )
        observation.track(self._beam_of(np.zeros(0), np.zeros(0)))
        self.assertTrue(np.all(np.isnan(observation.rms_emittance)))
        self.assertEqual(observation.rms_emittance.shape, (1, 2))
        np.testing.assert_array_equal(observation.n_macroparticles, [[0, 0]])

    def test_filled_buckets_need_an_rf_station(self):
        with self.assertRaises(ValueError):
            BunchObservationMetaParams(each_turn_i=1, filled_buckets=[0])
        with self.assertRaises(ValueError):
            BunchObservationMetaParams(
                each_turn_i=1, rf_station=self._rf_station(1e9, 0.0)
            )

    def test_can_be_saved_without_a_beam_filter(self):
        """`to_disk` must not take an unset option for a missing recorder."""
        observation = self._observation()
        observation.track(self._beam_of(np.arange(4.0), np.arange(4.0)))
        with tempfile.TemporaryDirectory() as folder:
            observation.rename(os.path.join(folder, "statistics"))
            observation.to_disk()
            observation.from_disk()
        np.testing.assert_allclose(observation.mean_dt, [1.5])

    def test_an_empty_beam_records_nan_statistics(self):
        """A beam without particles writes NaN, not a ZeroDivisionError.

        Two-beam feedback runs build such beams; the row keeps the turn,
        energy and intensity aligned with the other beam's.
        """
        observation = BunchObservationMetaParams(
            each_turn_i=1,
            folder=callers_relative_path("results/", stacklevel=1),
        )
        observation.common_filepath = "test"
        simulation.ring.elements = Mock(BeamPhysicsRelevantElements)
        simulation.ring.elements.elements = [observation]
        observation.on_run_simulation(
            simulation=simulation, beam=beam, n_turns=1
        )
        passing = Mock(BeamBaseClass)
        passing.reference = Mock(ReferenceCoordinates)
        passing.reference.total_energy = 11.0
        passing.reference.time = 0.0
        passing.intensity = 0.0
        passing._dt = DistributedArray(backend.zeros(0, dtype=backend.float))
        passing._dE = DistributedArray(backend.zeros(0, dtype=backend.float))

        observation.track(passing)

        self.assertEqual(len(observation.mean_dt), 1)
        for recorded in (
            observation.mean_dt,
            observation.mean_dE,
            observation.sigma_dt,
            observation.sigma_dE,
            observation.rms_emittance,
        ):
            self.assertTrue(np.isnan(recorded[0]))


class TestBunchObservationMetaParamsPlacement(BLonDTestCase):
    """Turn, energy and intensity records plus the placement bookkeeping."""

    def _observation(self, **kwargs) -> BunchObservationMetaParams:
        observation = BunchObservationMetaParams(
            each_turn_i=1,
            folder=callers_relative_path("results/", stacklevel=1),
            **kwargs,
        )
        observation.common_filepath = "test"
        simulation.ring.elements = Mock(BeamPhysicsRelevantElements)
        simulation.ring.elements.elements = [observation]
        observation.on_run_simulation(
            simulation=simulation, beam=beam, n_turns=3
        )
        return observation

    def _real_beam(self):
        real = Mock(BeamBaseClass)
        real.reference = Mock(ReferenceCoordinates)
        real.reference.time = 0.0
        real.reference.total_energy = 63.0e9
        real.intensity = 2.7e12
        # Distributed arrays, as a real beam holds its coordinates.
        real._dt = DistributedArray(
            backend.array([0.0, 1.0e-12, 2.0e-12, 3.0e-12], backend.float)
        )
        real._dE = DistributedArray(
            backend.array([-1.0e6, 0.0, 1.0e6, 2.0e6], backend.float)
        )
        real.rms_emittance = 1.0e-6
        return real

    def test_records_turn_energy_and_intensity(self):
        observation = self._observation(turn_fraction=0.25)
        real = self._real_beam()
        for turn in range(3):
            simulation.turn_counter.value = turn
            real.intensity = 2.7e12 * (1.0 - 0.1 * turn)
            observation.track(real)
        simulation.turn_counter.value = 0
        np.testing.assert_array_equal(observation.turns, [0.25, 1.25, 2.25])
        np.testing.assert_array_equal(observation.total_energy, [63.0e9] * 3)
        np.testing.assert_allclose(
            observation.intensity, 2.7e12 * np.array([1.0, 0.9, 0.8])
        )
        self.assertEqual(len(observation.sigma_dt), 3)

    def test_beam_filter_selects_one_beam(self):
        wanted = self._real_beam()
        other = self._real_beam()
        observation = self._observation(beam=wanted)
        observation.track(other)
        observation.track(wanted)
        observation.track(other)
        self.assertEqual(len(observation.turns), 1)
        self.assertEqual(len(observation.intensity), 1)

    def test_placement_bookkeeping(self):
        observation = BunchObservationMetaParams(
            each_turn_i=1,
            folder="",
            section_index=3,
            name="stats_s3",
            label="co_rotating",
            turn_fraction=0.5,
        )
        self.assertEqual(observation.section_index, 3)
        self.assertEqual(observation.name, "stats_s3")
        self.assertEqual(observation.label, "co_rotating")
        self.assertEqual(observation.turn_fraction, 0.5)
        # The label defaults to the name.
        unlabeled = BunchObservationMetaParams(
            each_turn_i=1, folder="", name="just_a_name"
        )
        self.assertEqual(unlabeled.label, "just_a_name")


class TestInducedVoltageObservationCR(BLonDTestCase):
    def test_no_induced_voltage(self):
        wakefield = WakeField(
            solver=SingleTurnResonatorConvolutionSolver(),
            sources=(
                Resonators(
                    center_frequencies=1, shunt_impedances=1, quality_factors=1
                ),
            ),
        )
        wakefield._profile = Mock(StaticProfile)
        wakefield._profile.hist_x = np.arange(3)

        observation = InducedVoltageObservationCR(
            each_turn_i=1,
            folder=callers_relative_path("results/", stacklevel=1),
            wake_field=wakefield,
        )
        observation.common_filepath = "test"

        simulation.ring.elements = Mock(BeamPhysicsRelevantElements)
        simulation.ring.elements.elements = [observation]

        observation.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=3,
        )

        probe_beam = Mock(spec=ProbeBeam)
        probe_beam.reference = Mock(ReferenceCoordinates)
        probe_beam.common_array_size = 4
        probe_beam.reference.time = 0.8
        probe_beam.reference.total_energy = 11.0
        probe_beam.read_partial_dE.return_value = np.arange(4, dtype=float)
        probe_beam.read_partial_dt.return_value = (
            np.arange(4, dtype=float) + 0.1
        )
        probe_beam.read_partial_flags.return_value = np.ones(4, dtype=int)
        probe_beam._is_counter_rotating = True

        for _ in range(3):
            observation.track(probe_beam)

        # no observation due to attribute error
        self.assertEqual(
            len(observation._induced_voltage.get_valid_entries()), 0
        )
        self.assertEqual(
            len(observation._beam_reference_time.get_valid_entries()), 0
        )
        self.assertEqual(len(observation._beam_profile.get_valid_entries()), 0)

    def test_each_turn_i_not_dividing_n_turns(self):
        """Turns 0, 2, 4 of 5 are observed with ``each_turn_i=2``, each
        recording both beams; all six observations must fit."""
        wake_field = Mock(WakeField)
        wake_field._profile = Mock(StaticProfile)
        wake_field._profile.hist_x = np.arange(3)
        wake_field.profile = wake_field._profile
        wake_field.profile.hist_y = np.ones(3)
        wake_field.induced_voltage = np.ones(3)

        observation = InducedVoltageObservationCR(
            each_turn_i=2,
            folder=callers_relative_path("results/", stacklevel=1),
            wake_field=wake_field,
        )
        local_simulation = _simulation_with([observation])
        observation.on_run_simulation(
            simulation=local_simulation,
            beam=beam,
            n_turns=5,
        )
        observed_beam = Mock(BeamBaseClass)
        observed_beam.reference = Mock(ReferenceCoordinates)
        observed_beam.reference.time = 0.8

        for turn_i in range(5):
            local_simulation.turn_counter.value = turn_i
            if not observation.is_active_this_turn(turn_i=turn_i):
                continue
            # OBS CAV OBS per beam: only the second passage records
            for is_counter_rotating in (False, True):
                observed_beam._is_counter_rotating = is_counter_rotating
                observation.track(observed_beam)
                observation.track(observed_beam)

        self.assertEqual(len(observation.beam_reference_time), 6)

    def _record_one_passage(self, parent) -> InducedVoltageObservationCR:
        """Record one passage of an observation on a station layout.

        The induced voltage is 5 V everywhere; the station's RF gap
        voltage is 100 V without a feedback and 90 V with one, so the
        total says which branch was taken.
        """
        grid = backend.linspace(0.0, 1e-9, 16)
        wake_field = Mock(WakeField)
        wake_field._profile = Mock(StaticProfile)
        wake_field._profile.hist_x = grid
        wake_field.profile = wake_field._profile
        wake_field.profile.hist_y = backend.ones(16)
        wake_field.induced_voltage = backend.full(16, 5.0)
        wake_field._parent_rf_station = parent

        observation = InducedVoltageObservationCR(
            each_turn_i=1,
            folder=callers_relative_path("results/", stacklevel=1),
            wake_field=wake_field,
        )
        observation.on_run_simulation(
            simulation=_simulation_with([observation]),
            beam=beam,
            n_turns=2,
        )
        observed_beam = Mock(BeamBaseClass)
        observed_beam.reference = Mock(ReferenceCoordinates)
        observed_beam.reference.time = 0.0
        observed_beam._is_counter_rotating = False
        # OBS CAV OBS: only the second passage records.
        observation.track(observed_beam)
        observation.track(observed_beam)
        return observation

    def _station(self, feedback_list) -> Mock:
        grid = backend.linspace(0.0, 1e-9, 16)
        station = Mock()
        station.cavity_feedback_list = feedback_list
        station.any_feedback_not_none = any(
            feedback is not None for feedback in feedback_list
        )
        for feedback in feedback_list:
            if feedback is not None:
                feedback.profile.hist_x = grid
        station.calc_gap_voltage_without_feedbacks.side_effect = lambda ts: (
            backend.full(len(ts), 100.0)
        )
        station.calc_gap_voltage_with_feedbacks.return_value = backend.full(
            16, 90.0
        )
        return station

    def test_total_voltage_with_feedback_on_a_higher_harmonic_only(self):
        """``[None, feedback]`` is a valid multi-harmonic layout.

        The total voltage must use the attached feedback's grid, not slot
        0, and write the induced and total rows together.
        """
        for feedback_list, expected in (
            ([None], 105.0),
            ([Mock()], 95.0),
            ([None, Mock()], 95.0),
        ):
            with self.subTest(slots=len(feedback_list)):
                observation = self._record_one_passage(
                    self._station(feedback_list)
                )
                self.assertEqual(len(observation.induced_voltage), 1)
                self.assertEqual(len(observation.total_voltage), 1)
                np.testing.assert_array_equal(
                    observation.total_voltage[0], np.full(16, expected)
                )


if __name__ == "__main__":
    unittest.main()
