import os
import tempfile
import unittest
import warnings
from copy import deepcopy
from unittest.mock import Mock, PropertyMock

import numpy as np
import pytest
from matplotlib import pyplot as plt

from blond import (
    Beam,
    BiGaussian,
    BoxLosses,
    DriftSimple,
    MagneticCyclePerTurn,
    Ring,
    Simulation,
    SingleHarmonicRFStation,
    StaticProfile,
    WakeField,
    electron,
    momentum_compaction_factor,
    proton,
)
from blond.core.backends.mpi_distributed.distributed_array import (
    DistributedArray,
)
from blond.core.backends.mpi_distributed.helpers import mpi_is_distributed
from blond.core.base import DynamicParameter
from blond.core.beam.base import BeamBaseClass
from blond.core.beam.beams import ProbeBeam
from blond.core.beam.flags import BeamFlags
from blond.core.offenders import hold_strongly
from blond.core.reference_clock.reference_clock import ReferenceCoordinates
from blond.generals.plotting_ import DEFAULT_CMAP
from blond.handle_results.array_recorders import DenseArrayRecorder
from blond.handle_results.helpers import callers_relative_path
from blond.handle_results.observables import (
    BeamHist2dOncePerTurn,
    BeamObservationOncePerTurn,
    BeamStatisticsOncePerTurn,
    CavityEnvelopeSummary,
    ControllerCorrectionSummary,
    DriftObservation,
    DynamicProfileConstNBinsObservation,
    FullTurnCavityObservation,
    IQCavityFeedbackObservation,
    ObservablesBaseClass,
    ObservablesOncePerTurnBase,
    RFStationPhaseObservation,
    SimulationObservation,
    StaticMultiProfileObservation,
    StaticProfileObservation,
    WakeFieldObservation,
)
from blond.physics.drifts import DriftExact
from blond.physics.impedances.solvers import (
    SingleTurnResonatorConvolutionSolver,
)
from blond.physics.impedances.sources import Resonators
from blond.physics.profiles import DynamicProfileConstNBins
from blond.testing.backend_testing import BLonDTestCase
from blond.utilities.separatrix.symbolic_separatrix import (
    SymbolicSeparatrixHelper,
)

simulation = Mock(
    Simulation,
)
simulation.ring.n_rf_stations = 2
simulation.ring.section_lengths = [250, 250]
simulation.ring.circumference = 500
simulation.turn_counter = DynamicParameter(None)
simulation.turn_counter.value = 0
simulation.current_t_rev = 123
BEAM_COMMON_ARRAY_SIZE = 128
beam = Beam(intensity=1, particle_type=proton)
beam.setup_beam(
    dt=np.ones(BEAM_COMMON_ARRAY_SIZE),
    dE=np.append(np.ones(BEAM_COMMON_ARRAY_SIZE - 1), [2]),
    reference_time=0.8,
    reference_total_energy=11,
)
sep_helper = Mock(SymbolicSeparatrixHelper)
dE_sep = np.ones(256)
sep_helper.get_separatrix.return_value = np.stack([dE_sep, -dE_sep])
simulation._get_separatrix_helper.return_value = sep_helper


def _patch_mpi_size_two(test_case):
    """Make `mpi_is_distributed()` report two MPI ranks."""
    import importlib
    from unittest.mock import patch

    helpers = importlib.import_module(
        "blond.core.backends.mpi_distributed.helpers"
    )
    patcher = patch.object(helpers, "MPI_SIZE", 2)
    patcher.start()
    test_case.addCleanup(patcher.stop)


class ObservablesHelper(ObservablesOncePerTurnBase):
    def _update(self) -> None:
        pass

    def to_disk(self) -> None:
        pass

    def from_disk(self) -> None:
        pass


class ObservablesBaseHelper(ObservablesBaseClass):
    def update(self) -> None:
        pass


class TestObservablesBaseClass(BLonDTestCase):
    def test___init___default_folder(self) -> None:
        """The default ``folder=""`` must not crash the constructor."""
        observables = ObservablesBaseHelper()
        self.assertTrue(observables.common_filepath.endswith("last"))

    def test_update_records_only_every_each_turn_i_th_turn(self) -> None:
        """``update`` honours ``each_turn_i`` whoever calls it.

        A simulation element calls ``update`` of an observable attached
        with ``add_observable`` on every turn. The recorders hold only
        ``ceil(n_turns / each_turn_i)`` rows, so recording every turn
        overflowed them (and mislabelled the rows against
        ``turns_array``).
        """
        recorded_turns = []

        class _Counting(ObservablesOncePerTurnBase):
            def _update(self) -> None:
                recorded_turns.append(self._simulation.turn_counter.value)

        observable = _Counting(each_turn_i=2)
        local_simulation = Mock(Simulation)
        local_simulation.turn_counter = DynamicParameter(0)
        observable.on_run_simulation(
            simulation=local_simulation, beam=Mock(), n_turns=5
        )
        for turn_i in range(5):
            local_simulation.turn_counter.value = turn_i
            observable.update()

        self.assertEqual(recorded_turns, [0, 2, 4])
        np.testing.assert_array_equal(observable.turns_array, [0, 2, 4])


class TestDenseArrayRecorder(BLonDTestCase):
    def test___init__(self):
        DenseArrayRecorder(
            filepath=callers_relative_path("not_exists.txt", stacklevel=1),
            shape=(
                1,
                1,
            ),
            dtype=float,
            overwrite=True,
        )

    def test___init___warns(self):
        with self.assertWarns(UserWarning):
            DenseArrayRecorder(
                filepath=callers_relative_path(
                    "resources/exists", stacklevel=1
                ),
                shape=(
                    1,
                    1,
                ),
                dtype=float,
                overwrite=False,
            )


class TestObservables(BLonDTestCase):
    def setUp(self) -> None:
        self.observables = ObservablesHelper(
            each_turn_i=1,
            folder=callers_relative_path("results/", stacklevel=1),
        )

    def test___init__(self) -> None:
        self.assertEqual(self.observables.each_turn_i, 1)
        self.assertEqual(
            self.observables.common_filepath,
            callers_relative_path("results/", stacklevel=1) + "last",
        )

    def test_from_disk(self) -> None:
        self.observables.on_init_simulation(
            simulation=simulation,
        )
        self.observables.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=100,
        )
        self.observables.update()
        self.observables.to_disk()

        self.observables.from_disk()

    def test_on_run_simulation(self) -> None:
        self.observables.on_init_simulation(
            simulation=simulation,
        )
        self.observables.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=100,
        )

        assert len(self.observables.turns_array) == (self.observables._n_turns)
        assert np.all(
            np.where(np.diff(self.observables.turns_array) <= 0)
            == np.array([])
        )  # monotonic increase
        assert np.mean(np.diff(self.observables.turns_array[:])), 1

        self.observables.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=100,
        )

    def test_rename(self) -> None:
        self.observables = ObservablesHelper(
            each_turn_i=1,
            folder=callers_relative_path("results/", stacklevel=1),
        )

        self.observables.on_init_simulation(
            simulation=simulation,
        )
        self.observables.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=100,
        )

        # without recorders, should run through
        orig_name = self.observables.common_filepath
        self.observables.rename(orig_name + "_1")
        assert self.observables.common_filepath == orig_name + "_1"

        self.observables._example_densr_arr_rec = DenseArrayRecorder(
            f"{orig_name}_1_example_densr_arr_rec", (1, 1)
        )
        recorders = self.observables.get_recorders()
        assert len(recorders) == 1

        recorders[0][1].filepath = "Notsame"
        with self.assertRaises(NameError):
            self.observables.rename("")
        recorders[0][1].filepath = orig_name + "_1"
        self.observables.rename(orig_name + "_2")
        assert self.observables.common_filepath == orig_name + "_2"

    def test_assert_lateinit_fail(self) -> None:
        obs_helper = ObservablesHelper(each_turn_i=0)

        obs_helper.dummy_value = None

        with self.assertRaises(AssertionError):
            obs_helper.get_recorders()
        with self.assertRaises(AssertionError):
            obs_helper.assert_lateinit()


class TestBeamObservation(BLonDTestCase):
    def setUp(self) -> None:
        self.bunch_observation = BeamObservationOncePerTurn(
            each_turn_i=1,
            folder=callers_relative_path("results/", stacklevel=1),
        )

        self.beam = Beam(
            intensity=100,
            particle_type=electron,
        )
        common_array_size = 128
        self.beam.setup_beam(
            reference_time=0.8,
            reference_total_energy=11,
            dt=np.ones(common_array_size),
            dE=np.ones(common_array_size),
            flags=np.ones(common_array_size),
        )

    def test___init__(self) -> None:
        self.assertEqual(self.bunch_observation.each_turn_i, 1)
        self.assertEqual(
            self.bunch_observation.common_filepath,
            callers_relative_path("results/", stacklevel=1) + "last",
        )

    def _observe_after_losing_first_particle(self, id_offset: int = 0):
        """Rows of an observation of 4 particles, after losing the first.

        `id_offset` shifts the ids, as on MPI ranks after the first.
        """
        beam = Beam(intensity=100, particle_type=electron)
        beam.setup_beam(
            reference_time=0.8,
            reference_total_energy=11,
            dt=np.array([0.0, 1.0, 2.0, 3.0]),
            dE=np.array([10.0, 11.0, 12.0, 13.0]),
        )
        beam._ids.array_local += id_offset
        self.bunch_observation.on_init_simulation(simulation=simulation)
        self.bunch_observation.on_run_simulation(
            simulation=simulation, beam=beam, n_turns=2
        )
        self.addCleanup(setattr, simulation.turn_counter, "value", 0)
        simulation.turn_counter.value = 0
        self.bunch_observation.update()
        beam._flags.array_local[0] = BeamFlags.LOST.value
        beam.purge_flagged_entries()  # moves the last particle forward
        simulation.turn_counter.value = 1
        self.bunch_observation.update()
        return self.bunch_observation.dts, self.bunch_observation.dEs

    def test_purged_particles_keep_their_columns(self) -> None:
        dts, dEs = self._observe_after_losing_first_particle()
        np.testing.assert_array_equal(dts[0], [0.0, 1.0, 2.0, 3.0])
        np.testing.assert_array_equal(dts[1], [np.nan, 1.0, 2.0, 3.0])
        np.testing.assert_array_equal(dEs[1], [np.nan, 11.0, 12.0, 13.0])

    def test_ids_not_starting_at_zero(self) -> None:
        """Ranks after the first hold ids offset by the ranks before."""
        dts, _ = self._observe_after_losing_first_particle(id_offset=4)
        np.testing.assert_array_equal(dts[1], [np.nan, 1.0, 2.0, 3.0])

    def test_mpi_warns_about_incomplete_data(self) -> None:
        _patch_mpi_size_two(self)
        self.bunch_observation.on_init_simulation(simulation=simulation)
        with self.assertWarnsRegex(UserWarning, "incomplete"):
            self.bunch_observation.on_run_simulation(
                simulation=simulation, beam=self.beam, n_turns=10
            )

    def test_from_disk(self) -> None:
        self.bunch_observation.on_init_simulation(
            simulation=simulation,
        )
        self.bunch_observation.on_run_simulation(
            simulation=simulation,
            beam=self.beam,
            n_turns=100,
        )
        self.bunch_observation.update()

        # test properties
        np.testing.assert_almost_equal(
            self.bunch_observation.dts,
            self.bunch_observation._dts.get_valid_entries(),
        )
        np.testing.assert_almost_equal(
            self.bunch_observation.dEs,
            self.bunch_observation._dEs.get_valid_entries(),
        )
        np.testing.assert_almost_equal(
            self.bunch_observation.flags,
            self.bunch_observation._flags.get_valid_entries(),
        )
        np.testing.assert_almost_equal(
            self.bunch_observation.reference_time,
            self.bunch_observation._reference_time.get_valid_entries(),
        )
        np.testing.assert_almost_equal(
            self.bunch_observation.reference_total_energy,
            self.bunch_observation._reference_total_energy.get_valid_entries(),
        )

        self.bunch_observation.to_disk()

        to_compare = BeamObservationOncePerTurn(
            each_turn_i=1,
            folder=callers_relative_path("results/", stacklevel=1),
        )
        to_compare.on_run_simulation(
            simulation=simulation,
            beam=self.beam,
            n_turns=100,
        )
        to_compare.from_disk()

        np.testing.assert_almost_equal(
            to_compare.dts, self.bunch_observation.dts
        )
        np.testing.assert_almost_equal(
            to_compare.dEs, self.bunch_observation.dEs
        )
        np.testing.assert_almost_equal(
            to_compare.flags, self.bunch_observation.flags
        )
        np.testing.assert_almost_equal(
            to_compare.reference_time, self.bunch_observation.reference_time
        )
        np.testing.assert_almost_equal(
            to_compare.reference_total_energy,
            self.bunch_observation.reference_total_energy,
        )

    def test_lossy_simulation(self):
        DEV_DRAW = False
        for intensity in (0, 1e9):
            ring = Ring(26658.883)

            rf_station = SingleHarmonicRFStation()
            rf_station.harmonic = 35640
            rf_station.voltage = 6e6
            rf_station.phi_rf_design = 0

            N_TURNS = int(1e3)

            energy_cycle = MagneticCyclePerTurn(
                value_init=450e9,
                values_after_turn=np.linspace(450e9, 450e9, N_TURNS),
                reference_particle=proton,
            )

            drift1 = DriftSimple(
                orbit_length=26658.883,
            )
            drift1.momentum_compaction_factor = momentum_compaction_factor(
                transition_gamma=55.759505
            )
            loss_box = BoxLosses(  # This is required to test the observable with losses
                purge_flagged_macroparticles=True,
                t_min=0,
                t_max=2.5e-9,
            )

            beam1 = Beam(
                intensity=intensity,
                particle_type=proton,
            )

            sim = Simulation.from_locals(locals())
            sim.print_one_turn_execution_order()
            sim.prepare_beam(
                beam=beam1,
                preparation_routine=BiGaussian(
                    sigma_dt=0.4e-9 / 4,
                    sigma_dE=1e9 / 4,
                    reinsertion=False,
                    seed=1,
                    n_macroparticles=1e3,
                ),
            )

            phase_observation = RFStationPhaseObservation(
                each_turn_i=1,
                rf_station=rf_station,
            )
            bunch_observation = BeamObservationOncePerTurn(each_turn_i=2)
            obs_beam_hist2d = BeamHist2dOncePerTurn(
                each_turn_i=2, bins=128 if intensity == 0 else (128, 64)
            )
            sim.run_simulation(
                beams=(beam1,),
                n_turns=N_TURNS,
                observe=(
                    phase_observation,
                    bunch_observation,
                    obs_beam_hist2d,
                ),
            )
            plt.plot(phase_observation.phases)
            if DEV_DRAW:  # one plot per observed turn, only for inspection
                plt.figure()
                for i in range(bunch_observation.dts.shape[0]):
                    plt.clf()
                    sel = ~np.isnan(bunch_observation.dts[i, :])
                    plt.hist2d(
                        bunch_observation.dts[i, sel],
                        bunch_observation.dEs[i, sel],
                        bins=256,
                        # range=[[0, 2.5e-9], [-4e8, 4e8]],
                    )
            obs_beam_hist2d.plot(
                result_idx=-1
            )  # tests that the plots are functional
            obs_beam_hist2d.plot_fancy(
                result_idx=-1
            )  # tests that the plot are functional
            plt.close("all")
        plt.show()


class TestBeamHist2dOncePerTurn(BLonDTestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(seed=1)
        self.dt = rng.normal(loc=1e-9, scale=1e-10, size=1000)
        self.dE = rng.normal(loc=0.0, scale=1e8, size=1000)
        self.beam = Beam(intensity=1e10, particle_type=proton)
        self.beam.setup_beam(
            dt=self.dt.copy(),
            dE=self.dE.copy(),
            reference_time=0.8,
            reference_total_energy=11,
        )
        self.obs = BeamHist2dOncePerTurn(
            each_turn_i=1,
            folder=callers_relative_path("results/", stacklevel=1),
            bins=(16, 8),
        )
        self.obs.on_init_simulation(simulation=simulation)
        self.obs.on_run_simulation(
            simulation=simulation, beam=self.beam, n_turns=10
        )
        self.obs.update()

    def test_mpi_does_not_warn_about_incomplete_data(self) -> None:
        _patch_mpi_size_two(self)
        obs = BeamHist2dOncePerTurn(each_turn_i=1, bins=(16, 8))
        obs.on_init_simulation(simulation=simulation)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            obs.on_run_simulation(
                simulation=simulation, beam=self.beam, n_turns=10
            )
        messages = [str(warning.message) for warning in caught]
        self.assertFalse(
            any("incomplete" in message for message in messages), messages
        )

    def test_explicit_range_matches_numpy_histogram2d(self) -> None:
        hist_range = ((0.5e-9, 1.5e-9), (-3e8, 3e8))
        obs = BeamHist2dOncePerTurn(
            each_turn_i=1, bins=(16, 8), range=hist_range
        )
        obs.on_init_simulation(simulation=simulation)
        obs.on_run_simulation(
            simulation=simulation, beam=self.beam, n_turns=10
        )
        obs.update()
        hist2d, xedges, yedges = np.histogram2d(
            self.dt, self.dE, bins=(16, 8), range=hist_range, density=True
        )
        np.testing.assert_allclose(obs.hist2d[0], hist2d)
        np.testing.assert_allclose(obs.xedges[0], xedges)
        np.testing.assert_allclose(obs.yedges[0], yedges)

    def test_getters_match_numpy_histogram2d(self) -> None:
        hist2d, xedges, yedges = np.histogram2d(
            self.dt, self.dE, bins=(16, 8), density=True
        )
        self.assertEqual(self.obs.hist2d.shape, (1, 16, 8))
        self.assertEqual(self.obs.xedges.shape, (1, 17))
        self.assertEqual(self.obs.yedges.shape, (1, 9))
        np.testing.assert_allclose(self.obs.hist2d[0], hist2d)
        np.testing.assert_allclose(self.obs.xedges[0], xedges)
        np.testing.assert_allclose(self.obs.yedges[0], yedges)

    def test_getters_of_scalars(self) -> None:
        np.testing.assert_allclose(self.obs.intensity, [1e10])
        np.testing.assert_allclose(self.obs.reference_time, [0.8])
        np.testing.assert_allclose(self.obs.reference_total_energy, [11])

    def test_plot_uses_default_cmap(self) -> None:
        image = self.obs.plot(result_idx=-1)
        self.assertEqual(image.get_cmap().name, DEFAULT_CMAP)
        plt.close(image.axes.figure)

    def test_plot_fancy_uses_default_cmap(self) -> None:
        ax_main, _, _ = self.obs.plot_fancy(result_idx=-1)
        self.assertEqual(ax_main.images[0].get_cmap().name, DEFAULT_CMAP)
        plt.close(ax_main.figure)


@pytest.mark.mpi
class TestBeamHist2dOncePerTurnMPI(BLonDTestCase):
    def setUp(self) -> None:
        if not mpi_is_distributed():
            self.skipTest("Only with MPI")

    def test_histogram_covers_the_whole_beam(self) -> None:
        rng = np.random.default_rng(seed=1)
        dt = rng.normal(loc=1e-9, scale=1e-10, size=1000)
        dE = rng.normal(loc=0.0, scale=1e8, size=1000)
        beam = Beam(intensity=1e10, particle_type=proton)
        beam.setup_beam(
            dt=dt.copy(),
            dE=dE.copy(),
            reference_time=0.8,
            reference_total_energy=11,
            mpi_mode="root-distributes",
        )
        self.assertLess(beam.dt.local_size, 1000)
        obs = BeamHist2dOncePerTurn(each_turn_i=1, bins=(16, 8))
        obs.on_init_simulation(simulation=simulation)
        obs.on_run_simulation(simulation=simulation, beam=beam, n_turns=10)
        obs.update()
        hist2d, xedges, yedges = np.histogram2d(
            dt, dE, bins=(16, 8), density=True
        )
        np.testing.assert_allclose(obs.xedges[0], xedges)
        np.testing.assert_allclose(obs.yedges[0], yedges)
        np.testing.assert_allclose(obs.hist2d[0], hist2d)


@pytest.mark.mpi
class TestBeamObservationMPI(BLonDTestCase):
    def setUp(self) -> None:
        if not mpi_is_distributed():
            self.skipTest("Only with MPI")

    def test_each_rank_records_its_chunk_after_losses(self) -> None:
        from blond.core.backends.mpi_distributed.helpers import (
            MPI_RANK,
            MPI_SIZE,
        )

        n_per_rank = 4
        n_total = n_per_rank * MPI_SIZE
        dt = np.arange(n_total, dtype=float)
        beam = Beam(intensity=1e10, particle_type=proton)
        beam.setup_beam(
            dt=dt.copy(),
            dE=-dt,
            reference_time=0.8,
            reference_total_energy=11,
            mpi_mode="root-distributes",
        )
        obs = BeamObservationOncePerTurn(each_turn_i=1, warn=False)
        obs.on_init_simulation(simulation=simulation)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # incomplete data
            obs.on_run_simulation(simulation=simulation, beam=beam, n_turns=2)
        beam._flags.array_local[0] = BeamFlags.LOST.value
        beam.purge_flagged_entries()  # collective, every rank
        obs.update()
        chunk = dt[MPI_RANK * n_per_rank : (MPI_RANK + 1) * n_per_rank]
        expected = chunk.copy()
        expected[0] = np.nan
        np.testing.assert_array_equal(obs.dts[0], expected)


class TestBunchStatistics(BLonDTestCase):
    def setUp(self) -> None:
        self.beam = Beam(
            intensity=100,
            particle_type=electron,
        )
        common_array_size = 128
        self.beam.setup_beam(
            dE=np.ones(common_array_size),
            dt=np.ones(common_array_size),
            reference_time=0.8,
            reference_total_energy=11,
        )

        self.bunch_statistics = BeamStatisticsOncePerTurn(
            each_turn_i=1,
            folder=callers_relative_path("results/", stacklevel=1),
        )

    def test___init__(self) -> None:
        self.assertEqual(self.bunch_statistics.each_turn_i, 1)
        self.assertEqual(
            self.bunch_statistics.common_filepath,
            callers_relative_path("results/", stacklevel=1) + "last",
        )

    def test_from_disk(self) -> None:
        self.bunch_statistics.on_init_simulation(
            simulation=simulation,
        )
        self.bunch_statistics.on_run_simulation(
            simulation=simulation,
            beam=self.beam,
            n_turns=100,
        )
        self.bunch_statistics.update()

        # test properties
        np.testing.assert_almost_equal(
            self.bunch_statistics.bunch_position,
            self.bunch_statistics._bunch_position.get_valid_entries(),
        )
        np.testing.assert_almost_equal(
            self.bunch_statistics.energy_spread,
            self.bunch_statistics._energy_spread.get_valid_entries(),
        )
        np.testing.assert_almost_equal(
            self.bunch_statistics.bunch_length,
            self.bunch_statistics._bunch_length.get_valid_entries(),
        )
        np.testing.assert_almost_equal(
            self.bunch_statistics.reference_time,
            self.bunch_statistics._reference_time.get_valid_entries(),
        )
        np.testing.assert_almost_equal(
            self.bunch_statistics.reference_total_energy,
            self.bunch_statistics._reference_total_energy.get_valid_entries(),
        )

        self.bunch_statistics.to_disk()

        to_compare = BeamStatisticsOncePerTurn(
            each_turn_i=1,
            folder=callers_relative_path("results/", stacklevel=1),
        )
        to_compare.on_run_simulation(
            simulation=simulation,
            beam=self.beam,
            n_turns=100,
        )
        to_compare.from_disk()

        np.testing.assert_almost_equal(
            to_compare.bunch_position, self.bunch_statistics.bunch_position
        )
        np.testing.assert_almost_equal(
            to_compare.energy_spread, self.bunch_statistics.energy_spread
        )
        np.testing.assert_almost_equal(
            to_compare.bunch_length, self.bunch_statistics.bunch_length
        )
        np.testing.assert_almost_equal(
            to_compare.reference_time, self.bunch_statistics.reference_time
        )
        np.testing.assert_almost_equal(
            to_compare.reference_total_energy,
            self.bunch_statistics.reference_total_energy,
        )

    def test_mean_dE(self) -> None:
        dE = np.linspace(-1e6, 3e6, 128)
        self.beam.setup_beam(
            dt=np.ones(128, dtype=float),
            dE=dE,
            reference_time=0.8,
            reference_total_energy=11,
        )
        self.bunch_statistics.on_init_simulation(simulation=simulation)
        self.bunch_statistics.on_run_simulation(
            simulation=simulation, beam=self.beam, n_turns=10
        )
        self.bunch_statistics.update()
        np.testing.assert_allclose(self.bunch_statistics.mean_dE, [1e6])

    def test_macroparticle_counts(self) -> None:
        flags = np.full(128, BeamFlags.ACTIVE.value, dtype=np.int32)
        flags[:10] = BeamFlags.LOST.value
        self.beam.setup_beam(
            dt=np.ones(128, dtype=float),
            dE=np.ones(128, dtype=float),
            flags=flags,
            reference_time=0.8,
            reference_total_energy=11,
        )
        self.bunch_statistics.on_init_simulation(simulation=simulation)
        self.bunch_statistics.on_run_simulation(
            simulation=simulation, beam=self.beam, n_turns=10
        )
        self.bunch_statistics.update()
        np.testing.assert_array_equal(
            self.bunch_statistics.n_macroparticles, [128]
        )
        np.testing.assert_array_equal(
            self.bunch_statistics.n_active_macroparticles, [118]
        )


class TestRFStationPhaseObservation(BLonDTestCase):
    def setUp(self) -> None:
        rf_station = Mock(
            SingleHarmonicRFStation,
        )
        rf_station.n_rf = 12
        rf_station.phi_rf = 1
        rf_station.delta_phi_rf = 1
        rf_station.omega_rf = 1
        rf_station.delta_omega_rf = 1
        rf_station.voltage = 1
        self.rf_station_phase_observation = RFStationPhaseObservation(
            each_turn_i=1,
            rf_station=rf_station,
            folder=callers_relative_path("results/", stacklevel=1),
        )

    def test___init__(self) -> None:
        self.rf_station_phase_observation = RFStationPhaseObservation(
            each_turn_i=1,
            rf_station=Mock(
                SingleHarmonicRFStation,
                folder=callers_relative_path("results/", stacklevel=1),
            ),
        )

    def test_from_disk(self) -> None:
        self.rf_station_phase_observation.on_init_simulation(
            simulation=simulation,
        )
        self.rf_station_phase_observation.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=100,
        )
        self.rf_station_phase_observation.update()
        self.rf_station_phase_observation.to_disk()

        # test properties
        np.testing.assert_almost_equal(
            self.rf_station_phase_observation.phases,
            self.rf_station_phase_observation._phases.get_valid_entries(),
        )
        np.testing.assert_almost_equal(
            self.rf_station_phase_observation.omegas,
            self.rf_station_phase_observation._omegas.get_valid_entries(),
        )
        np.testing.assert_almost_equal(
            self.rf_station_phase_observation.voltages,
            self.rf_station_phase_observation._voltages.get_valid_entries(),
        )

        self.rf_station_phase_observation.to_disk()

        to_compare = RFStationPhaseObservation(
            each_turn_i=1,
            rf_station=self.rf_station_phase_observation._rf_station,
            folder=callers_relative_path("results/", stacklevel=1),
        )
        to_compare.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=100,
        )
        to_compare.from_disk()

        np.testing.assert_almost_equal(
            to_compare.phases, self.rf_station_phase_observation.phases
        )
        np.testing.assert_almost_equal(
            to_compare.omegas, self.rf_station_phase_observation.omegas
        )
        np.testing.assert_almost_equal(
            to_compare.voltages, self.rf_station_phase_observation.voltages
        )


class TestStaticProfileObservation(BLonDTestCase):
    def setUp(self) -> None:
        profile = Mock(StaticProfile)
        profile.n_bins = 12
        type(profile).hist_y = PropertyMock(
            return_value=np.ones(profile.n_bins, dtype=float)
        )
        type(profile).hist_x = PropertyMock(
            return_value=np.arange(profile.n_bins, dtype=float)
        )
        # no changeback required, as this is changed on mocked object
        self.static_profile_observation = StaticProfileObservation(
            each_turn_i=1,
            profile=profile,
            folder=callers_relative_path("results/", stacklevel=1),
        )

    def test___init__(self) -> None:
        self.static_profile_observation = StaticProfileObservation(
            each_turn_i=1,
            profile=Mock(StaticProfile),
            folder=callers_relative_path("results/", stacklevel=1),
        )

    def test_from_disk(self) -> None:
        self.static_profile_observation.on_init_simulation(
            simulation=simulation
        )
        self.static_profile_observation.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=100,
        )
        simulation.turn_counter.value = 0
        self.static_profile_observation.update()
        self.static_profile_observation.to_disk()

        self.static_profile_observation.from_disk()

    def test_update(self):
        self.static_profile_observation.on_init_simulation(
            simulation=simulation
        )
        self.static_profile_observation.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=100,
        )
        self.static_profile_observation._section_indices_to_observe = np.array(
            [0]
        )
        self.static_profile_observation.update()
        with self.assertRaisesRegex(
            RuntimeError,
            "already called update in this turn for turn",
        ):
            self.static_profile_observation.update()

        assert len(self.static_profile_observation.hist_y) == 1

    def test_plot_waterfall(self) -> None:
        self.static_profile_observation.on_init_simulation(
            simulation=simulation
        )
        self.static_profile_observation.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=100,
        )
        self.static_profile_observation.update()

        from matplotlib.collections import QuadMesh

        mesh = self.static_profile_observation.plot_waterfall()
        assert isinstance(mesh, QuadMesh)
        np.testing.assert_allclose(
            mesh.get_array().data.ravel(),
            self.static_profile_observation.hist_y.ravel(),
        )
        self.assertEqual(mesh.get_cmap().name, DEFAULT_CMAP)
        plt.close(mesh.axes.figure)


class TestWakeFieldObservation(BLonDTestCase):
    def setUp(self) -> None:
        self.wakefield = Mock(WakeField)
        self.wakefield._profile = Mock(StaticProfile)
        self.wakefield._profile.n_bins = 12
        self.wake_field_observation = WakeFieldObservation(
            each_turn_i=1,
            wakefield=self.wakefield,
            folder=callers_relative_path("results/", stacklevel=1),
        )
        type(self.wakefield).induced_voltage = PropertyMock(
            return_value=np.ones(self.wakefield._profile.n_bins, dtype=float)
        )
        # no changeback required, as this is changed on mocked object

    def test___init__(self) -> None:
        self.wake_field_observation = WakeFieldObservation(
            each_turn_i=1,
            wakefield=Mock(WakeField),
            folder=callers_relative_path("results/", stacklevel=1),
        )

    def test_error_in_aquisition(self) -> None:
        prof = StaticProfile.from_cutoff(0, 1e-9, 3e9)
        wf = WakeField(
            section_index=0,
            profile=prof,
            sources=Mock(Resonators),
            solver=Mock(SingleTurnResonatorConvolutionSolver),
        )
        wf_obs = WakeFieldObservation(
            wakefield=wf,
            folder=callers_relative_path("results/", stacklevel=1),
            each_turn_i=1,
        )

        wf_obs.on_init_simulation(simulation=simulation)
        wf_obs.on_run_simulation(simulation=simulation, beam=beam, n_turns=100)

        orig_save = type(wf).induced_voltage
        type(wf).induced_voltage = PropertyMock(
            side_effect=AttributeError("ind_volt_calc_failed")
        )
        wf_obs.update()

        with self.assertRaises(AttributeError):
            _ = wf.induced_voltage

        type(
            wf
        ).induced_voltage = orig_save  # important, otherwise the type is changed for the entire runtime

    def test_from_disk(self) -> None:
        self.wake_field_observation.on_init_simulation(
            simulation=simulation,
        )
        self.wake_field_observation.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=100,
        )
        self.wake_field_observation.update()
        self.wake_field_observation.to_disk()
        self.wake_field_observation.from_disk()

        assert (
            len(self.wake_field_observation.induced_voltage[0])
            == self.wakefield.induced_voltage.shape[0]
        )
        np.testing.assert_allclose(
            self.wake_field_observation.induced_voltage[0],
            self.wakefield.induced_voltage,
        )


class TestDynamicProfileConstNBinsObservation(BLonDTestCase):
    def setUp(self) -> None:
        self.profile = Mock(DynamicProfileConstNBins)
        self.profile.n_bins = 12
        type(self.profile).hist_y = PropertyMock(
            return_value=np.ones(self.profile.n_bins, dtype=float)
        )
        type(self.profile).hist_x = PropertyMock(
            return_value=np.arange(self.profile.n_bins, dtype=float)
        )
        # no changeback required, as this is changed on mocked object

        self.dynamic_profile_observation = DynamicProfileConstNBinsObservation(
            each_turn_i=1,
            profile=self.profile,
            folder=callers_relative_path("results/", stacklevel=1),
        )

    def test___init__(self) -> None:
        self.dynamic_profile_observation = DynamicProfileConstNBinsObservation(
            each_turn_i=1,
            profile=Mock(DynamicProfileConstNBins),
            folder=callers_relative_path("results/", stacklevel=1),
        )

    def test_from_disk(self) -> None:
        self.dynamic_profile_observation.on_init_simulation(
            simulation=simulation
        )
        self.dynamic_profile_observation.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=100,
        )
        self.dynamic_profile_observation.update()
        self.dynamic_profile_observation.to_disk()

        self.dynamic_profile_observation.from_disk()

        assert len(self.dynamic_profile_observation.hist_y) == 1
        assert len(self.dynamic_profile_observation.hist_x) == 1
        assert (
            len(self.dynamic_profile_observation.hist_y[0])
            == self.profile.n_bins
        )
        assert (
            len(self.dynamic_profile_observation.hist_x[0])
            == self.profile.n_bins
        )
        np.testing.assert_allclose(
            self.profile.hist_y, self.dynamic_profile_observation.hist_y[0]
        )
        np.testing.assert_allclose(
            self.profile.hist_x, self.dynamic_profile_observation.hist_x[0]
        )

    def test_plot_waterfall(self) -> None:
        self.dynamic_profile_observation.on_init_simulation(
            simulation=simulation
        )
        self.dynamic_profile_observation.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=100,
        )
        self.dynamic_profile_observation.update()

        from matplotlib.collections import QuadMesh

        mesh = self.dynamic_profile_observation.plot_waterfall()
        assert isinstance(mesh, QuadMesh)
        np.testing.assert_allclose(
            mesh.get_array().data.ravel(),
            self.dynamic_profile_observation.hist_y.ravel(),
        )
        self.assertEqual(mesh.get_cmap().name, DEFAULT_CMAP)
        plt.close(mesh.axes.figure)


class TestStaticMultiProfileObservation(BLonDTestCase):
    def setUp(self) -> None:
        self.profile = Mock(StaticProfile)
        self.profile.n_bins = 12
        type(self.profile).hist_y = PropertyMock(
            return_value=np.ones(self.profile.n_bins, dtype=float)
        )
        # no changeback required, as this is changed on mocked object
        self.profile.section_index = 0

        self.profile_2 = Mock(StaticProfile)
        self.profile_2.n_bins = 12
        type(self.profile_2).hist_y = PropertyMock(
            return_value=np.ones(self.profile_2.n_bins, dtype=float) * 2
        )
        # no changeback required, as this is changed on mocked object
        self.profile_2.section_index = 1

        self.static_multi_profile_observation = StaticMultiProfileObservation(
            each_turn_i=1,
            profiles=[self.profile, self.profile_2],
            folder=callers_relative_path("results/", stacklevel=1),
        )

    def test___init__(self) -> None:
        self.static_multi_profile_observation = StaticMultiProfileObservation(
            each_turn_i=1,
            profiles=[self.profile, self.profile_2],
            folder=callers_relative_path("results/", stacklevel=1),
        )

    def test_init_sort_profiles_by_section_false(self) -> None:
        obs = StaticMultiProfileObservation(
            each_turn_i=1,
            profiles=[self.profile_2, self.profile],
            folder=callers_relative_path("results/", stacklevel=1),
            sort_profiles_by_section=False,
        )
        self.assertIs(obs._profiles[0], self.profile_2)
        self.assertIs(obs._profiles[1], self.profile)

    def test__error_throwing_wrong_length(self) -> None:
        wrong_profile = deepcopy(self.profile_2)
        wrong_profile.n_bins += 1
        with self.assertRaisesRegex(AssertionError, "n_bins"):
            self.static_multi_profile_observation = (
                StaticMultiProfileObservation(
                    each_turn_i=1,
                    profiles=[self.profile, wrong_profile],
                    folder=callers_relative_path("results/", stacklevel=1),
                )
            )

    def test_on_run_simulation_each_turn_i_2(self) -> None:
        """With ``each_turn_i=2`` every one of the ``n_turns / 2``
        observations must fit into the recorder."""
        obs = StaticMultiProfileObservation(
            each_turn_i=2,
            profiles=[self.profile, self.profile_2],
            folder=callers_relative_path("results/", stacklevel=1),
        )
        obs.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=100,
        )
        for _ in range(50):
            obs._update()
        self.assertEqual(len(obs.hist_y), 50)

    def test_from_disk(self) -> None:
        self.static_multi_profile_observation.on_init_simulation(
            simulation=simulation
        )
        self.static_multi_profile_observation.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=100,
        )
        simulation.turn_counter.value = 0
        self.static_multi_profile_observation.update()

        self.static_multi_profile_observation.to_disk()

        self.static_multi_profile_observation.from_disk()

        np.testing.assert_allclose(
            self.static_multi_profile_observation.hist_y[0][0],
            self.profile.hist_y,
        )
        np.testing.assert_allclose(
            self.static_multi_profile_observation.hist_y[0][1],
            self.profile_2.hist_y,
        )
        assert len(self.static_multi_profile_observation.hist_y) == 1
        assert (
            len(self.static_multi_profile_observation.hist_y[0]) == 2
        )  # two profiles per turn

        simulation.turn_counter.value = 1
        self.static_multi_profile_observation.update()
        assert len(self.static_multi_profile_observation.hist_y) == 2

        # no update if we repeat
        with self.assertRaisesRegex(
            RuntimeError,
            "already called update in this turn for turn",
        ):
            self.static_multi_profile_observation.update()
        assert len(self.static_multi_profile_observation.hist_y) == 2
        np.testing.assert_allclose(
            self.static_multi_profile_observation.hist_y[1][1],
            self.profile_2.hist_y,
        )


class TestSimulationObservation(BLonDTestCase):
    def setUp(self):
        self.obs = SimulationObservation(each_turn_i=2)

    def test___init__(self):
        pass  # done by setup

    def test_on_run(self):
        self.obs.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=100,
        )

    def test_update(self):
        self.obs.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=10,
        )
        self.obs._update()
        self.obs._update()
        self.assertEqual(self.obs.t_revs[0], 123)
        self.assertEqual(len(self.obs.t_revs), 2)  # two updates before

    def test_separatrices(self):
        self.obs.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=10,
        )
        self.obs._update()
        self.assertEqual(self.obs.separatrices.shape, (1, 2, 256))
        np.testing.assert_allclose(self.obs.separatrices[0, 0], dE_sep)
        np.testing.assert_allclose(self.obs.separatrices[0, 1], -dE_sep)

    def test_separatrix_dts(self):
        self.obs.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=10,
        )
        self.obs._update()
        self.assertEqual(self.obs.separatrix_dts.shape, (1, 256))
        np.testing.assert_allclose(
            self.obs.separatrix_dts[0],
            np.linspace(beam.dt_min, beam.dt_max, 256),
        )


class _DerivedForwardOffsetFeedback(Mock):
    """``Mock`` feedback whose ``forward_offset`` is derived, not preset.

    ``IQCavityFeedbackObservation._update`` reads only
    ``feedback.forward_offset``. A stub that stores a precomputed number
    there would make the column-alignment test assert against its own
    arithmetic, so the offset is recomputed from the stub's own
    ``_rf_centers`` / ``_rf_centers_lengths`` exactly as
    ``IQCavityFeedbackBase.forward_offset`` does. A property on the
    class wins over ``Mock.__getattr__``, which only runs when normal
    attribute lookup fails.
    """

    @property
    def forward_offset(self) -> int:
        """
        Number of coarse cells before the forward segment, in [1].

        Returns
        -------
        forward_offset
            Backfill cell count preceding the forward segment.
        """
        return len(self._rf_centers) - self._rf_centers_lengths[-1]


class TestCavityEnvelopeSummary(BLonDTestCase):
    """Five scalars per turn off the coarse envelope of one feedback."""

    def _summary(self, envelope, n_turns=2):
        feedback = Mock()
        feedback.antenna_voltage_coarse_grid = np.asarray(envelope)
        summary = CavityEnvelopeSummary(
            each_turn_i=1, feedback=feedback, section_index=3
        )
        summary.common_filepath = "test"
        summary.on_run_simulation(
            simulation=simulation, beam=beam, n_turns=n_turns
        )
        return summary, feedback

    def test_scalars_of_one_turn(self):
        summary, _ = self._summary([1.0 + 0j, 2.0j, -3.0 + 0j])
        simulation.turn_counter.value = 0
        summary.update()
        self.assertEqual(summary.magnitude_min[0], 1.0)
        self.assertEqual(summary.magnitude_mean[0], 2.0)
        self.assertEqual(summary.magnitude_max[0], 3.0)
        self.assertEqual(summary.magnitude_end[0], 3.0)
        self.assertAlmostEqual(summary.phase_end[0], np.pi, places=12)

    def test_records_once_per_turn_from_the_live_grid(self):
        summary, feedback = self._summary([1.0 + 0j, 1.0 + 0j])
        simulation.turn_counter.value = 0
        summary.update()
        feedback.antenna_voltage_coarse_grid = np.array([2.0 + 0j, 4.0 + 0j])
        simulation.turn_counter.value = 1
        summary.update()
        simulation.turn_counter.value = 0
        np.testing.assert_array_equal(summary.magnitude_max, [1.0, 4.0])
        np.testing.assert_array_equal(summary.magnitude_mean, [1.0, 3.0])
        self.assertEqual(summary.section_index, 3)

    def test_nan_cells_are_ignored(self):
        summary, _ = self._summary([1.0 + 0j, np.nan, 3.0 + 0j])
        simulation.turn_counter.value = 0
        summary.update()
        self.assertEqual(summary.magnitude_min[0], 1.0)
        self.assertEqual(summary.magnitude_max[0], 3.0)


class TestControllerCorrectionSummary(BLonDTestCase):
    """Charge-weighted and window means of the loop's correction arrays."""

    def _summary(self, v_corr, phi_corr, hist_y, beam_label=""):
        feedback = Mock()
        feedback.relative_voltage_correction = np.asarray(v_corr, float)
        feedback.phase_correction = np.asarray(phi_corr, float)
        profile = Mock()
        profile.hist_y = np.asarray(hist_y, float)
        summary = ControllerCorrectionSummary(
            each_turn_i=1,
            feedback=feedback,
            profile=profile,
            section_index=2,
            beam_label=beam_label,
        )
        summary.common_filepath = "test"
        summary.on_run_simulation(simulation=simulation, beam=beam, n_turns=1)
        simulation.turn_counter.value = 0
        summary.update()
        return summary

    def test_bunch_mean_is_charge_weighted_and_window_mean_is_not(self):
        summary = self._summary(
            v_corr=[1.0, 1.1, 1.3, np.nan],
            phi_corr=[0.0, 0.1, 0.3, 0.4],
            hist_y=[0.0, 1.0, 3.0, 0.0],
        )
        # Charge sits in bins 1 and 2 with weights 1 and 3.
        self.assertAlmostEqual(summary.v_corr_bunch[0], 1.25, places=12)
        self.assertAlmostEqual(summary.phi_corr_bunch[0], 0.25, places=12)
        # The window mean counts every finite bin equally.
        self.assertAlmostEqual(
            summary.v_corr_window[0], (1.0 + 1.1 + 1.3) / 3, places=12
        )
        self.assertAlmostEqual(summary.phi_corr_window[0], 0.2, places=12)
        # Peak to peak over the occupied bins only.
        self.assertAlmostEqual(summary.v_corr_spread[0], 0.2, places=12)
        self.assertAlmostEqual(summary.phi_corr_spread[0], 0.2, places=12)

    def test_empty_window_gives_nan_bunch_values_but_a_window_mean(self):
        summary = self._summary(
            v_corr=[1.0, 1.2], phi_corr=[0.0, 0.2], hist_y=[0.0, 0.0]
        )
        self.assertTrue(np.isnan(summary.v_corr_bunch[0]))
        self.assertTrue(np.isnan(summary.v_corr_spread[0]))
        self.assertAlmostEqual(summary.v_corr_window[0], 1.1, places=12)

    def test_beam_label_keeps_recorder_files_apart(self):
        plain = self._summary([1.0], [0.0], [1.0])
        labelled = self._summary([1.0], [0.0], [1.0], beam_label="co")
        self.assertNotEqual(
            plain._v_corr_bunch.filepath, labelled._v_corr_bunch.filepath
        )
        self.assertIn("_co_", labelled._v_corr_bunch.filepath)


class TestIQCavityFeedbackObservation(BLonDTestCase):
    def test_coarse_recorder_filepaths_are_pairwise_distinct(self):
        # Regression: _v_ant_coarse, _i_beam_coarse and _i_gen_coarse were
        # all constructed with the "_v_ant_coarse" suffix, so the three
        # recorders silently overwrote each other's file on disk.
        feedback = Mock()
        feedback.profile.n_bins = 16
        feedback.harmonic = 8.0
        feedback.n_rf_periods_per_coarse_grid = 1
        feedback.n_rf_stations_in_ring = 1

        sim = Mock(Simulation)
        sim.ring.elements.get_elements.return_value = [Mock()]

        observation = IQCavityFeedbackObservation(
            each_turn_i=1, feedback=feedback
        )
        observation.on_run_simulation(simulation=sim, beam=Mock(), n_turns=4)

        filepaths = [
            observation._v_ant_coarse.filepath,
            observation._i_beam_coarse.filepath,
            observation._i_gen_coarse.filepath,
        ]
        self.assertEqual(len(set(filepaths)), len(filepaths), filepaths)

    def test_coarse_width_uses_the_feedbacks_station_count(self):
        """The overshoot divisor comes from the feedback, not a ring lookup.

        The coarse buffer is one turn plus one section of overshoot, so the
        divisor is the number of RF stations in the ring. Re-deriving it here
        by filtering for ``SingleHarmonicRFStation`` divided by zero on a ring
        whose stations are all ``MultiHarmonicRFStation`` (the two are
        siblings, not parent and child) -- a supported configuration, since a
        feedback may regulate one harmonic slot of a multi-harmonic station.
        The feedback already counts stations against ``RFStationBaseClass``,
        so the observation asks it instead of guessing.
        """
        feedback = Mock()
        feedback.profile.n_bins = 16
        feedback.harmonic = 8.0
        feedback.n_rf_periods_per_coarse_grid = 1
        feedback.n_rf_stations_in_ring = 2

        sim = Mock(Simulation)
        # A ring whose RF stations are all multi-harmonic: the old
        # SingleHarmonicRFStation filter yields an empty list here.
        sim.ring.elements.get_elements.return_value = []

        observation = IQCavityFeedbackObservation(
            each_turn_i=1, feedback=feedback
        )
        observation.on_run_simulation(simulation=sim, beam=Mock(), n_turns=4)

        # Analytic one-turn-plus-overshoot estimate with the feedback's
        # station count (1 + 1/2), plus the safety margin of one cell per
        # possible segment (n_stations + 1 segments).
        self.assertEqual(
            observation.len_coarse_max,
            int(np.ceil(1.5 * 8.0)) + 2 + 1,
        )

    def test_len_coarse_max_is_readable_but_not_assignable(self):
        """The allocation width is a read-only view on private storage.

        Every coarse recorder shape and the overflow guard are built from
        it in ``on_run_simulation``; a later write would silently
        disagree with the buffers already allocated. The documented read
        surface stays, backed by ``_len_coarse_max``.
        """
        feedback = self._feedback_stub(rf_centers_lengths=(8, 4))
        observation = self._observation_for(feedback)

        self.assertEqual(
            observation.len_coarse_max, observation._len_coarse_max
        )
        with self.assertRaises(AttributeError):
            observation.len_coarse_max = 999

    def test_len_coarse_max_is_none_before_run_simulation(self):
        """Before allocation the width reads like its sibling attributes.

        ``on_run_simulation`` derives it; until then it must read as
        ``None``, the way every recorder attribute initialised in
        ``__init__`` does, rather than raising an ``AttributeError`` that
        leaks the private storage name.
        """
        observation = IQCavityFeedbackObservation(
            each_turn_i=1,
            feedback=self._feedback_stub(rf_centers_lengths=(8, 4)),
        )

        self.assertIsNone(observation.len_coarse_max)

    @staticmethod
    def _feedback_stub(
        rf_centers_lengths: tuple[int, ...],
        harmonic: float = 8.0,
        n_stations: int = 1,
        i_beam_forward: np.ndarray | None = None,
        v_ant: np.ndarray | None = None,
    ) -> _DerivedForwardOffsetFeedback:
        """Stub feedback exposing exactly what ``_update`` consumes."""
        n_bins = 4
        total = int(sum(rf_centers_lengths))
        # Not a bare Mock: `forward_offset` must be derived from the two
        # flat arrays below, the way the real property derives it.
        feedback = _DerivedForwardOffsetFeedback()
        feedback.profile.n_bins = n_bins
        feedback.harmonic = harmonic
        feedback.n_rf_periods_per_coarse_grid = 1
        feedback.n_rf_stations_in_ring = n_stations
        feedback._rf_centers = np.zeros(total)
        feedback._rf_centers_lengths = np.asarray(
            rf_centers_lengths, dtype=int
        )
        if v_ant is None:
            v_ant = np.ones(total, dtype=complex)
        feedback.antenna_voltage_coarse_grid = v_ant
        feedback.generator_current_coarse_grid = np.ones(total, dtype=complex)
        if i_beam_forward is None:
            i_beam_forward = np.zeros(
                int(rf_centers_lengths[-1]), dtype=complex
            )
        feedback.beam_current_forward_coarse_grid = i_beam_forward
        feedback.antenna_voltage_fine_grid = np.zeros(n_bins, dtype=complex)
        feedback.beam_current_fine_grid = np.zeros(n_bins, dtype=complex)
        feedback.generator_current_fine_grid = np.zeros(n_bins, dtype=complex)
        feedback.relative_voltage_correction = np.zeros(n_bins)
        feedback.phase_correction = np.zeros(n_bins)
        gap = feedback._parent_rf_station.calc_gap_voltage_with_feedbacks
        gap.return_value = np.zeros(n_bins)
        return feedback

    @staticmethod
    def _observation_for(feedback: Mock) -> IQCavityFeedbackObservation:
        sim = Mock(Simulation)
        sim.turn_counter = DynamicParameter(None)
        sim.turn_counter.value = 3
        observation = IQCavityFeedbackObservation(
            each_turn_i=1, feedback=feedback
        )
        hold_strongly(observation, "_simulation")  # nothing else owns it
        observation.on_run_simulation(simulation=sim, beam=Mock(), n_turns=4)
        return observation

    def test_grid_slightly_beyond_analytic_prediction_is_recorded(self):
        """A grid one cell over the analytic prediction must not crash.

        The per-turn coarse grid is produced by ``np.arange`` walks; each
        of the (up to ``n_stations + 1``) segments can yield one cell more
        than the analytic ``(1 + 1/n_stations) * harmonic / n_periods``
        prediction (measured: 51801 cells vs 51800 predicted, 2 sections,
        sub-stepping, station at the section end). The allocation must
        carry a per-segment margin instead of crashing with a raw numpy
        shape error mid-run.
        """
        # harmonic=8, 1 station: analytic prediction = ceil(2 * 8) = 16,
        # actual grid 17 cells -- inside the +-1-per-segment margin.
        feedback = self._feedback_stub(rf_centers_lengths=(13, 4))
        observation = self._observation_for(feedback)
        observation._update()  # must not raise
        row = observation.v_ant_coarse[0]
        self.assertEqual(int(np.count_nonzero(~np.isnan(row))), 17)

    def test_overflowing_grid_raises_descriptive_error(self):
        """A grid beyond allocation + margin raises a descriptive error.

        Not a raw numpy broadcast ``ValueError``: the message names the
        observable, the turn, and the actual vs allocated lengths.
        """
        # harmonic=8, 1 station: allocation is prediction (16) + margin;
        # 40 cells overflow any justified margin.
        feedback = self._feedback_stub(rf_centers_lengths=(36, 4))
        observation = self._observation_for(feedback)
        with self.assertRaisesRegex(
            RuntimeError,
            r"IQCavityFeedbackObservation.*turn 3.*40.*"
            rf"{observation.len_coarse_max}",
        ):
            observation._update()

    def test_overflow_error_names_the_attribute_to_widen(self):
        """The remedy in the message points at a real attribute.

        The error tells the maintainer to increase the margin added to
        an attribute of ``on_run_simulation``; naming the public
        read-only property instead of the private storage that method
        assigns makes the instruction unfollowable.
        """
        feedback = self._feedback_stub(rf_centers_lengths=(36, 4))
        observation = self._observation_for(feedback)
        with self.assertRaises(RuntimeError) as caught:
            observation._update()

        self.assertIn("`_len_coarse_max`", str(caught.exception))
        self.assertTrue(hasattr(observation, "_len_coarse_max"))

    def test_beam_current_columns_align_with_voltage_columns(self):
        """``i_beam_coarse`` columns mean the same cell as ``v_ant_coarse``.

        ``beam_current_forward_coarse_grid`` is forward-segment-local while
        the voltage/current spans the whole per-turn grid; the recorder
        must translate by the feedback's ``forward_offset`` like every
        physics consumer does.
        """
        i_beam = np.array([0.0, 5.0, 0.0, 0.0], dtype=complex)
        v_ant = np.ones(12, dtype=complex)
        v_ant[9] = 0.5  # sag where the bunch sits: global column 9
        feedback = self._feedback_stub(
            rf_centers_lengths=(8, 4), i_beam_forward=i_beam, v_ant=v_ant
        )
        observation = self._observation_for(feedback)
        observation._update()
        i_row = observation.i_beam_coarse[0]
        v_row = observation.v_ant_coarse[0]
        # Columns outside the forward segment [8, 12) are masked.
        self.assertTrue(np.all(np.isnan(i_row[:8])))
        # The bunch cell lands in the same column in both matrices.
        self.assertEqual(int(np.nanargmax(np.abs(i_row))), 9)
        self.assertEqual(int(np.nanargmin(np.abs(v_row))), 9)


class TestIQCavityFeedbackObservationTracked(BLonDTestCase):
    """Coarse-recorder column alignment in a real tracked simulation."""

    def test_beam_and_voltage_columns_align_in_multi_section_run(self):
        """The recorded bunch column matches the voltage-sag column.

        Drives the real ``IQCavityFeedbackObservation._update`` path: a
        matched bunch with strong beam loading is tracked through a
        two-section ring with PI-regulated feedbacks, observing station 0
        (whose per-turn grid starts with a reverse segment, so the
        forward offset is non-zero).
        """
        from blond import ConstantMagneticCycle, mu_plus
        from blond.cycles.magnetic_cycle import (
            MagneticCyclePerTurnAllRFStations,
        )
        from blond.physics.feedbacks.cavity_feedback import (
            IQCavityFeedbackCoarseGrid,
        )
        from blond.physics.feedbacks.generator_current_controller import (
            GeneratorCurrentPIController,
        )

        n_sections = 2
        n_turns = 4
        energy = 4.0e9
        delta_e_turn = 20.0e6
        harmonic = 512
        circumference = 5990.0
        alpha_p = 10.395e-4
        r_over_q = 518.0
        q_l = 1.29e6
        v_design = 30.0e6
        intensity = 5.0e13
        i_gen_bias = v_design / (2.0 * r_over_q * q_l)
        gain_p = 0.1 / (r_over_q * 2.0 * np.pi)

        cycle_probe = ConstantMagneticCycle(
            reference_particle=mu_plus,
            value=energy,
            in_unit="total energy",
        )
        t_rev = cycle_probe.get_t_rev_init(
            circumference, particle_type=mu_plus
        )
        t_rf = t_rev / harmonic

        ring = Ring(circumference=circumference, check_section_indices=False)
        half_drift = circumference / n_sections / 2
        feedbacks = []
        elements = []
        for section_index in range(n_sections):
            profile = StaticProfile.from_rad(
                np.pi * 1.5,
                np.pi * 4.5,
                128,
                t_rf,
                section_index=section_index,
            )
            controller = GeneratorCurrentPIController(
                gain_proportional=gain_p,
                gain_integral=gain_p / (30.0 * t_rf),
                generator_current_bias=i_gen_bias + 0.0j,
                n_delay=2,
            )
            feedback = IQCavityFeedbackCoarseGrid(
                profile=profile,
                R_over_Q=r_over_q,
                Q_L=q_l,
                generator_current_bias=i_gen_bias + 0.0j,
                n_cavities=1,
                initial_voltage=v_design,
                n_rf_periods_per_coarse_grid=1,
                delta_omega_cavity_resonance=0.0,
                controller=controller,
                voltage_setpoint=v_design + 0.0j,
            )
            station = SingleHarmonicRFStation(
                voltage=v_design,
                phi_rf=0.0,
                harmonic=harmonic,
                cavity_feedback=feedback,
                section_index=section_index,
            )
            feedbacks.append(feedback)
            elements += [
                DriftSimple(
                    orbit_length=half_drift,
                    momentum_compaction_factor=alpha_p,
                    section_index=section_index,
                ),
                station,
                DriftSimple(
                    orbit_length=half_drift,
                    momentum_compaction_factor=alpha_p,
                    section_index=section_index,
                ),
            ]
        ring.add_elements(elements, reorder=False)

        delta_e_section = delta_e_turn / n_sections
        values = (
            energy + delta_e_section * np.arange(1, n_sections * n_turns + 1)
        ).reshape(n_sections, n_turns, order="F")
        cycle = MagneticCyclePerTurnAllRFStations(
            reference_particle=mu_plus,
            value_init=energy,
            values_after_rf_station_per_turn=values,
            in_unit="total energy",
        )
        sim = Simulation(ring=ring, magnetic_cycle=cycle)

        tracked_beam = Beam(intensity=intensity, particle_type=mu_plus)
        tracked_beam.reference.total_energy = energy
        sim.prepare_beam(
            beam=tracked_beam,
            preparation_routine=BiGaussian(
                n_macroparticles=3000,
                sigma_dt=0.06 * t_rf,
                sigma_dE=None,
                seed=7,
                reinsertion=True,
            ),
        )
        # Shift the bunch one RF period into the profile window (the
        # window starts at 0.75 t_rf; the matched bunch sits around 0).
        tracked_beam._dt.array_local += t_rf

        observation = IQCavityFeedbackObservation(
            each_turn_i=1, feedback=feedbacks[0]
        )
        sim.run_simulation(
            (tracked_beam,),
            n_turns=n_turns,
            observe=(observation,),
            show_progressbar=False,
        )

        i_row = observation.i_beam_coarse[-1]
        v_row = observation.v_ant_coarse[-1]
        valid_i = np.flatnonzero(~np.isnan(i_row))
        valid_v = np.flatnonzero(~np.isnan(v_row))
        n_grid = len(valid_v)

        # The forward segment is the LAST rf_centers_lengths[-1] cells of
        # the per-turn grid: the beam-current columns must be a contiguous
        # block ending at the last grid column, NOT starting at column 0.
        self.assertTrue(np.all(np.diff(valid_i) == 1))
        self.assertEqual(int(valid_i[-1]), n_grid - 1)
        self.assertGreater(int(valid_i[0]), 0)

        # F2 argmax relation: the bunch's beam-current column and the
        # beam-loading sag of the antenna voltage name the same cell.
        beam_col = int(np.nanargmax(np.abs(i_row)))
        sag_col = int(np.nanargmin(np.abs(v_row)))
        self.assertLessEqual(abs(beam_col - sag_col), 2)


class TestDriftObservation(BLonDTestCase):
    def setUp(self):
        drift = Mock(DriftSimple)
        drift._last_eta_0 = 222
        self.obs = DriftObservation(each_turn_i=2, drift=drift)

    def test___init__(self):
        pass  # done by setup

    def test_on_run(self):
        self.obs.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=100,
        )

    def test_update(self):
        self.obs.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=10,
        )
        self.obs._update()
        self.obs._update()
        self.assertEqual(self.obs.eta_0s[0], 222)
        self.assertEqual(len(self.obs.eta_0s), 2)  # two updates before

    def test_update_drift_exact(self):
        """``DriftExact`` is a ``DriftSimple``; observing it after a track
        must record its ``eta_0``."""
        drift = DriftExact.headless(
            orbit_length=100,
            section_index=0,
            momentum_compaction_factor=1e-3,
            higher_order_alpha=None,
            turn_counter=DynamicParameter(0),
        )
        probe_beam = ProbeBeam(
            dE=np.array([1e6, -1e6]),
            dt=np.array([1e-9, -1e-9]),
            reference_total_energy=1e10,
            reference_time=0,
            particle_type=proton,
        )
        drift.track(probe_beam)
        obs = DriftObservation(each_turn_i=1, drift=drift)
        obs.on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=1,
        )
        obs._update()
        self.assertEqual(obs.eta_0s[0], drift._last_eta_0)


if __name__ == "__main__":
    unittest.main()


class TestFullTurnCavityObservation(BLonDTestCase):
    """Whole-turn recording of a cavity feedback, both passages.

    ``IQCavityFeedbackObservation`` records once per turn, at the end, so
    it keeps only the coarse grid standing at that moment -- the interval
    between the two counter-rotating passages, which is not a full turn.
    This observation records at every passage of both beams, so the union
    of the two records is the whole revolution.
    """

    N_BINS = 8
    HARMONIC = 8.0
    N_STATIONS = 1

    def _feedback_stub(self, rf_centers_lengths=(13, 4), n_bins=None):
        """Mock feedback exposing everything the observation reads.

        Parameters
        ----------
        rf_centers_lengths
            Cells per coarse-grid segment; the last is the forward one.
        n_bins
            Fine-grid bin count.

        Returns
        -------
        feedback
            The configured stub.
        """
        n_bins = self.N_BINS if n_bins is None else n_bins
        total = int(sum(rf_centers_lengths))
        feedback = _DerivedForwardOffsetFeedback()
        feedback.profile.n_bins = n_bins
        feedback.harmonic = self.HARMONIC
        feedback.n_rf_periods_per_coarse_grid = 1
        feedback.n_rf_stations_in_ring = self.N_STATIONS
        feedback.omega_rf_design = 2.0 * np.pi
        feedback._rf_centers = np.zeros(total)
        feedback._rf_centers_lengths = np.asarray(
            rf_centers_lengths, dtype=int
        )
        feedback.antenna_voltage_coarse_grid = np.arange(total, dtype=complex)
        feedback.generator_current_coarse_grid = np.ones(total, dtype=complex)
        feedback.beam_current_forward_coarse_grid = np.full(
            int(rf_centers_lengths[-1]), 7.0, dtype=complex
        )
        feedback.reflected_current.return_value = np.full(
            total, 3.0, dtype=complex
        )
        feedback.antenna_voltage_fine_grid = np.zeros(n_bins, dtype=complex)
        feedback.beam_current_fine_grid = np.zeros(n_bins, dtype=complex)
        feedback.generator_current_fine_grid = np.zeros(n_bins, dtype=complex)
        feedback.relative_voltage_correction = np.zeros(n_bins)
        feedback.phase_correction = np.zeros(n_bins)
        return feedback

    @staticmethod
    def _beams(time_co, time_counter):
        """Two beams whose reference clocks read the given times.

        Parameters
        ----------
        time_co
            Arrival time of the co-rotating beam, in [s].
        time_counter
            Arrival time of the counter-rotating beam, in [s].

        Returns
        -------
        beams
            ``(co_rotating, counter_rotating)``.
        """
        co, counter = Mock(), Mock()
        co.reference.time = time_co
        counter.reference.time = time_counter
        return (co, counter)

    def _observation_for(self, feedback, beams):
        """Late-initialised observation, driven by hand.

        Parameters
        ----------
        feedback
            The stub feedback to watch.
        beams
            ``(co_rotating, counter_rotating)``.

        Returns
        -------
        observation
            The observation, after ``on_run_simulation``.
        """
        sim = Mock(Simulation)
        sim.turn_counter = DynamicParameter(None)
        sim.turn_counter.value = 3
        sim.ring.elements.get_elements.return_value = [Mock()]
        observation = FullTurnCavityObservation(
            each_turn_i=1, feedback=feedback, beams=beams
        )
        observation.on_run_simulation(simulation=sim, beam=beams[0], n_turns=4)
        return observation

    def test_both_passages_are_recorded_separately(self):
        """The parent takes one slot, ``counter_arm`` the other."""
        feedback = self._feedback_stub()
        observation = self._observation_for(feedback, self._beams(1.0, 2.0))

        observation._update()
        observation.counter_arm._update()

        co_row, counter_row = observation.antenna_voltage_coarse
        self.assertEqual(co_row.shape[0], 1)
        self.assertEqual(counter_row.shape[0], 1)
        self.assertEqual(observation.arrival_time[0][0], 1.0)
        self.assertEqual(observation.arrival_time[1][0], 2.0)

    def test_the_arm_owns_no_storage(self):
        """The arm forwards to the parent instead of recording itself.

        One instance cannot serve both beams: ``add_observable`` keys on
        ``id(beam)`` and ``update`` refuses a second call within a turn.
        """
        feedback = self._feedback_stub()
        observation = self._observation_for(feedback, self._beams(1.0, 2.0))
        self.assertFalse(hasattr(observation.counter_arm, "_v_ant_coarse"))

    def test_beam_current_columns_align_with_the_whole_grid(self):
        """``I_beam`` is shifted by the forward offset, not left-packed.

        It exists only on the forward segment; writing it at column zero
        would make column ``k`` mean a different cell in that matrix than
        in the antenna-voltage one.
        """
        feedback = self._feedback_stub(rf_centers_lengths=(13, 4))
        observation = self._observation_for(feedback, self._beams(1.0, 2.0))
        observation._update()

        row = observation.beam_current_coarse[0][0]
        self.assertTrue(np.all(np.isnan(row[:13])))
        np.testing.assert_array_equal(
            row[13:17], np.full(4, 7.0, dtype=complex)
        )

    def test_cell_times_make_the_two_passages_abut(self):
        """The union of a turn's two records tiles the revolution.

        Cell ``k`` sits at ``arrival + (k - forward_offset) * dt_cell``,
        so the arrival lands on the first forward cell of each record --
        which is what lets the two passages be concatenated on one axis.
        """
        feedback = self._feedback_stub(rf_centers_lengths=(13, 4))
        observation = self._observation_for(feedback, self._beams(1.0, 2.0))
        observation._update()
        observation.counter_arm._update()

        co_times = observation.cell_times(0, 0)
        counter_times = observation.cell_times(1, 0)
        finite_co = co_times[np.isfinite(co_times)]
        finite_counter = counter_times[np.isfinite(counter_times)]
        self.assertAlmostEqual(float(finite_co[13]), 1.0)
        self.assertAlmostEqual(float(finite_counter[13]), 2.0)
        self.assertAlmostEqual(float(np.diff(finite_co)[0]), 1.0)

    def test_recorder_filepaths_are_pairwise_distinct(self):
        """Two passages times eleven quantities are distinct files.

        The sibling observation once built three recorders with the same
        suffix, so they silently overwrote each other on disk; doubling
        the recorders doubles the opportunity.
        """
        feedback = self._feedback_stub()
        observation = self._observation_for(feedback, self._beams(1.0, 2.0))
        paths = [
            recorder.filepath
            for group in (
                observation._v_ant_coarse,
                observation._i_gen_coarse,
                observation._i_beam_coarse,
                observation._i_refl_coarse,
                observation._v_ant_fine,
                observation._i_gen_fine,
                observation._i_beam_fine,
                observation._v_corr,
                observation._phi_corr,
                observation._arrival_time,
                observation._forward_offset,
            )
            for recorder in group
        ]
        self.assertEqual(len(set(paths)), len(paths))

    def test_overflowing_grid_raises_descriptive_error(self):
        """A grid beyond allocation names the widths, not a shape error."""
        feedback = self._feedback_stub(rf_centers_lengths=(36, 4))
        observation = self._observation_for(feedback, self._beams(1.0, 2.0))
        with self.assertRaisesRegex(RuntimeError, r"40.*columns"):
            observation._update()

    def test_saves_renames_and_loads_every_recorder(self):
        """The recorders held in per-passage lists reach the disk and back.

        ``Simulation.save_results`` and ``load_results`` go through
        ``get_recorders``, ``rename``, ``to_disk`` and ``from_disk``; the
        two passages' recorders live in lists, which those used to skip,
        so the whole observation was silently dropped.
        """
        with tempfile.TemporaryDirectory() as folder:
            feedback = self._feedback_stub()
            observation = self._observation_for(
                feedback, self._beams(1.0, 2.0)
            )
            observation._update()
            observation.counter_arm._update()

            # 2 passages x 11 quantities.
            self.assertEqual(len(observation.get_recorders()), 22)

            target = os.path.join(folder, "run").replace("\\", "/")
            observation.rename(target)
            for _name, recorder in observation.get_recorders():
                self.assertTrue(recorder.filepath.startswith(target))
            observation.to_disk()

            reloaded = self._observation_for(feedback, self._beams(5.0, 6.0))
            reloaded.rename(target)
            reloaded.from_disk()
            self.assertEqual(reloaded.arrival_time[0][0], 1.0)
            self.assertEqual(reloaded.arrival_time[1][0], 2.0)
            np.testing.assert_array_equal(
                reloaded.antenna_voltage_coarse[0],
                observation.antenna_voltage_coarse[0],
            )
