import os
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from blond import Cupy64Bit, Numpy64Bit, backend, copy_to_cpu
from blond.core.backends.mpi_distributed.callables import (
    bucket_slot_table,
    global_sum_array,
    phase_space_statistics,
    phase_space_statistics_per_bucket,
    rms_emittance,
)
from blond.core.backends.mpi_distributed.distributed_array import (
    DistributedArray,
    scatter_from_root,
)
from blond.core.backends.mpi_distributed.helpers import mpi_is_distributed
from blond.testing.backend_testing import BLonDTestCase, skip_if_no_cupy

is_distributed = mpi_is_distributed()
not_distributed = not is_distributed


def _mpi_library_reports_cuda_support() -> bool:
    """
    Ask the loaded MPI library whether it is CUDA-aware.

    mpi4py does not wrap this query, so it is called via ctypes. Only
    Open MPI provides `MPIX_Query_cuda_support`; with any other MPI
    library the answer is False, and the CUDA-aware tests skip.
    """
    import ctypes

    try:
        query = getattr(ctypes.CDLL(None), "MPIX_Query_cuda_support", None)
    except (OSError, TypeError):  # e.g. Windows has no `CDLL(None)`
        return False
    return query is not None and query() == 1


class TestCallables(BLonDTestCase):
    @unittest.skipIf(is_distributed, "Runs only without `mpirun`")
    def test_rms_wo_mpi(self):
        dt = DistributedArray(
            backend.random.normal(loc=0, scale=1, size=512).astype(
                backend.float
            )
        )
        dE = DistributedArray(
            backend.random.normal(loc=0, scale=1, size=512).astype(
                backend.float
            )
        )
        mean_dt = np.mean(copy_to_cpu(dt.array_local), dtype=float)
        mean_dE = np.mean(copy_to_cpu(dE.array_local), dtype=float)
        centered_dt = copy_to_cpu(dt.array_local) - mean_dt
        centered_dE = copy_to_cpu(dE.array_local) - mean_dE
        rms_expected = float(
            np.sqrt(
                np.average(centered_dt**2) * np.average(centered_dE**2)
                - (np.average(centered_dt * centered_dE)) ** 2
            )
        )
        rms = rms_emittance(dt=dt, dE=dE)
        self.assertAlmostEqual(rms_expected, rms, places=6)

    @pytest.mark.mpi
    @unittest.skipIf(not_distributed, "Runs only with `mpirun`")
    def test_rms_mpi(self):
        rng = np.random.default_rng(0)
        dt = DistributedArray(rng.normal(loc=0, scale=1, size=512))
        dE = DistributedArray(rng.normal(loc=0, scale=1, size=512))
        mean_dt = np.mean(dt.array_local)
        mean_dE = np.mean(dE.array_local)
        centered_dt = dt.array_local - mean_dt
        centered_dE = dE.array_local - mean_dE
        rms_expected = np.sqrt(
            np.average(centered_dt**2) * np.average(centered_dE**2)
            - (np.average(centered_dt * centered_dE)) ** 2
        )
        dt = DistributedArray(scatter_from_root(dt.array_local))
        dE = DistributedArray(scatter_from_root(dE.array_local))
        self.assertLess(dt.local_size, 512)
        rms = rms_emittance(dt=dt, dE=dE)
        self.assertAlmostEqual(rms_expected, rms)

    @pytest.mark.mpi
    @unittest.skipIf(not_distributed, "Runs only with `mpirun`")
    def test_rms_mpi_cuda(self):
        try:
            import cupy as cp
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        backend.change_backend(Cupy64Bit)
        self.addCleanup(backend.change_backend, Numpy64Bit)

        cp.random.seed(0)
        dt = DistributedArray(cp.random.normal(loc=0, scale=1, size=512))
        dE = DistributedArray(cp.random.normal(loc=0, scale=1, size=512))
        mean_dt = cp.mean(dt.array_local)
        mean_dE = cp.mean(dE.array_local)
        centered_dt = dt.array_local - mean_dt
        centered_dE = dE.array_local - mean_dE
        rms_expected = cp.sqrt(
            cp.average(centered_dt**2) * cp.average(centered_dE**2)
            - (cp.average(centered_dt * centered_dE)) ** 2
        )
        dt = DistributedArray(scatter_from_root(dt.array_local))
        dE = DistributedArray(scatter_from_root(dE.array_local))
        self.assertLess(dt.local_size, 512)
        rms = rms_emittance(dt=dt, dE=dE)
        self.assertAlmostEqual(float(copy_to_cpu(rms_expected)), rms)


def _two_pass_rms_emittance(dt: np.ndarray, dE: np.ndarray) -> float:
    """Reference RMS emittance from the centred covariance matrix."""
    covariance = np.cov(dt, dE, bias=True)
    return float(np.sqrt(max(np.linalg.det(covariance), 0.0)))


class _RmsEmittanceCancellationCases:
    """Inputs where one-pass second moments lose all significant digits.

    Shared by the MPI and non-MPI test classes below, so the same cases
    run whether or not the arrays are scattered.
    """

    def _rms_emittance_of(self, dt: np.ndarray, dE: np.ndarray) -> float:
        dt_distributed = DistributedArray(
            scatter_from_root(backend.array(dt, dtype=backend.float))
        )
        dE_distributed = DistributedArray(
            scatter_from_root(backend.array(dE, dtype=backend.float))
        )
        return rms_emittance(dt=dt_distributed, dE=dE_distributed)

    def test_rms_emittance_large_dt_offset(self):
        # A 1 ms offset on a 0.3 ns bunch: sum(dt**2)/n and mean(dt)**2
        # agree to ~13 digits and their difference is mostly rounding.
        rng = np.random.default_rng(7)
        n_macroparticles = 100_000
        dt = 1e-3 + rng.normal(scale=0.3e-9, size=n_macroparticles)
        dE = rng.normal(scale=5e8, size=n_macroparticles)
        expected = _two_pass_rms_emittance(dt, dE)
        rms = self._rms_emittance_of(dt, dE)
        self.assertAlmostEqual(rms, expected, delta=1e-8 * expected)

    def test_rms_emittance_zero_for_correlated_beam(self):
        # Perfectly correlated dt/dE span zero phase-space area. The
        # one-pass determinant rounds negative here and gives NaN.
        dt_centred = np.linspace(-1e-9, 1e-9, 1001)
        dt = dt_centred + 1e-6
        dE = 2e17 * dt_centred + 1e6
        rms = self._rms_emittance_of(dt, dE)
        scale = float(np.std(dt) * np.std(dE))
        self.assertFalse(np.isnan(rms))
        self.assertAlmostEqual(rms, 0.0, delta=1e-6 * scale)


class TestRmsEmittanceCancellationWithoutMPI(
    _RmsEmittanceCancellationCases, BLonDTestCase
):
    def setUp(self):
        if is_distributed:
            self.skipTest("Runs only without `mpirun`")


@pytest.mark.mpi
class TestRmsEmittanceCancellationMPI(
    _RmsEmittanceCancellationCases, BLonDTestCase
):
    def setUp(self):
        if not_distributed:
            self.skipTest("Runs only with `mpirun`")


class TestRmsEmittanceRounding(BLonDTestCase):
    def test_zero_emittance_beam_is_not_nan(self):
        import warnings

        dt_host = np.linspace(1e-9, 2e-9, 1001)
        for slope in np.linspace(0.5, 10, 96):
            for offset in (0.0, 1e6):
                dt = DistributedArray(
                    backend.array(dt_host, dtype=backend.float)
                )
                dE = DistributedArray(
                    backend.array(
                        slope * dt_host + offset, dtype=backend.float
                    )
                )
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    emittance = rms_emittance(dt, dE)

                self.assertFalse(np.isnan(emittance), (slope, offset))
                self.assertGreaterEqual(emittance, 0.0)
                self.assertEqual(
                    [
                        w
                        for w in caught
                        if issubclass(w.category, RuntimeWarning)
                    ],
                    [],
                )


def _reference_statistics(dt: np.ndarray, dE: np.ndarray) -> tuple:
    """Particle count, means, RMS sizes and emittance from NumPy."""
    return (
        len(dt),
        np.mean(dt),
        np.mean(dE),
        np.std(dt),
        np.std(dE),
        _two_pass_rms_emittance(dt, dE),
    )


def _bunch(n: int, dt_mean: float, seed: int = 7):
    """Correlated bunch of 0.3 ns and 500 MeV RMS size, as host arrays."""
    rng = np.random.default_rng(seed)
    dt_centred = rng.normal(scale=0.3e-9, size=n)
    dE = 1e7 + rng.normal(scale=4e8, size=n) + 1e18 * dt_centred
    return dt_mean + dt_centred, dE


def _distributed(*arrays):
    return [
        DistributedArray(
            scatter_from_root(backend.array(array, dtype=backend.float))
        )
        for array in arrays
    ]


class _PhaseSpaceStatisticsCases:
    """Shared by the MPI and non-MPI test classes below."""

    def test_matches_numpy_at_any_time_offset(self):
        """1 ns, 1 us and 1 ms from dt = 0 are equally accurate."""
        for dt_mean in (0.0, 1e-9, 1e-6, 1e-3):
            dt, dE = _bunch(50_000, dt_mean)
            statistics = phase_space_statistics(*_distributed(dt, dE))
            # dt itself is only resolved to eps * dt_mean
            rtol = 1e-10 + 10 * np.finfo(float).eps * dt_mean / 0.3e-9
            np.testing.assert_allclose(
                statistics,
                _reference_statistics(dt, dE),
                rtol=rtol,
                atol=1e-10 * 0.3e-9 if dt_mean == 0.0 else 0.0,
                err_msg=f"{dt_mean=}",
            )

    def test_far_first_particle_does_not_cost_digits(self):
        """The sums must not be taken relative to a stray particle."""
        dt, dE = _bunch(50_000, 1e-3)
        dt[0], dE[0] = 0.0, 1e12
        # huge, so it dominates; compare with the same beam reordered
        expected = _reference_statistics(dt[::-1], dE[::-1])
        statistics = phase_space_statistics(*_distributed(dt, dE))
        np.testing.assert_allclose(statistics, expected, rtol=1e-9)

    def test_far_first_particle_with_a_tight_energy_spread(self):
        """1e5 RMS sizes away from the bunch, which sits at 1 GeV."""
        dt, _ = _bunch(50_000, 1e-6)
        rng = np.random.default_rng(2)
        dE = 1e9 + rng.normal(scale=1.0, size=dt.size)
        dE[0] = 1e9 + 1e5
        statistics = phase_space_statistics(*_distributed(dt, dE))
        np.testing.assert_allclose(
            statistics, _reference_statistics(dt, dE), rtol=1e-12
        )

    def test_per_bucket_matches_numpy(self):
        """Statistics of each filled bucket, stray particles counted."""
        t_start, t_bucket = 0.4e-9, 5e-9
        buckets = [7, 0, 2, 4]  # 4 is empty, the order is kept
        bunches = [
            _bunch(n, t_start + (bucket + 0.5) * t_bucket, seed=bucket)
            for bucket, n in ((7, 4_000), (0, 9_000), (2, 1))
        ]
        # below bucket 0, in the unlisted bucket 1, above the last bucket
        stray_dt = t_start + t_bucket * np.array([-3.5, 1.5, 1.6, 40.0])
        dt = np.concatenate([bunch[0] for bunch in bunches] + [stray_dt])
        dE = np.concatenate([bunch[1] for bunch in bunches] + [np.ones(4)])
        order = np.random.default_rng(1).permutation(dt.size)
        table, n_slots = bucket_slot_table(buckets)
        statistics, n_outside = phase_space_statistics_per_bucket(
            *_distributed(dt[order], dE[order]),
            bucket_slots=table,
            n_slots=n_slots,
            t_start=t_start,
            t_bucket=t_bucket,
        )
        self.assertEqual(n_outside, 4)
        np.testing.assert_array_equal(
            statistics.n_macroparticles, [4_000, 9_000, 1, 0]
        )
        actual = np.array(statistics)
        for slot, bunch in enumerate(bunches):
            expected = np.array(_reference_statistics(*bunch))
            np.testing.assert_allclose(
                actual[:, slot], expected, rtol=1e-9, atol=1e-20
            )
        self.assertTrue(np.all(np.isnan(actual[1:, 3])))


class TestPhaseSpaceStatisticsWithoutMPI(
    _PhaseSpaceStatisticsCases, BLonDTestCase
):
    def setUp(self):
        if is_distributed:
            self.skipTest("Runs only without `mpirun`")

    def test_empty_beam_gives_nan_without_warning(self):
        import warnings

        empty = DistributedArray(backend.zeros(0, dtype=backend.float))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            statistics = phase_space_statistics(empty, empty)
        self.assertEqual(statistics.n_macroparticles, 0)
        self.assertTrue(np.all(np.isnan(np.array(statistics)[1:])))

    def test_single_particle_has_no_spread(self):
        dt, dE = _distributed(np.array([1e-3]), np.array([5.0]))
        statistics = phase_space_statistics(dt, dE)
        self.assertEqual(tuple(statistics), (1, 1e-3, 5.0, 0.0, 0.0, 0.0))

    def test_bucket_slot_table(self):
        table, n_slots = bucket_slot_table([3, 0])
        self.assertEqual(n_slots, 2)
        np.testing.assert_array_equal(copy_to_cpu(table), [1, -1, -1, 0])
        for invalid in ([], [-1], [2, 2], [0.5]):
            with self.assertRaises(ValueError, msg=str(invalid)):
                bucket_slot_table(invalid)


@pytest.mark.mpi
class TestPhaseSpaceStatisticsMPI(_PhaseSpaceStatisticsCases, BLonDTestCase):
    def setUp(self):
        if not_distributed:
            self.skipTest("Runs only with `mpirun`")

    def test_rank_without_particles(self):
        """An empty rank takes part in every collective."""
        from blond.core.backends.mpi_distributed.helpers import MPI_RANK

        dt, dE = _bunch(1_000, 1e-6)
        n_local = dt.size if MPI_RANK == 0 else 0
        statistics = phase_space_statistics(
            DistributedArray(backend.array(dt[:n_local])),
            DistributedArray(backend.array(dE[:n_local])),
        )
        np.testing.assert_allclose(
            statistics, _reference_statistics(dt, dE), rtol=1e-9
        )


def _peak_traced_bytes(function, *args) -> int:
    """Peak memory NumPy (and Python) allocates while `function` runs."""
    import tracemalloc

    function(*args)  # warm-up: JIT compilation allocates too
    tracemalloc.start()
    try:
        function(*args)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.backend_mutation
class TestReductionsDoNotCopyBeam(BLonDTestCase):
    """Reductions over beam-sized arrays must not allocate a copy of them.

    A single temporary of a multi-GB beam can exhaust host or GPU memory
    and costs a full extra write pass. Measured on the CPU kernels, as
    NumPy reports its allocations to `tracemalloc`; CuPy does not.
    """

    n_macroparticles = 1_000_000

    def setUp(self):
        self.specials_mode_original = backend.specials_mode
        self.backend_original = type(backend)
        backend.change_backend(Numpy64Bit)
        rng = np.random.default_rng(11)
        self.dt = DistributedArray(
            rng.normal(1e-6, 1e-9, self.n_macroparticles)
        )
        self.dE = DistributedArray(rng.normal(0.0, 1e6, self.n_macroparticles))
        self.no_copy_limit = self.dt.array_local.nbytes // 16

    def tearDown(self):
        backend.change_backend(self.backend_original)
        backend.set_specials(self.specials_mode_original)

    def _compiled_modes(self):
        for specials_mode in ("numba", "cpp"):
            try:
                backend.set_specials(specials_mode)
            except (FileNotFoundError, OSError):  # pragma: no cover
                print(f"Could not perform `{specials_mode}` test")
                continue
            yield specials_mode

    def test_rms_emittance_does_not_copy_beam(self):
        for specials_mode in self._compiled_modes():
            peak = _peak_traced_bytes(rms_emittance, self.dt, self.dE)
            self.assertLess(peak, self.no_copy_limit, msg=specials_mode)

    def test_phase_space_statistics_do_not_copy_beam(self):
        table, n_slots = bucket_slot_table([0])
        for specials_mode in self._compiled_modes():
            peak = _peak_traced_bytes(phase_space_statistics, self.dt, self.dE)
            self.assertLess(peak, self.no_copy_limit, msg=specials_mode)
            peak = _peak_traced_bytes(
                phase_space_statistics_per_bucket,
                self.dt,
                self.dE,
                table,
                n_slots,
                0.0,
                2e-6,
            )
            self.assertLess(peak, self.no_copy_limit, msg=specials_mode)

    def test_count_active_macroparticles_does_not_copy_flags(self):
        from blond.core.backends.flags import BeamFlags
        from blond.core.backends.mpi_distributed.callables import (
            count_active_macroparticles,
        )

        flags = DistributedArray(
            np.full(self.n_macroparticles, BeamFlags.ACTIVE.value, np.int32)
        )
        for specials_mode in self._compiled_modes():
            peak = _peak_traced_bytes(count_active_macroparticles, flags)
            # a bool mask is a quarter of the int32 flags
            self.assertLess(peak, flags.array_local.nbytes // 16)


class TestGlobalSumArray(BLonDTestCase):
    @unittest.skipIf(is_distributed, "Runs only without `mpirun`")
    def test_without_mpi_returns_input_unchanged(self):
        array = np.arange(6.0).reshape(2, 3)
        result = global_sum_array(array)
        self.assertIs(result, array)
        np.testing.assert_array_equal(result, np.arange(6.0).reshape(2, 3))

    @pytest.mark.mpi
    @unittest.skipIf(not_distributed, "Runs only with `mpirun`")
    def test_sums_over_ranks_in_place(self):
        from blond.core.backends.mpi_distributed.helpers import (
            MPI_RANK,
            MPI_SIZE,
        )

        array = np.full((2, 3), float(MPI_RANK))
        result = global_sum_array(array)
        self.assertIs(result, array)
        expected = sum(range(MPI_SIZE))
        np.testing.assert_array_equal(result, np.full((2, 3), expected))


@pytest.mark.cupy
class TestGlobalSumArrayCupy(BLonDTestCase):
    """A CuPy array is reduced on the host, as MPI may not be CUDA-aware."""

    @skip_if_no_cupy
    def test_mpi_receives_host_memory(self):
        import cupy as cp

        from blond.core.backends.mpi_distributed import callables

        received = []

        def fake_allreduce(_in_place, buffer, op):  # two identical ranks
            received.append(type(buffer))
            buffer *= 2

        fake_mpi = MagicMock()
        fake_mpi.COMM_WORLD.Allreduce.side_effect = fake_allreduce
        array = cp.arange(6.0).reshape(2, 3)
        with (
            patch.object(callables, "MPI", fake_mpi),
            patch.object(callables, "mpi_is_distributed", return_value=True),
        ):
            result = callables.global_sum_array(array)
        self.assertEqual(received, [np.ndarray])
        self.assertIs(result, array)
        np.testing.assert_array_equal(
            copy_to_cpu(result), 2 * np.arange(6.0).reshape(2, 3)
        )

    def _sum_with_fake_mpi(self, array, cuda_aware: bool):
        """Run `global_sum_array` as one of two identical MPI ranks."""
        from blond.core.backends.mpi_distributed import callables

        events = []

        def fake_allreduce(_in_place, buffer, op):
            events.append(("allreduce", buffer))
            buffer *= 2

        fake_mpi = MagicMock()
        fake_mpi.COMM_WORLD.Allreduce.side_effect = fake_allreduce
        environ = {"BLOND_MPI_CUDA_AWARE": str(cuda_aware)}
        with (
            patch.object(callables, "MPI", fake_mpi),
            patch.object(callables, "mpi_is_distributed", return_value=True),
            patch.dict(os.environ, environ),
        ):
            result = callables.global_sum_array(array)
        return result, events

    @skip_if_no_cupy
    def test_host_buffer_is_pinned_and_reused(self):
        import cupy as cp

        from blond.core.backends.mpi_distributed import callables

        first = cp.ones(16)
        second = cp.ones(16)
        _, events_first = self._sum_with_fake_mpi(first, cuda_aware=False)
        _, events_second = self._sum_with_fake_mpi(second, cuda_aware=False)
        buffer = events_first[0][1]
        self.assertIs(events_second[0][1], buffer)
        attributes = cp.cuda.runtime.pointerGetAttributes(buffer.ctypes.data)
        self.assertEqual(attributes.type, cp.cuda.runtime.memoryTypeHost)
        np.testing.assert_array_equal(copy_to_cpu(second), np.full(16, 2.0))
        other_shape, _ = self._sum_with_fake_mpi(cp.ones(8), cuda_aware=False)
        np.testing.assert_array_equal(
            copy_to_cpu(other_shape), np.full(8, 2.0)
        )
        self.assertIsNot(callables._pinned_host_buffer(cp.ones(8)), buffer)

    @skip_if_no_cupy
    def test_cuda_aware_mpi_receives_device_memory_after_sync(self):
        import cupy as cp

        array = cp.arange(6.0)
        stream = MagicMock()
        events = []
        stream.synchronize.side_effect = lambda: events.append(("sync",))
        with patch("cupy.cuda.get_current_stream", return_value=stream):
            result, allreduce_events = self._sum_with_fake_mpi(
                array, cuda_aware=True
            )
        self.assertEqual(stream.synchronize.call_count, 1)
        self.assertEqual(len(allreduce_events), 1)
        self.assertIs(allreduce_events[0][1], array)
        self.assertIs(result, array)
        np.testing.assert_array_equal(copy_to_cpu(result), 2 * np.arange(6.0))

    @pytest.mark.mpi
    @unittest.skipIf(not_distributed, "Runs only with `mpirun`")
    @skip_if_no_cupy
    def test_sums_cupy_array_over_ranks(self):
        import cupy as cp

        from blond.core.backends.mpi_distributed.helpers import (
            MPI_RANK,
            MPI_SIZE,
        )

        array = cp.full((2, 3), float(MPI_RANK))
        result = global_sum_array(array)
        self.assertIs(result, array)
        expected = np.full((2, 3), float(sum(range(MPI_SIZE))))
        np.testing.assert_array_equal(copy_to_cpu(result), expected)


@pytest.mark.mpi
@pytest.mark.cupy
class TestGlobalSumArrayCudaAwareMPI(BLonDTestCase):
    """The CUDA-aware path with a real MPI library, where it is one."""

    def setUp(self):
        if not_distributed:
            self.skipTest("Runs only with `mpirun`")
        if not _mpi_library_reports_cuda_support():
            self.skipTest(
                "MPI library does not report CUDA support"
                " (`MPIX_Query_cuda_support`)"
            )

    @skip_if_no_cupy
    def test_sums_device_arrays_directly(self):
        import cupy as cp

        from blond.core.backends.mpi_distributed import callables
        from blond.core.backends.mpi_distributed.helpers import (
            MPI_RANK,
            MPI_SIZE,
        )

        array = cp.full((2, 3), float(MPI_RANK))
        no_host_copy = patch.object(
            callables,
            "_pinned_host_buffer",
            side_effect=AssertionError("took the host-copy path"),
        )
        environ = {"BLOND_MPI_CUDA_AWARE": "True"}
        with no_host_copy, patch.dict(os.environ, environ):
            result = callables.global_sum_array(array)
        self.assertIs(result, array)
        expected = np.full((2, 3), float(sum(range(MPI_SIZE))))
        np.testing.assert_array_equal(copy_to_cpu(result), expected)


@unittest.skipIf(is_distributed, "Emulates two ranks, runs only without MPI")
class TestCallablesCollectives(BLonDTestCase):
    """Scalar reductions batch into few buffer `Allreduce` calls."""

    def _run_on_two_ranks(self, function, *arrays):
        """`function` of `arrays` on two identical ranks, and collectives."""
        from blond.testing.mocks import identical_mpi_ranks

        with identical_mpi_ranks(n_ranks=2) as fake_mpi:
            distributed = [DistributedArray(backend.array(a)) for a in arrays]
            # creating reduces the sizes, outside of `function`
            fake_mpi.COMM_WORLD.reset_mock()
            result = function(*distributed)
        comm = fake_mpi.COMM_WORLD
        self.assertEqual(comm.allreduce.call_count, 0, "pickled collective")
        return result, comm.Allreduce.call_count

    def test_rms_emittance_in_two_collectives(self):
        rng = np.random.default_rng(1)
        dt = rng.normal(scale=1e-9, size=100)
        dE = 1e8 * dt + rng.normal(scale=1e6, size=100)
        rms, n_collectives = self._run_on_two_ranks(rms_emittance, dt, dE)
        # the common offset, the five sums; size known already
        self.assertEqual(n_collectives, 2)
        expected = _two_pass_rms_emittance(dt, dE)
        self.assertAlmostEqual(rms, expected, delta=1e-12 * expected)

    def test_per_bucket_statistics_in_one_collective(self):
        dt, dE = _bunch(100, 2.5e-9)
        table, n_slots = bucket_slot_table([0])

        def per_bucket(dt, dE):
            return phase_space_statistics_per_bucket(
                dt, dE, table, n_slots, 0.0, 5e-9
            )

        (statistics, n_outside), n_collectives = self._run_on_two_ranks(
            per_bucket, dt, dE
        )
        self.assertEqual(n_collectives, 1)
        self.assertEqual(n_outside, 0)
        self.assertEqual(statistics.n_macroparticles[0], 200)
        np.testing.assert_allclose(
            statistics.rms_emittance[0], _two_pass_rms_emittance(dt, dE)
        )

    def test_count_active_macroparticles_in_one_collective(self):
        from blond.core.backends.flags import BeamFlags
        from blond.core.backends.mpi_distributed.callables import (
            count_active_macroparticles,
        )

        flags = np.array(
            [BeamFlags.ACTIVE.value, BeamFlags.LOST.value] * 3, np.int32
        )
        count, n_collectives = self._run_on_two_ranks(
            count_active_macroparticles, flags
        )
        self.assertEqual(count, 6)
        self.assertIsInstance(count, int)
        self.assertEqual(n_collectives, 1)
