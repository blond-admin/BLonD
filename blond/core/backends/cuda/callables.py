# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""Holds `CudaSpecials` and helper functions."""

from __future__ import annotations

import itertools
import os
import secrets
from typing import TYPE_CHECKING

import cupy as cp  # type: ignore
import numpy as np

from blond.core.backends.backend import INDEX_DTYPE, Specials
from blond.core.backends.cuda.compiled_dir_handler import cuda_compiled_dir
from blond.core.backends.flags import BeamFlags
from blond.core.backends.mpi_distributed.helpers import mpi_local_gpu_index
from blond.generals.compiled_cache import mark_used

if TYPE_CHECKING:  # pragma: no cover
    from cupy.typing import NDArray as CupyArray  # type: ignore
    from numpy.typing import NDArray as NumpyArray

_filepath = os.path.realpath(__file__)

# Under MPI, each rank of a node takes its own GPU. This must happen
# before the device queries below and before any CUDA work.
_device_index = mpi_local_gpu_index(cp.cuda.runtime.getDeviceCount())
if _device_index is not None:
    cp.cuda.Device(_device_index).use()
# `Device()` is the current device, which differs from GPU 0 under MPI.
_compute_capability = cp.cuda.Device().compute_capability

FLOAT = np.float64

folder = os.path.dirname(os.path.abspath(__file__))

# Same toolchain-aware directory the compiler writes to.
_basepath = str(cuda_compiled_dir(folder))


path = os.path.join(
    _basepath,
    f"kernels_sm_{_compute_capability}_double.cubin",
)
if not os.path.isfile(path):
    from blond.core.backends.cuda.compile import compile_cuda_library

    print("CUDA backend was not found.. Trying to compile.")
    compile_cuda_library()

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"The compiled CUDA backend was not found at {path=}.\n"
            f"Has the backend been compiled?"
            f"{__file__.replace('callables.py', 'compile.py')}:1"  # :1 to
            # make PyCharm automatically link the correct file
        )
gpu_module = cp.RawModule(
    path=path,
)
# Refresh the LRU stamp on the cache dir we loaded from.
mark_used(_basepath)

# Fused map-reduce kernels: the element-wise part runs inside the
# reduction, so no beam-sized temporary array is allocated.
_centred_dot_product_kernel = cp.ReductionKernel(
    in_params="T array_1, T offset_1, T array_2, T offset_2",
    out_params="T acc",
    map_expr="(array_1 - offset_1) * (array_2 - offset_2)",
    reduce_expr="a + b",
    post_map_expr="acc = a",
    identity="0",
    name="centred_dot_product_1d_array",
)
_count_flag_kernel = cp.ReductionKernel(
    in_params="int32 flags, int32 flag",
    out_params="int64 count",
    map_expr="flags == flag ? 1 : 0",
    reduce_expr="a + b",
    post_map_expr="count = a",
    identity="0",
    name="count_flag",
)

_drift_simple = gpu_module.get_function("drift_simple")
_drift_like_line_segment = gpu_module.get_function("drift_like_line_segment")
_drift_exact = gpu_module.get_function("drift_exact")
_beam_phase = gpu_module.get_function("beam_phase")
_kick_multi_harmonic = gpu_module.get_function("kick_multi_harmonic")
_kick_single_harmonic = gpu_module.get_function("kick_single_harmonic")
_sm_histogram = gpu_module.get_function("sm_histogram")
_hybrid_histogram = gpu_module.get_function("hybrid_histogram")
_gm_linear_interp_kick_help = gpu_module.get_function("lik_only_gm_copy")
_gm_linear_interp_kick_comp = gpu_module.get_function("lik_only_gm_comp")
_gm_linear_interp_kick_sparse_help = gpu_module.get_function(
    "lik_sparse_gm_copy"
)
_gm_linear_interp_kick_sparse_comp = gpu_module.get_function(
    "lik_sparse_gm_comp"
)
_loss_box = gpu_module.get_function("loss_box")
_histogram_sparse = gpu_module.get_function("histogram_sparse")
_phase_space_sums = gpu_module.get_function("phase_space_sums")
_phase_space_sums_per_bucket = gpu_module.get_function(
    "phase_space_sums_per_bucket"
)
_wake_from_pole_residue = gpu_module.get_function("wake_from_pole_residue")
_apply_sr_without_quantum_excitation = gpu_module.get_function(
    "apply_sr_without_quantum_excitation"
)
_apply_sr_with_quantum_excitation = gpu_module.get_function(
    "apply_sr_with_quantum_excitation"
)

default_blocks = 2 * cp.cuda.Device().attributes["MultiProcessorCount"]
default_threads = cp.cuda.Device().attributes["MaxThreadsPerBlock"]
max_shared_memory_per_block = cp.cuda.Device().attributes[
    "MaxSharedMemoryPerBlock"
]
blocks = int(os.environ.get("GPU_BLOCKS", default_blocks))
threads = int(os.environ.get("GPU_THREADS", default_threads))
grid_size = (blocks, 1, 1)
block_size = (threads, 1, 1)
# Columns of `phase_space_sums`; must match `N_PHASE_SPACE_SUMS` in
# kernels.cu.
_N_PHASE_SPACE_SUMS = 6
# `phase_space_sums` keeps that many reals per thread in shared memory
# (48 KiB at 1024 threads), so its block is capped at what fits.
_PHASE_SPACE_SUMS_THREADS = min(
    threads,
    max_shared_memory_per_block
    // (_N_PHASE_SPACE_SUMS * np.dtype(FLOAT).itemsize),
)
# Bytes per bin of the shared-memory histogram counters (`block_hist` in
# kernels.cu), which are `int` wide -- deliberately *not* `index_t`: a
# 64-bit counter would halve the number of bins that fit in shared memory
# for no benefit, since CUDA has no signed 64-bit `atomicAdd` anyway.
_HIST_COUNT_ITEMSIZE = np.dtype(np.int32).itemsize
# Per-harmonic RF parameters are passed to `kick_multi_harmonic` by value,
# as a struct in the kernel's parameter space (`RFParamsBatch` in
# kernels.cu): no host-to-device copy per turn. Both must match their
# counterparts in kernels.cu.
# The 32 is unrelated to the warp size: every thread loops over all
# harmonics of the batch. It is bounded by the kernel parameter limit
# (4 KiB before CUDA 12.1 / Volta), which would fit ~160 harmonics at
# 64 bit; 32 keeps the struct small (768 B) while still covering any
# realistic RF system in a single launch.
MAX_RF_HARMONICS_PER_LAUNCH = 32
_RF_PARAMS_BATCH_DTYPE = np.dtype(
    [
        ("voltage", FLOAT, (MAX_RF_HARMONICS_PER_LAUNCH,)),
        ("omega_rf", FLOAT, (MAX_RF_HARMONICS_PER_LAUNCH,)),
        ("phi_rf", FLOAT, (MAX_RF_HARMONICS_PER_LAUNCH,)),
    ]
)
# Seeds count up per launch, so the start must differ between processes
# (MPI ranks, array jobs) that start within the same microseconds, or they
# reuse each other's noise a few launches apart. 63 bit: room to count up
# within `np.uint64`.
_quantum_excitation_seed_counter = itertools.count(secrets.randbits(63))


def _phase_space_sums_in_window(  # noqa: PLR0913
    dt: CupyArray,
    dE: CupyArray,
    t_start: float,
    t_low: float,
    t_high: float,
    dt_offset: float,
    dE_offset: float,
) -> NumpyArray:
    """
    Sum over the particles with ``t_low <= dt - t_start < t_high``.

    Parameters
    ----------
    dt
        Macro-particle time coordinates, in [s].
    dE
        Macro-particle energy coordinates, in [eV].
    t_start
        Value subtracted from `dt` first, in [s].
    t_low
        Start of the window, relative to `t_start`, in [s].
    t_high
        End of the window, relative to `t_start`, in [s].
    dt_offset
        Value subtracted from ``dt - t_start``, in [s].
    dE_offset
        Value subtracted from `dE`, in [eV].

    Returns
    -------
    sums
        Host array: count, first-order and second-order sums.
    """
    block_sums = cp.zeros((blocks, _N_PHASE_SPACE_SUMS), dtype=FLOAT)
    _phase_space_sums(
        args=(
            dt,  # beam_dt
            dE,  # beam_dE
            block_sums,  # block_sums
            FLOAT(t_start),  # t_start
            FLOAT(t_low),  # t_low
            FLOAT(t_high),  # t_high
            FLOAT(dt_offset),  # dt_offset
            FLOAT(dE_offset),  # dE_offset
            INDEX_DTYPE(len(dt)),  # n_macroparticles
        ),
        block=(_PHASE_SPACE_SUMS_THREADS, 1, 1),
        grid=grid_size,
        shared_mem=_N_PHASE_SPACE_SUMS
        * _PHASE_SPACE_SUMS_THREADS
        * np.dtype(FLOAT).itemsize,
    )
    # The only transfer: six numbers that are read on the host anyway.
    return block_sums.sum(axis=0).get()


class CudaSpecials(Specials):  # NOQA: D101
    @staticmethod
    def get_max_threads() -> int:  # NOQA: D102
        """
        Return the max number of threads this backend's kernels may use.

        Returns
        -------
        max_threads
            Maximum number of threads this backend's kernels may use.
        """
        return 1

    @staticmethod
    def loss_box(  # NOQA: D102
        e_max: float,
        e_min: float,
        t_min: float,
        t_max: float,
        dt: CupyArray,
        dE: CupyArray,
        flags: CupyArray,
    ) -> None:
        assert dt.device != "cpu", f"Requires Cupy array, but got {type(dt)}."
        assert dE.device != "cpu", f"Requires Cupy array, but got {type(dE)}."
        assert flags.device != "cpu", (
            f"Requires Cupy array, but got {type(flags)}."
        )

        assert dt.dtype == FLOAT
        assert dE.dtype == FLOAT
        assert flags.dtype == np.int32

        _loss_box(
            args=(
                FLOAT(e_max),
                FLOAT(e_min),
                FLOAT(t_min),
                FLOAT(t_max),
                dt,
                dE,
                flags,
                np.int32(BeamFlags.LOST.value),  # flag_lost
                INDEX_DTYPE(len(dE)),  # n_macroparticles
            ),
            block=block_size,
            grid=grid_size,
        )

    @staticmethod
    def kick_single_harmonic(  # NOQA: D102
        dt: CupyArray,
        dE: CupyArray,
        voltage: float,
        omega_rf: float,
        phi_rf: float,
        charge: float,
        acceleration_kick: float,
    ) -> None:
        assert dt.device != "cpu", f"Requires Cupy array, but got {type(dt)}."
        assert dE.device != "cpu", f"Requires Cupy array, but got {type(dE)}."

        assert dt.dtype == FLOAT
        assert dE.dtype == FLOAT

        assert dt.flags.c_contiguous
        assert dE.flags.c_contiguous

        _kick_single_harmonic(
            args=(
                dt,  # beam_dt
                dE,  # beam_dE
                FLOAT(charge),  # charge
                FLOAT(voltage),  # voltage
                FLOAT(omega_rf),  # omega_RF
                FLOAT(phi_rf),  # phi_RF
                INDEX_DTYPE(len(dE)),  # n_macroparticles
                FLOAT(acceleration_kick),  # acc_kick
            ),
            block=block_size,
            grid=grid_size,
        )

    @staticmethod
    def kick_multi_harmonic(  # NOQA: D102
        dt: CupyArray,
        dE: CupyArray,
        voltage: NumpyArray,
        omega_rf: NumpyArray,
        phi_rf: NumpyArray,
        charge: float,
        n_rf: int,
        acceleration_kick: float,
    ) -> None:
        assert dt.device != "cpu", f"Requires Cupy array, but got {type(dt)}."
        assert dE.device != "cpu", f"Requires Cupy array, but got {type(dE)}."
        # The per-harmonic parameters stay on the host: they are passed to
        # the kernel by value, see `_RF_PARAMS_BATCH_DTYPE`.
        assert isinstance(voltage, np.ndarray), type(voltage)
        assert isinstance(omega_rf, np.ndarray), type(omega_rf)
        assert isinstance(phi_rf, np.ndarray), type(phi_rf)

        assert dt.dtype == FLOAT
        assert dE.dtype == FLOAT

        assert dt.flags.c_contiguous
        assert dE.flags.c_contiguous

        assert len(voltage) == len(omega_rf) == len(phi_rf) == n_rf

        # One launch per `MAX_RF_HARMONICS_PER_LAUNCH` harmonics, and at
        # least one so that `acceleration_kick` is applied for n_rf == 0.
        # Each launch adds its harmonics to `dE`; only the last one adds
        # `acceleration_kick`.
        for first in range(0, max(n_rf, 1), MAX_RF_HARMONICS_PER_LAUNCH):
            last = min(first + MAX_RF_HARMONICS_PER_LAUNCH, n_rf)
            rf_params_batch = np.zeros((), dtype=_RF_PARAMS_BATCH_DTYPE)
            rf_params_batch["voltage"][: last - first] = voltage[first:last]
            rf_params_batch["omega_rf"][: last - first] = omega_rf[first:last]
            rf_params_batch["phi_rf"][: last - first] = phi_rf[first:last]
            is_last_launch = last == n_rf
            _kick_multi_harmonic(
                args=(
                    dt,  # beam_dt
                    dE,  # beam_dE
                    rf_params_batch,  # rf_params_batch
                    np.int32(last - first),  # n_rf_in_batch
                    FLOAT(charge),  # charge
                    INDEX_DTYPE(len(dE)),  # n_macroparticles
                    FLOAT(acceleration_kick if is_last_launch else 0.0),
                ),
                block=block_size,
                grid=grid_size,
            )

    @staticmethod
    def sum_1d_array(array: CupyArray) -> float:
        """Return the sum of 1d array."""
        assert array.device != "cpu", (
            f"Requires Cupy array, but got {type(array)}."
        )
        return cp.sum(array)

    @staticmethod
    def dot_product_1d_array(array_1: CupyArray, array_2: CupyArray):  # NOQA: D102
        assert array_1.device != "cpu", (
            f"Requires Cupy array, but got {type(array_1)}."
        )
        assert array_2.device != "cpu", (
            f"Requires Cupy array, but got {type(array_2)}."
        )

        """Return the sum of dot product of two 1d arrays."""
        return cp.dot(array_1, array_2)

    @staticmethod
    def centred_dot_product_1d_array(  # NOQA: D102
        array_1: CupyArray,
        offset_1: float,
        array_2: CupyArray,
        offset_2: float,
    ) -> float:
        assert array_1.device != "cpu", (
            f"Requires Cupy array, but got {type(array_1)}."
        )
        assert array_2.device != "cpu", (
            f"Requires Cupy array, but got {type(array_2)}."
        )
        assert array_1.dtype == FLOAT
        assert array_2.dtype == FLOAT
        assert array_1.size == array_2.size
        return _centred_dot_product_kernel(
            array_1, FLOAT(offset_1), array_2, FLOAT(offset_2)
        )

    @staticmethod
    def phase_space_sums(  # NOQA: D102
        dt: CupyArray,
        dE: CupyArray,
        dt_offset: float,
        dE_offset: float,
    ) -> tuple[float, float, float, float, float]:
        assert dt.device != "cpu", f"Requires Cupy array, but got {type(dt)}."
        assert dE.device != "cpu", f"Requires Cupy array, but got {type(dE)}."
        assert dt.dtype == FLOAT
        assert dE.dtype == FLOAT
        assert dt.flags.c_contiguous
        assert dE.flags.c_contiguous
        assert len(dt) == len(dE)
        # Finite limits: `--use_fast_math` may assume there is no infinity.
        limit = np.finfo(FLOAT).max
        sums = _phase_space_sums_in_window(
            dt, dE, 0.0, -limit, limit, dt_offset, dE_offset
        )
        return tuple(sums[1:].tolist())

    @staticmethod
    def phase_space_sums_per_bucket(  # NOQA: D102
        dt: CupyArray,
        dE: CupyArray,
        bucket_slots: CupyArray,
        n_slots: int,
        t_start: float,
        t_bucket: float,
    ) -> NumpyArray:
        assert dt.device != "cpu", f"Requires Cupy array, but got {type(dt)}."
        assert dE.device != "cpu", f"Requires Cupy array, but got {type(dE)}."
        assert dt.dtype == FLOAT
        assert dE.dtype == FLOAT
        assert dt.flags.c_contiguous
        assert dE.flags.c_contiguous
        assert len(dt) == len(dE)
        assert bucket_slots.dtype == np.int32
        if n_slots == 1:
            # One bucket: all threads would add to the same few numbers.
            # A window needs no atomics. The listed bucket is the last
            # one of the lookup table.
            bucket = len(bucket_slots) - 1
            sums = np.zeros((2, _N_PHASE_SPACE_SUMS), dtype=FLOAT)
            sums[0] = _phase_space_sums_in_window(
                dt,
                dE,
                t_start,
                bucket * t_bucket,
                (bucket + 1) * t_bucket,
                (bucket + 0.5) * t_bucket,
                0.0,
            )
            sums[1, 0] = len(dt) - sums[0, 0]
            return sums
        sums = cp.zeros((n_slots + 1, _N_PHASE_SPACE_SUMS), dtype=FLOAT)
        _phase_space_sums_per_bucket(
            args=(
                dt,  # beam_dt
                dE,  # beam_dE
                bucket_slots,  # bucket_slots
                sums,  # sums
                INDEX_DTYPE(len(bucket_slots)),  # n_buckets
                INDEX_DTYPE(n_slots),  # n_slots
                FLOAT(t_start),  # t_start
                FLOAT(t_bucket),  # t_bucket
                INDEX_DTYPE(len(dt)),  # n_macroparticles
            ),
            block=block_size,
            grid=grid_size,
        )
        return sums.get()

    @staticmethod
    def count_flag(flags: CupyArray, flag: int) -> int:  # NOQA: D102
        assert flags.device != "cpu", (
            f"Requires Cupy array, but got {type(flags)}."
        )
        assert flags.dtype == np.int32
        return int(_count_flag_kernel(flags, np.int32(flag)))

    @staticmethod
    def drift_simple(  # NOQA: D102
        dt: CupyArray,
        dE: CupyArray,
        T: float,
        eta_0: float,
        beta: float,
        energy: float,
    ) -> None:
        assert dt.device != "cpu", f"Requires Cupy array, but got {type(dt)}."
        assert dE.device != "cpu", f"Requires Cupy array, but got {type(dE)}."

        assert dt.dtype == FLOAT
        assert dE.dtype == FLOAT

        assert dt.flags.c_contiguous
        assert dE.flags.c_contiguous

        # Cast Python floats to backend floattype
        T = FLOAT(T)
        eta_0 = FLOAT(eta_0)
        beta = FLOAT(beta)
        energy = FLOAT(energy)

        _drift_simple(
            args=(
                dt,  # beam_dt
                dE,  # beam_dE
                T,  # T
                eta_0,  # eta_zero
                beta,  # beta
                energy,  # energy
                INDEX_DTYPE(len(dE)),  # n_macroparticles
            ),
            block=block_size,
            grid=grid_size,
        )

    @staticmethod
    def drift_like_line_segment(  # NOQA: D102
        dt: CupyArray,
        dE: CupyArray,
        T: float,
        eta_0: float,
        beta: float,
        energy: float,
    ) -> None:
        assert dt.device != "cpu", f"Requires Cupy array, but got {type(dt)}."
        assert dE.device != "cpu", f"Requires Cupy array, but got {type(dE)}."

        assert dt.dtype == FLOAT
        assert dE.dtype == FLOAT

        assert dt.flags.c_contiguous
        assert dE.flags.c_contiguous

        # Cast Python floats to backend floattype
        T = FLOAT(T)
        eta_0 = FLOAT(eta_0)
        beta = FLOAT(beta)
        energy = FLOAT(energy)

        _drift_like_line_segment(
            args=(
                dt,  # beam_dt
                dE,  # beam_dE
                T,  # T
                eta_0,  # eta_zero
                beta,  # beta
                energy,  # energy
                INDEX_DTYPE(len(dE)),  # n_macroparticles
            ),
            block=block_size,
            grid=grid_size,
        )

    @staticmethod
    def drift_exact(  # NOQA: D102
        dt: CupyArray,
        dE: CupyArray,
        T: float,
        alpha_0: float,
        higher_alpha: CupyArray,
        beta: float,
        energy: float,
    ) -> None:
        assert dt.device != "cpu"
        assert dE.device != "cpu"
        assert higher_alpha.device != "cpu"

        assert dt.dtype == FLOAT
        assert dE.dtype == FLOAT
        assert higher_alpha.dtype == FLOAT

        assert dt.flags.c_contiguous
        assert dE.flags.c_contiguous
        assert higher_alpha.flags.c_contiguous

        T = FLOAT(T)
        alpha_0 = FLOAT(alpha_0)
        beta = FLOAT(beta)
        energy = FLOAT(energy)

        _drift_exact(
            args=(
                dt,  # beam_dt
                dE,  # beam_dE
                T,  # t_rev
                alpha_0,  # alpha_zero
                higher_alpha,  # higher_alpha
                np.int32(len(higher_alpha)),  # n_alpha
                beta,  # beta
                energy,  # energy
                INDEX_DTYPE(len(dE)),  # n_macroparticles
            ),
            block=block_size,
            grid=grid_size,
        )
        assert dt.device != "cpu", f"Requires Cupy array, but got {type(dt)}."
        assert dE.device != "cpu", f"Requires Cupy array, but got {type(dE)}."

    @staticmethod
    def kick_interpolated(  # NOQA: D102
        dt: CupyArray,
        dE: CupyArray,
        voltage: CupyArray,
        bin_centers: CupyArray,
        charge: float,
        acceleration_kick: float,
        first_left_cut: float | None = None,
        left_cut_distance: float | None = None,
        cut_width: float | None = None,
        bins_per_profile: int | None = None,
        filling_pattern: CupyArray | None = None,
        bucket_index_to_memory_index: CupyArray | None = None,
    ) -> None:
        assert dt.device != "cpu", f"Requires Cupy array, but got {type(dt)}."
        assert dE.device != "cpu", f"Requires Cupy array, but got {type(dE)}."
        assert voltage.device != "cpu", (
            f"Requires Cupy array, but got {type(voltage)}."
        )
        assert bin_centers.device != "cpu", (
            f"Requires Cupy array, but got {type(bin_centers)}."
        )

        assert dt.dtype == FLOAT
        assert dE.dtype == FLOAT
        assert voltage.dtype == FLOAT
        assert bin_centers.dtype == FLOAT
        assert dt.flags.c_contiguous
        assert dE.flags.c_contiguous
        assert voltage.flags.c_contiguous
        assert bin_centers.flags.c_contiguous

        # Cast Python floats to backend floattype
        charge = FLOAT(charge)
        acceleration_kick = FLOAT(acceleration_kick)

        if first_left_cut is None:
            n_slices = bin_centers.size
            assert n_slices >= 2, (  # noqa: PLR2004
                "kick_interpolated needs at least 2 bins to interpolate "
                f"across, got {n_slices}"
            )

            glob_vkick_factor = cp.empty(2 * (bin_centers.size - 1), FLOAT)
            _gm_linear_interp_kick_help(
                args=(
                    dt,
                    dE,
                    voltage,
                    bin_centers,
                    charge,
                    np.int32(bin_centers.size),
                    INDEX_DTYPE(dt.size),
                    acceleration_kick,
                    glob_vkick_factor,
                ),
                grid=grid_size,
                block=block_size,
            )

            _gm_linear_interp_kick_comp(
                args=(
                    dt,
                    dE,
                    voltage,
                    bin_centers,
                    FLOAT(charge),
                    np.int32(bin_centers.size),
                    INDEX_DTYPE(dt.size),
                    acceleration_kick,
                    glob_vkick_factor,
                ),
                grid=grid_size,
                block=block_size,
            )
            return

        assert filling_pattern.device != "cpu", (
            f"Requires Cupy array, but got {type(filling_pattern)}."
        )
        assert bucket_index_to_memory_index.device != "cpu", (
            f"Requires Cupy array, but got "
            f"{type(bucket_index_to_memory_index)}."
        )
        assert filling_pattern.dtype == np.bool_
        assert bucket_index_to_memory_index.dtype == np.int32
        assert filling_pattern.flags.c_contiguous
        assert bucket_index_to_memory_index.flags.c_contiguous

        glob_vkick_factor = cp.empty(2 * (bin_centers.size - 1), FLOAT)
        _gm_linear_interp_kick_sparse_help(
            args=(
                voltage,
                bin_centers,
                charge,
                np.int32(bin_centers.size),
                acceleration_kick,
                FLOAT(cut_width),
                np.int32(bins_per_profile),
                glob_vkick_factor,
            ),
            grid=grid_size,
            block=block_size,
        )

        _gm_linear_interp_kick_sparse_comp(
            args=(
                dt,
                dE,
                INDEX_DTYPE(dt.size),
                FLOAT(first_left_cut),
                FLOAT(left_cut_distance),
                FLOAT(cut_width),
                np.int32(bins_per_profile),
                np.int32(len(filling_pattern)),
                filling_pattern,
                bucket_index_to_memory_index,
                acceleration_kick,
                glob_vkick_factor,
            ),
            grid=grid_size,
            block=block_size,
        )

    @staticmethod
    def histogram(  # NOQA: D102
        array_read: CupyArray,
        array_write: CupyArray,
        start: float,
        stop: float,
    ) -> None:
        assert array_read.device != "cpu", (
            f"Requires Cupy array, but got {type(array_read)}."
        )
        assert array_write.device != "cpu", (
            f"Requires Cupy array, but got {type(array_write)}."
        )

        assert array_read.dtype == FLOAT
        assert array_write.dtype == FLOAT
        assert array_read.flags.c_contiguous
        assert array_write.flags.c_contiguous

        # Cast Python floats to backend floattype
        start = FLOAT(start)
        stop = FLOAT(stop)

        n_slices = array_write.size
        array_write.fill(0)

        if _HIST_COUNT_ITEMSIZE * n_slices < max_shared_memory_per_block:
            _sm_histogram(
                args=(
                    array_read,
                    array_write,
                    start,
                    stop,
                    np.uint32(n_slices),
                    INDEX_DTYPE(len(array_read)),
                ),
                grid=grid_size,
                block=block_size,
                shared_mem=_HIST_COUNT_ITEMSIZE * n_slices,
            )
        else:
            _hybrid_histogram(
                args=(
                    array_read,
                    array_write,
                    start,
                    stop,
                    np.uint32(n_slices),
                    INDEX_DTYPE(len(array_read)),
                    np.int32(
                        max_shared_memory_per_block // _HIST_COUNT_ITEMSIZE
                    ),
                ),
                grid=grid_size,
                block=block_size,
                shared_mem=max_shared_memory_per_block,
            )

    @staticmethod
    def beam_phase(  # NOQA: D102
        hist_x: CupyArray,
        hist_y: CupyArray,
        alpha: float,
        omega_rf: float,
        phi_rf: float,
        bin_size: float,
    ) -> float:
        assert hist_x.device != "cpu", (
            f"Requires Cupy array, but got {type(hist_x)}."
        )
        assert hist_y.device != "cpu", (
            f"Requires Cupy array, but got {type(hist_y)}."
        )

        assert hist_x.dtype == FLOAT
        assert hist_y.dtype == FLOAT
        assert hist_x.flags.c_contiguous
        assert hist_y.flags.c_contiguous
        assert len(hist_x) >= 2, (  # noqa: PLR2004
            "beam_phase requires at least two bins for the trapezoidal rule, "
            f"got {len(hist_x)}"
        )

        # Cast Python floats to backend floattype
        alpha = FLOAT(alpha)
        omega_rf = FLOAT(omega_rf)
        phi_rf = FLOAT(phi_rf)
        # `bin_size` is not passed on: the trapezoidal step cancels in the
        # sin/cos ratio returned below.

        result = cp.zeros(2, dtype=FLOAT)
        # The kernel reduces each block in shared memory instead of
        # striding over the array like the other kernels, so it needs one
        # block per `threads` bins: the fixed `grid_size` would silently
        # drop every bin beyond `blocks * threads`.
        n_blocks = (len(hist_x) + threads - 1) // threads
        _beam_phase(
            args=(
                hist_x,  # hist_x
                hist_y,  # hist_y
                result,  # result
                alpha,  # alpha
                omega_rf,  # omega_rf
                phi_rf,  # phi_rf
                np.int32(len(hist_x)),  # n_bins
            ),
            block=block_size,
            grid=(n_blocks, 1, 1),
            shared_mem=2 * block_size[0] * np.dtype(FLOAT).itemsize,
        )
        return FLOAT((result[0] / result[1]).get())

    @staticmethod
    def apply_synchrotron_radiation_and_quantum_excitation_energy_kick(
        beam_dE: CupyArray,
        energy_lost: float,
        longitudinal_damping_time: float,
        natural_energy_spread: float,
        total_energy: float,
        disable_quantum_excitation: bool = False,
    ) -> None:
        """
        Apply synchrotron radiation and quantum excitation energy kicks.

        Single fused CUDA kernel — one launch, one pass over ``beam_dE``,
        no auxiliary noise buffer. The Gaussian noise is drawn with
        NVIDIA's cuRAND device library (one state per thread), so the
        memory footprint is just the beam itself.

        Parameters
        ----------
        beam_dE
            Macro-particle energy coordinates, in [eV]. CuPy array,
            modified in place.
        energy_lost
            Energy lost through the considered synchrotron segment,
            in [eV per turn].
        longitudinal_damping_time
            Longitudinal damping time, in [turn].
        natural_energy_spread
            Natural energy spread, [dimensionless].
        total_energy
            Beam total reference energy, in [eV].
        disable_quantum_excitation
           Disables the quantum excitation kick.
        """
        assert beam_dE.device != "cpu", (
            f"Requires Cupy array, but got {type(beam_dE)}."
        )
        assert beam_dE.dtype == FLOAT
        assert beam_dE.flags.c_contiguous

        damping_factor = FLOAT(1.0 - 2.0 / longitudinal_damping_time)
        energy_lost_typed = FLOAT(energy_lost)
        n_macroparticles = INDEX_DTYPE(len(beam_dE))
        if disable_quantum_excitation:
            _apply_sr_without_quantum_excitation(
                args=(
                    beam_dE,
                    damping_factor,
                    energy_lost_typed,
                    n_macroparticles,
                ),
                block=block_size,
                grid=grid_size,
            )
        else:
            noise_scale = FLOAT(
                2.0
                * natural_energy_spread
                / float(np.sqrt(longitudinal_damping_time))
                * total_energy
            )
            # The counter gives a distinct seed per launch.
            # Each thread uses its tid as the cuRAND subsequence.
            base_seed = np.uint64(next(_quantum_excitation_seed_counter))
            _apply_sr_with_quantum_excitation(
                args=(
                    beam_dE,
                    damping_factor,
                    energy_lost_typed,
                    noise_scale,
                    base_seed,
                    n_macroparticles,
                ),
                block=block_size,
                grid=grid_size,
            )

    @staticmethod
    def move_flagged_elements_to_end(  # NOQA: D102
        flag: int,
        flags: CupyArray,
        dt: CupyArray,
        dE: CupyArray,
        ids: CupyArray,
    ):
        assert flags.device != "cpu", (
            f"Requires Cupy array, but got {type(flags)}."
        )
        assert dt.device != "cpu", f"Requires Cupy array, but got {type(dt)}."
        assert dE.device != "cpu", f"Requires Cupy array, but got {type(dE)}."
        assert ids.device != "cpu", (
            f"Requires Cupy array, but got {type(ids)}."
        )

        # TODO write a kernel that works with gpu kernels
        #  to have a smaller memory footprint.
        flag = np.int32(flag)
        assert flags.dtype == np.int32
        assert dt.dtype == FLOAT
        assert dE.dtype == FLOAT
        assert ids.dtype == INDEX_DTYPE

        select = flags == flag
        order = cp.argsort(select)

        flags[:] = flags[order]
        dt[:] = dt[order]
        dE[:] = dE[order]
        ids[:] = ids[order]

        # Host `int` like the other backends. The device sync is
        # unavoidable: the caller slices the arrays with `n_new`.
        n_new = len(ids) - int(cp.sum(select))
        return n_new

    @staticmethod
    def histogram_sparse(  # NOQA: D102
        x: CupyArray,
        out: CupyArray,
        first_left_cut: float,
        left_cut_distance: float,
        cut_width: float,
        bins_per_profile: int,
        n_active_profiles: int,
        filling_pattern: CupyArray,
        bucket_index_to_memory_index: CupyArray,
    ) -> None:
        assert x.device != "cpu", f"Requires Cupy array, but got {type(x)}."
        assert out.device != "cpu", (
            f"Requires Cupy array, but got {type(out)}."
        )
        assert filling_pattern.device != "cpu", (
            f"Requires Cupy array, but got {type(filling_pattern)}."
        )
        assert bucket_index_to_memory_index.device != "cpu", (
            f"Requires Cupy array, but got {type(bucket_index_to_memory_index)}."
        )

        assert x.dtype == FLOAT
        assert out.dtype == FLOAT
        assert filling_pattern.dtype == np.bool
        assert bucket_index_to_memory_index.dtype == np.int32

        assert x.flags.c_contiguous
        assert out.flags.c_contiguous
        assert filling_pattern.flags.c_contiguous
        assert bucket_index_to_memory_index.flags.c_contiguous

        out[:] = 0
        _histogram_sparse(
            args=(
                x,  # input
                out,  # output
                FLOAT(first_left_cut),  # first_left_cut
                FLOAT(left_cut_distance),  # left_cut_distance
                FLOAT(cut_width),  # cut_width
                np.int32(bins_per_profile),  # bins_per_profile
                np.int32(len(filling_pattern)),  # n_buckets
                INDEX_DTYPE(len(x)),  # n_macroparticles
                filling_pattern,  # input
                bucket_index_to_memory_index,  # input
            ),
            block=block_size,
            grid=grid_size,
        )

    @staticmethod
    def wake_from_pole_residue(
        # read
        profile: CupyArray,
        profile_dts: CupyArray,
        poles: CupyArray,
        residues: CupyArray,
        is_counterrotating_beam: bool,
        counterrotating_pole_signs: CupyArray,
        update_on_bin: CupyArray,
        factor: float,
        # write
        states: CupyArray,
        voltage: CupyArray,
        voltage_threaded: CupyArray,
    ) -> None:
        """
        Apply poles based on the `profile` to generate `voltage`.

        Parameters
        ----------
        profile
            Beam profile histogram.
        profile_dts
            Base for time step, connected to `update_on_bin`.
        poles
            Complex poles of an equivalent circuit model.
        residues
            Complex residues of an equivalent circuit model.
        is_counterrotating_beam
            If true, the current beam is counter-rotating.
        counterrotating_pole_signs
            Array per pole, -1 if the sign of the impedance is flipped
            for a counter-rotating beam.
        update_on_bin
            Index when to trigger an update of dt. For speedup.
            E.g. For profile no.: ``0,0,0,1,1,1,1,2,2,2``
            one needs ``update_on_bin = [0,3,7]``.
        factor
            To convert `profile` to current per bin [A].
        states
            Complex state vector, length ``n_poles + 1``.
            The last element stores ``t_start`` in its real part.
        voltage
            Output voltage, in [V].
        voltage_threaded
            Unused on the CUDA backend (kept for API parity with CPU
            backends); pole contributions are reduced into `voltage`
            directly via atomic adds.
        """
        assert profile.device != "cpu", (
            f"Requires Cupy array, but got {type(profile)}."
        )
        assert profile_dts.device != "cpu", (
            f"Requires Cupy array, but got {type(profile_dts)}."
        )
        assert poles.device != "cpu", (
            f"Requires Cupy array, but got {type(poles)}."
        )
        assert residues.device != "cpu", (
            f"Requires Cupy array, but got {type(residues)}."
        )
        assert counterrotating_pole_signs.device != "cpu", (
            f"Requires Cupy array, but got {type(counterrotating_pole_signs)}."
        )
        assert states.device != "cpu", (
            f"Requires Cupy array, but got {type(states)}."
        )
        assert voltage.device != "cpu", (
            f"Requires Cupy array, but got {type(voltage)}."
        )
        assert update_on_bin.device != "cpu", (
            f"Requires Cupy array, but got {type(update_on_bin)}."
        )

        complex_dtype = np.complex64 if np.float32 == FLOAT else np.complex128
        assert profile.dtype == FLOAT
        assert profile_dts.dtype == FLOAT
        assert voltage.dtype == FLOAT
        assert counterrotating_pole_signs.dtype == FLOAT
        assert poles.dtype == complex_dtype
        assert residues.dtype == complex_dtype
        assert states.dtype == complex_dtype
        assert update_on_bin.dtype == np.int32

        assert profile.flags.c_contiguous
        assert profile_dts.flags.c_contiguous
        assert poles.flags.c_contiguous
        assert residues.flags.c_contiguous
        assert counterrotating_pole_signs.flags.c_contiguous
        assert states.flags.c_contiguous
        assert voltage.flags.c_contiguous
        assert update_on_bin.flags.c_contiguous

        n_bins = int(profile.shape[0])
        n_poles = int(poles.shape[0])
        n_updates = int(update_on_bin.shape[0])
        n_profile_dts = int(profile_dts.shape[0])

        # states has length n_poles + 1; last entry stores t_start.
        assert states.shape[0] == n_poles + 1
        assert residues.shape[0] == n_poles
        assert counterrotating_pole_signs.shape[0] == n_poles
        assert voltage.shape[0] == n_bins

        # Output is reduced across poles via atomicAdd; must start at zero.
        voltage.fill(0)

        if n_poles == 0 or n_bins == 0:
            return

        # View complex arrays as interleaved real/imag float arrays without
        # copying. A C-contiguous complex array maps 1:1 to 2*N reals.
        poles_r = poles.view(FLOAT)
        residues_r = residues.view(FLOAT)
        states_r = states.view(FLOAT)

        # One thread per pole. Each thread runs the full n_bins-long state
        # recurrence sequentially; there is no benefit from oversubscribing.
        MAX_POLES = 128
        threads_per_block = MAX_POLES if n_poles >= MAX_POLES else 32
        blocks_poles = (n_poles + threads_per_block - 1) // threads_per_block

        _wake_from_pole_residue(
            args=(
                profile,
                profile_dts,
                poles_r,
                residues_r,
                np.bool_(is_counterrotating_beam),
                counterrotating_pole_signs,
                update_on_bin,
                FLOAT(factor),
                states_r,
                voltage,
                np.int32(n_bins),
                np.int32(n_poles),
                np.int32(n_updates),
                np.int32(n_profile_dts),
            ),
            block=(threads_per_block, 1, 1),
            grid=(blocks_poles, 1, 1),
        )
        # `t_start` of the next call, set only after every pole thread has
        # read the current one. Queued on the device, no host sync.
        states[-1] = profile_dts[-1]

    @staticmethod
    def music_track(  # NOQA: D102 inherited from `Specials.music_track`
        beam_dt: CupyArray,
        beam_dE: CupyArray,
        induced_voltage: CupyArray,
        parameter_array: CupyArray,
        alpha: float,
        omega_bar: float,
        const: float,
        coeff1: float,
        coeff2: float,
        coeff3: float,
        coeff4: float,
        time_since_last_track: float,
        multiturn: bool,
    ) -> None:
        # TODO 20260629.0 : Fix Notes when implementing CUDA/NUMBA backend
        raise NotImplementedError
