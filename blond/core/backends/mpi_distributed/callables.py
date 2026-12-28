# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""Functions to interface with MPI distributed arrays."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from blond.core.backends.mpi_distributed.helpers import (
    MPI,
    mpi_cuda_aware,
    mpi_is_distributed,
)
from blond.generals.cupy_.no_cupy_import import copy_to_cpu, is_cupy_array

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Sequence

    from cupy.typing import NDArray as CupyArray  # type: ignore
    from numpy.typing import NDArray as NumpyArray

    from blond.core.backends.mpi_distributed.distributed_array import (
        DistributedArray,
    )

from blond.core.backends.backend import backend
from blond.core.backends.flags import BeamFlags


def global_reduce(*local_values: float, op: str = "SUM") -> NumpyArray:
    """
    Reduce a few per-rank scalars over all MPI ranks in one collective.

    The values travel as one float64 buffer, not as pickled Python
    objects: one `Allreduce` instead of a length and a payload each.
    float64 holds any count up to 2**53 exactly.

    Parameters
    ----------
    *local_values
        The values on this rank.
    op
        Name of the MPI reduction, e.g. ``"SUM"``, ``"MIN"`` or ``"MAX"``.

    Returns
    -------
    global_values
        The reduced values, or `local_values` without MPI.
    """
    buffer = np.array(local_values, dtype=np.float64)
    if mpi_is_distributed():
        MPI.COMM_WORLD.Allreduce(MPI.IN_PLACE, buffer, op=getattr(MPI, op))
    return buffer


# Page-locked host buffers for `global_sum_array`, one per array shape
# and dtype; reused every turn, and copies from/to them are ~2x faster.
_PINNED_HOST_BUFFERS: dict[tuple, NumpyArray] = {}


def _pinned_host_buffer(like: CupyArray) -> NumpyArray:
    """
    Return a reusable page-locked host array shaped like `like`.

    Parameters
    ----------
    like
        CuPy array whose shape and dtype the buffer gets.

    Returns
    -------
    buffer
        Host array in pinned memory, shared by every call with the same
        shape and dtype.
    """
    key = (like.shape, like.dtype.str)
    buffer = _PINNED_HOST_BUFFERS.get(key)
    if buffer is None:
        import cupy as cp  # only reached for CuPy arrays

        memory = cp.cuda.alloc_pinned_memory(like.nbytes)
        buffer = np.frombuffer(memory, like.dtype, like.size)
        buffer = buffer.reshape(like.shape)
        _PINNED_HOST_BUFFERS[key] = buffer
    return buffer


def global_sum_array(
    local_array: NumpyArray | CupyArray,
) -> NumpyArray | CupyArray:
    """
    Sum a per-rank array element-wise over all MPI ranks, in place.

    By default a CuPy array is summed via a pinned host copy: handing
    device memory to an MPI library that is not CUDA-aware crashes or
    gives wrong sums. With `BLOND_MPI_CUDA_AWARE=True`, MPI gets the
    device memory directly, which skips both copies.

    Parameters
    ----------
    local_array
        The contiguous array on this rank; overwritten with the sum.

    Returns
    -------
    global_array
        `local_array`, now holding the sum over all ranks.
    """
    if not mpi_is_distributed():
        return local_array
    assert local_array.flags.c_contiguous, "MPI needs a contiguous buffer"
    if not is_cupy_array(local_array):
        MPI.COMM_WORLD.Allreduce(MPI.IN_PLACE, local_array, op=MPI.SUM)
    elif mpi_cuda_aware():
        import cupy as cp  # only reached for CuPy arrays

        # MPI cannot see CuPy's queued kernels: wait until the array
        # is written before MPI reads it.
        cp.cuda.get_current_stream().synchronize()
        MPI.COMM_WORLD.Allreduce(MPI.IN_PLACE, local_array, op=MPI.SUM)
    else:
        host_array = _pinned_host_buffer(local_array)
        local_array.get(out=host_array)  # blocking: waits for the kernels
        MPI.COMM_WORLD.Allreduce(MPI.IN_PLACE, host_array, op=MPI.SUM)
        local_array.set(host_array)
    return local_array


class PhaseSpaceStatistics(NamedTuple):
    """
    First- and second-order statistics of a beam or of its buckets.

    Each field is a number for a whole beam, and an array with one entry
    per listed bucket from :func:`phase_space_statistics_per_bucket`.
    Without particles every field but `n_macroparticles` is NaN.
    """

    n_macroparticles: int | NumpyArray
    """Number of macro-particles, over all processes."""
    mean_dt: float | NumpyArray
    """Mean of ``dt``, in [s]."""
    mean_dE: float | NumpyArray
    """Mean of ``dE``, in [eV]."""
    sigma_dt: float | NumpyArray
    """RMS size of ``dt``, in [s]."""
    sigma_dE: float | NumpyArray
    """RMS size of ``dE``, in [eV]."""
    rms_emittance: float | NumpyArray
    """RMS emittance, in [s eV]."""


def _statistics_from_sums(
    n: NumpyArray,
    sums: NumpyArray,
    dt_offset: float | NumpyArray,
    dE_offset: float,
) -> tuple[NumpyArray, ...]:
    """
    Turn phase-space sums into means, RMS sizes and emittance.

    Parameters
    ----------
    n
        Number of particles, one entry per row.
    sums
        One row per beam or bucket: the sums of ``x``, ``y``, ``x**2``,
        ``y**2`` and ``x * y`` for ``x = dt - dt_offset`` and
        ``y = dE - dE_offset``.
    dt_offset
        Offset of ``dt`` the sums were taken with, in [s].
    dE_offset
        Offset of ``dE`` the sums were taken with, in [eV].

    Returns
    -------
    statistics
        ``(mean_dt, mean_dE, sigma_dt, sigma_dE, rms_emittance)``, NaN
        in rows without particles.
    """
    # 1/0 = inf and inf * 0 = NaN: no particles, no statistics
    with np.errstate(divide="ignore", invalid="ignore"):
        x, y, xx, yy, xy = (sums * (1.0 / n)[:, None]).T
        # Rounding can push these slightly below 0, e.g. the determinant
        # of a zero-emittance beam. `np.maximum` keeps NaN.
        variance_dt = np.maximum(xx - x**2, 0.0)
        variance_dE = np.maximum(yy - y**2, 0.0)
        determinant = variance_dt * variance_dE - (xy - x * y) ** 2
        return (
            dt_offset + x,
            dE_offset + y,
            np.sqrt(variance_dt),
            np.sqrt(variance_dE),
            np.sqrt(np.maximum(determinant, 0.0)),
        )


def phase_space_statistics(
    dt: DistributedArray, dE: DistributedArray
) -> PhaseSpaceStatistics:
    """
    Calculate means, RMS sizes and emittance of a beam together.

    Parameters
    ----------
    dt
        The beam time coordinates, in [s].
    dE
        The beam energy coordinates, in [eV].

    Returns
    -------
    statistics
        The statistics of all particles on all processes.

    Notes
    -----
    ``mean(x**2) - mean(x)**2`` cancels catastrophically when the bunch
    is far from ``x = 0`` compared to its size. The sums are therefore
    taken relative to the first particle of the beam (the average of the
    first ones, with several processes). If that one turns out to be a
    stray, more than 10 RMS sizes from the mean, a second pass takes
    them relative to the mean.
    """
    n = dt.global_size
    if n == 0:
        return PhaseSpaceStatistics(0, *(float("nan"),) * 5)
    dt_local, dE_local = dt.array_local, dE.array_local
    if len(dt_local) > 0:
        first = (float(dt_local[0]), float(dE_local[0]), 1.0)
    else:  # another process has particles
        first = (0.0, 0.0, 0.0)
    dt_offset, dE_offset, n_first = global_reduce(*first)
    dt_offset, dE_offset = dt_offset / n_first, dE_offset / n_first

    for _ in range(2):
        sums = global_reduce(
            *backend.specials.phase_space_sums(
                dt_local, dE_local, dt_offset, dE_offset
            )
        )
        statistics = _statistics_from_sums(
            np.array([float(n)]), sums[None, :], dt_offset, dE_offset
        )
        mean_dt, mean_dE, sigma_dt, sigma_dE, emittance = (
            float(value[0]) for value in statistics
        )
        if (
            abs(mean_dt - dt_offset) <= 10 * sigma_dt
            and abs(mean_dE - dE_offset) <= 10 * sigma_dE
        ):
            break
        dt_offset, dE_offset = mean_dt, mean_dE
    return PhaseSpaceStatistics(
        n, mean_dt, mean_dE, sigma_dt, sigma_dE, emittance
    )


def bucket_slot_table(
    filled_buckets: Sequence[int],
) -> tuple[NumpyArray | CupyArray, int]:
    """
    Prepare the bucket lookup of :func:`phase_space_statistics_per_bucket`.

    Parameters
    ----------
    filled_buckets
        The bucket numbers to take statistics of, counted from 0,
        without repetition.

    Returns
    -------
    bucket_slots
        For each bucket up to the last filled one its position in
        `filled_buckets`, or -1; on the device of the active backend.
    n_slots
        Number of filled buckets.
    """
    buckets = np.asarray(filled_buckets)
    if buckets.ndim != 1 or buckets.size == 0:
        raise ValueError("`filled_buckets` must list at least one bucket.")
    if not np.issubdtype(buckets.dtype, np.integer) or np.min(buckets) < 0:
        raise ValueError("`filled_buckets` must be integers >= 0.")
    if np.unique(buckets).size != buckets.size:
        raise ValueError("`filled_buckets` must not repeat a bucket.")
    slots = np.full(int(np.max(buckets)) + 1, -1, dtype=np.int32)
    slots[buckets] = np.arange(buckets.size, dtype=np.int32)
    return backend.array(slots, dtype=np.int32), int(buckets.size)


def phase_space_statistics_per_bucket(  # noqa: PLR0913
    dt: DistributedArray,
    dE: DistributedArray,
    bucket_slots: NumpyArray | CupyArray,
    n_slots: int,
    t_start: float,
    t_bucket: float,
) -> tuple[PhaseSpaceStatistics, int]:
    """
    Calculate the statistics of each filled bucket in one pass.

    Parameters
    ----------
    dt
        The beam time coordinates, in [s].
    dE
        The beam energy coordinates, in [eV].
    bucket_slots
        Lookup table of the filled buckets, see :func:`bucket_slot_table`.
    n_slots
        Number of filled buckets.
    t_start
        Start of bucket 0, in [s].
    t_bucket
        Length of a bucket, in [s].

    Returns
    -------
    statistics
        Arrays with one entry per filled bucket, in the order the
        buckets were listed in.
    n_outside
        Number of particles outside the filled buckets.

    Notes
    -----
    ``dt`` is taken relative to the centre of the bucket, ``dE`` as it
    is: ``sigma_dE`` loses digits if the mean of ``dE`` in a bucket
    exceeds its spread by many orders of magnitude.
    """
    sums = global_sum_array(
        backend.specials.phase_space_sums_per_bucket(
            dt.array_local,
            dE.array_local,
            bucket_slots,
            n_slots,
            t_start,
            t_bucket,
        )
    )
    slots = copy_to_cpu(bucket_slots)
    centres = np.empty(n_slots)
    centres[slots[slots >= 0]] = np.flatnonzero(slots >= 0) + 0.5
    n = sums[:n_slots, 0]
    statistics = _statistics_from_sums(
        n, sums[:n_slots, 1:], t_start + centres * t_bucket, 0.0
    )
    return (
        PhaseSpaceStatistics(n.astype(np.int64), *statistics),
        int(sums[n_slots, 0]),
    )


def rms_emittance(dt: DistributedArray, dE: DistributedArray) -> float:
    """
    Calculate the Root-Mean-Square emittance of the beam.

    Parameters
    ----------
    dt
        The beam time coordinates, in [s].
    dE
        The beam energy coordinates, in [eV].

    Returns
    -------
    rms_emittance
        The Root-Mean-Square emittance in [s eV] of the beam.
    """
    return float(phase_space_statistics(dt=dt, dE=dE).rms_emittance)


def count_active_macroparticles(flags: DistributedArray) -> int:
    """
    Count the macro-particles flagged as active across all processes.

    Parameters
    ----------
    flags
        The beam macro-particle flags.

    Returns
    -------
    n_active_macroparticles
        Number of macro-particles with the flag
        ``BeamFlags.ACTIVE``.
    """
    local_count = backend.specials.count_flag(
        flags.array_local, BeamFlags.ACTIVE.value
    )
    return int(global_reduce(local_count)[0])
