# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""Launches the tiled CUDA kernels of `CudaSpecials.wake_from_pole_residue`."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import cupy as cp  # type: ignore
import numpy as np

from blond.core.backends.backend import INDEX_DTYPE
from blond.core.backends.cuda.gpu_module import FLOAT, gpu_module

if TYPE_CHECKING:  # pragma: no cover
    from cupy.typing import NDArray as CupyArray  # type: ignore

_pole_residue_chunk_maps = gpu_module.get_function("pole_residue_chunk_maps")
_wake_from_pole_residue = gpu_module.get_function("wake_from_pole_residue")
_pole_residue_tile_wake = gpu_module.get_function("pole_residue_tile_wake")
_pole_residue_bin_offsets = gpu_module.get_function("pole_residue_bin_offsets")


# Shape of the pole kernels; must match POLE_TILE, POLE_BLOCK and
# POLE_THREADS in pole_residue.cuh.
_POLE_TILE = 64  # bins per tile, at most
_POLE_BLOCK = 16  # poles per block
_POLE_THREADS = 64  # threads per block
_POLE_WAKE_THREADS = 256  # threads per block of the in-tile wake
_OFFSET_THREADS = 256  # threads per block of the bin offsets
# Most poles whose wake within a tile the kernel builds itself: the first
# block's from its powers, the others' with an exp each, per thread.
_MAX_KERNEL_WAKE_POLES = 2 * _POLE_BLOCK
# Blocks per multiprocessor the pole kernels aim for (tuned on a T400).
_POLE_BLOCKS_PER_MULTIPROCESSOR = 16
# Fewest tiles per time chunk.
_MIN_POLE_CHUNK_TILES = 4
_N_MULTIPROCESSORS = cp.cuda.Device(0).attributes["MultiProcessorCount"]


def pole_chunk_count(
    n_bins: int,
    n_poles: int,
    n_multiprocessors: int = _N_MULTIPROCESSORS,
) -> int:
    """
    Return into how many time chunks the pole kernels split the bins.

    A block holds `_POLE_BLOCK` poles; too few blocks leave the GPU idle,
    so the bins are split into chunks run in parallel, until there are
    enough. Chunks keep at least `_MIN_POLE_CHUNK_TILES` tiles, and stay
    fewer than the square root of the tiles: each chunk first folds the
    maps of all earlier chunks.

    Parameters
    ----------
    n_bins
        Number of bins of the profile.
    n_poles
        Number of poles.
    n_multiprocessors
        Number of streaming multiprocessors of the GPU.

    Returns
    -------
    n_chunks
        Number of chunks, at least 1.
    """
    pole_blocks = -(-n_poles // _POLE_BLOCK)
    target_blocks = _POLE_BLOCKS_PER_MULTIPROCESSOR * n_multiprocessors
    if pole_blocks >= target_blocks:
        return 1
    n_chunks = min(
        -(-target_blocks // pole_blocks),
        n_bins // (_MIN_POLE_CHUNK_TILES * _POLE_TILE),
        math.isqrt(n_bins // _POLE_TILE),
    )
    return max(n_chunks, 1)


def pole_tile_wake(
    poles: CupyArray, residues: CupyArray, bin_dt: float
) -> CupyArray:
    """
    Return the poles' wake within a tile, summed over all poles.

    ``Re sum_p pair_p rho_p d_p^lag`` at every lag below a tile, built in
    one launch: per call, as the poles may change between calls.

    Parameters
    ----------
    poles
        Complex poles, in [rad/s].
    residues
        Complex residues, as for `Specials.wake_from_pole_residue`.
    bin_dt
        Bin width, in [s].

    Returns
    -------
    wake
        The wake by lag, `_POLE_TILE` values.
    """
    # From CuPy's memory pool, so no allocation after the first call.
    wake = cp.empty(_POLE_TILE, dtype=FLOAT)
    _pole_residue_tile_wake(
        args=(
            poles.view(FLOAT),
            residues.view(FLOAT),
            FLOAT(bin_dt),
            np.int32(poles.shape[0]),
            wake,
        ),
        block=(_POLE_WAKE_THREADS, 1, 1),
        grid=(_POLE_TILE, 1, 1),
    )
    return wake


def wake_from_pole_residue_in_chunks(
    profile_time: CupyArray,
    profile: CupyArray,
    carried_charge: CupyArray,
    carried_is_counterrotating: bool,
    state_lag_dt: float,
    carried_lag_dt: float,
    poles: CupyArray,
    residues: CupyArray,
    is_counterrotating_beam: bool,
    counterrotating_pole_signs: CupyArray,
    factor: float,
    bin_dt: float,
    states: CupyArray,
    voltage: CupyArray,
    n_chunks: int,
) -> None:
    """
    Launch the pole-residue kernels with the bins in `n_chunks` chunks.

    See `Specials.wake_from_pole_residue` for every other parameter and
    pole_residue.cuh for the scheme. `voltage` is overwritten.

    Parameters
    ----------
    profile_time
        Bin times, in [s]; a whole number of bins apart. Each is rounded
        to its position in whole bins from the first bin.
    n_chunks
        Number of time chunks, run in parallel; 1 walks all bins in one
        pass.
    """
    n_bins = int(profile.shape[0])
    n_poles = int(poles.shape[0])
    chunk_length = -(-n_bins // n_chunks)
    n_chunks = -(-n_bins // chunk_length)

    # Each block adds its poles' read-outs via atomicAdd; must start at zero.
    voltage.fill(0)
    # The poles' wake within a tile, summed over all poles, at lags below
    # a tile: Re sum_p rho_p pair_p d_p^lag (the counter-rotation flips of
    # injection and read-out cancel). For few poles the kernel builds it
    # itself (None): that saves a launch, which counts on a short profile.
    wake = None
    if n_poles > _MAX_KERNEL_WAKE_POLES:
        wake = pole_tile_wake(poles, residues, bin_dt)
    # From CuPy's memory pool, so no allocation after the first call.
    chunk_maps = cp.empty(max(n_chunks - 1, 1) * n_poles * 4, dtype=FLOAT)

    block = (_POLE_THREADS, 1, 1)
    grid = (-(-n_poles // _POLE_BLOCK), n_chunks, 1)
    # Both kernels start with these arguments; see pole_residue.cuh. Complex
    # arrays are viewed as interleaved real/imag float arrays, no copy.
    # The bins' positions, from CuPy's memory pool.
    bin_offsets = cp.empty(n_bins, dtype=INDEX_DTYPE)
    _pole_residue_bin_offsets(
        args=(profile_time, FLOAT(bin_dt), np.int32(n_bins), bin_offsets),
        block=(_OFFSET_THREADS, 1, 1),
        grid=(
            min(-(-n_bins // _OFFSET_THREADS), 4 * _N_MULTIPROCESSORS),
            1,
            1,
        ),
    )
    shared_args = (
        bin_offsets,
        profile,
        poles.view(FLOAT),
        residues.view(FLOAT),
        counterrotating_pole_signs,
        np.bool_(is_counterrotating_beam),
        np.bool_(carried_is_counterrotating),
        carried_charge,
        FLOAT(carried_lag_dt),
        FLOAT(factor),
        FLOAT(bin_dt),
        np.int32(n_bins),
        np.int32(n_poles),
        np.int32(chunk_length),
        np.int32(n_chunks),
        chunk_maps,
    )
    if n_chunks > 1:
        _pole_residue_chunk_maps(args=shared_args, block=block, grid=grid)
    _wake_from_pole_residue(
        args=(
            *shared_args,
            wake,
            FLOAT(state_lag_dt),
            states.view(FLOAT),
            voltage,
        ),
        block=block,
        grid=grid,
    )
