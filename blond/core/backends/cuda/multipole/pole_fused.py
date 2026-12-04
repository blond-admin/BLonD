# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""
Prototype: the GEMM far field of `pole_gemm` fused into one kernel pass.

Same contract and result as `CudaNoParitySpecials.wake_from_pole_residue_gemm`
(and so `Specials.wake_from_pole_residue`), on the same tiles and with the
same tables, but Z and Y never leave shared memory; see pole_fused.cuh.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cupy as cp  # type: ignore
import numpy as np

from blond.core.backends.cuda.gpu_module import FLOAT, gpu_module
from blond.core.backends.cuda.multipole.pole_gemm import (
    _GEMM_THREADS,
    _GEMM_TILE_LENGTHS,
    _blocks,
    _gemm_rotation,
    _gemm_slab,
    _GemmRotation,
    _planar,
    _pole_gemm_handover,
    _pole_gemm_prep,
    _pole_gemm_scan_stitch,
    _pole_gemm_set_call,
)

if TYPE_CHECKING:  # pragma: no cover
    from cupy.typing import NDArray as CupyArray  # type: ignore
    from numpy.typing import NDArray as NumpyArray

_pole_fused_carried = gpu_module.get_function("pole_fused_carried")

# FUSED_* in pole_fused.cuh.
_FUSED_THREADS = 256
_FUSED_POLES = 32
_FUSED_COLS = 64
_FUSED_ZS = _FUSED_COLS + 4
_FUSED_FS = _FUSED_COLS + 4
_FUSED_MAX_TYPES = 4
_FUSED_CS = 6 * _FUSED_POLES + 2
_FUSED_PHASES = 8
#: The phases of `PoleFusedPlan.phase_cycles`.
FUSED_PHASE_NAMES = (
    "setup",
    "wait_f",
    "gemm_z",
    "scan",
    "wait_e",
    "gemm_v",
    "write",
)
# Bins per chunk (a block): the read-outs are one 16 x 16 warp tile per
# warp, so at most 8 * 256.
_FUSED_CHUNK_BINS = (2048, 1024, 512)
# The (K, B) instantiated by FUSED_INSTANCE in pole_fused.cuh.
_FUSED_SHAPES = frozenset(
    {
        (16, 128),
        (16, 64),
        (16, 32),
        (32, 64),
        (32, 32),
        (32, 16),
        (64, 32),
        (64, 16),
        (128, 16),
    }
)
_DEVICE = cp.cuda.runtime.getDeviceProperties(0)
_SMEM_OPTIN = _DEVICE["sharedMemPerBlockOptin"]
_SMEM_PER_SM = _DEVICE["sharedMemPerMultiprocessor"]
_N_SM = _DEVICE["multiProcessorCount"]


def fused_mma_selftest(seed: int = 0) -> float:
    """
    Largest relative error of the fused kernels' warp MMA on this GPU.

    `pole_fused_mma_selftest` computes a 16 x 36 by 36 x 32 product with
    the fragment layouts the fused passes use (m16n8k16 and m16n8k4 on
    sm_90, m8n8k4 on sm_80, FMAs before); this compares it to NumPy.
    """
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(16, 36))
    b = rng.normal(size=(36, 32))
    c = cp.zeros((16, 32))
    gpu_module.get_function("pole_fused_mma_selftest")(
        (1,), (128,), (cp.asarray(a), cp.asarray(b), c)
    )
    expected = a @ b
    return float(
        np.max(np.abs(cp.asnumpy(c) - expected)) / np.max(np.abs(expected))
    )


@functools.cache
def _fused_kernels(k: int, b: int) -> tuple:
    """The reduce and write kernels of tiles of `k` bins, `b` per chunk."""
    return (
        gpu_module.get_function(f"pole_fused_reduce_k{k}_b{b}"),
        gpu_module.get_function(f"pole_fused_write_k{k}_b{b}"),
    )


def _fused_smem_bytes(k: int, b: int, split: bool, n_types_smem: int) -> int:
    """Shared memory of a block (pole_fused.cuh), in bytes."""
    hs = (k + 1 + 3) & ~3
    skb = max(b // 8, 4)
    skew = 2 * (b // skb)
    wf = hs * _FUSED_FS
    we = _FUSED_COLS * (k + 4)
    w_size = wf + we if split else max(wf, we)
    doubles = (
        b * hs
        + skew
        + b * _FUSED_ZS
        + skew
        + w_size
        + k
        + 2 * n_types_smem * _FUSED_CS
    )
    return 8 * doubles + 4 * (b + b // skb)


def _fused_chunk(
    k: int, smem_limit: int, n_types_smem: int
) -> tuple[int, bool, int] | None:
    """
    Tiles per chunk, separate F and E buffers, and the shared memory.

    The largest chunk that fits, with F and E in their own buffers (so
    that they are loaded ahead) if it can.
    """
    for chunk_bins in _FUSED_CHUNK_BINS:
        b = chunk_bins // k
        if (k, b) not in _FUSED_SHAPES:
            continue
        for split in (True, False):
            smem = _fused_smem_bytes(k, b, split, n_types_smem)
            if smem <= smem_limit:
                return b, split, smem
    return None


def _fused_tiling(offsets, run_starts, run_lengths, smem_limit: int):
    """
    The tiles: the longest tile length dividing every run but the last.

    Of those whose chunk fits the shared memory: (K, each tile's first
    bin, its offset, the step types' gaps, each step's type, the types
    in shared memory, `_fused_chunk`), or None.
    """
    for k in _GEMM_TILE_LENGTHS:
        if not np.all(run_lengths[:-1] % k == 0):
            continue
        first = np.concatenate(
            [
                np.arange(s, s + n, k)
                for s, n in zip(run_starts, run_lengths, strict=True)
            ]
        )
        starts = offsets[first]
        gaps = starts[1:] - starts[:-1] - k
        type_gaps, type_ids = np.unique(gaps, return_inverse=True)
        n_types = len(type_gaps)
        n_types_smem = n_types if n_types <= _FUSED_MAX_TYPES else 0
        chunk = _fused_chunk(k, smem_limit, n_types_smem)
        if chunk is not None:
            return k, first, starts, type_gaps, type_ids, n_types_smem, chunk
    return None


@dataclass(frozen=True, eq=False)
class _FusedWorkspace:
    state_re: CupyArray
    state_im: CupyArray
    carry_re: CupyArray
    carry_im: CupyArray
    carried_re: CupyArray
    carried_im: CupyArray
    # [chunks, poles]: each chunk's end state from zero, and true start.
    end_re: CupyArray
    end_im: CupyArray
    start_re: CupyArray
    start_im: CupyArray
    # [Y_re | Y_im | h] of the last tile, for the hand-over.
    last_row: CupyArray
    call: CupyArray


@dataclass(eq=False)
class PoleFusedPlan:
    """Grid, tables and workspace of `wake_from_pole_residue_fused`."""

    n_bins: int
    n_tiles: int
    n_poles: int
    tile_length: int
    chunk_tiles: int
    n_chunks: int
    smem_bytes: int
    split: bool
    n_types_smem: int
    n_slices: int
    groups_per_slice: int
    kernels: tuple
    bin_dt: float
    last_tile_length: int
    second_start: int
    gather: CupyArray
    type_ids: CupyArray
    pole_dt: CupyArray
    pair: CupyArray
    signs: CupyArray
    step: tuple[CupyArray, CupyArray]
    own: tuple[CupyArray, CupyArray]
    last: tuple[CupyArray, CupyArray]
    advance: tuple[CupyArray, CupyArray]
    carried_advance: tuple[CupyArray, CupyArray]
    # per chunk and pole, the propagator over the chunk's steps
    prop: tuple[CupyArray, CupyArray]
    stitch_lanes: int
    by_rotation: dict[bool, _GemmRotation]
    workspace: _FusedWorkspace
    use_graph: bool = True
    graphs: dict[bool, cp.cuda.graph.Graph] = field(default_factory=dict)
    # [pass (reduce, write), slice * n_chunks + chunk, phase]: clock64
    # cycles per block, if profiling (`enable_phase_profile`)
    phase_cycles: CupyArray | None = None


def enable_phase_profile(plan: PoleFusedPlan) -> CupyArray:
    """Make each call record the blocks' cycles per phase (dev tools)."""
    plan.phase_cycles = cp.zeros(
        (2, plan.n_slices * plan.n_chunks, _FUSED_PHASES), dtype=np.int64
    )
    plan.graphs.clear()
    return plan.phase_cycles


def pole_fused_plan(
    bin_offsets: NumpyArray,
    poles: CupyArray,
    residues: CupyArray,
    counterrotating_pole_signs: CupyArray,
    bin_dt: float,
    use_graph: bool = True,
    smem_limit: int = _SMEM_OPTIN,
    n_slices: int | None = None,
) -> PoleFusedPlan | None:
    """
    Plan the fused far field, as `pole_tile_gemm_plan` (any pole count).

    None if the runs of contiguous bins, but the last, share no tile
    length, or no chunk of the tiles fits `smem_limit` bytes. The poles
    are cut into `n_slices` slices of groups, each its own block per
    chunk; by default as many as fill the GPU's SMs.
    """
    offsets = np.asarray(bin_offsets, dtype=np.int64)
    offsets = offsets - offsets[0]
    n_bins = len(offsets)
    breaks = np.flatnonzero(np.diff(offsets) != 1) + 1
    run_starts = np.concatenate(([0], breaks))
    run_lengths = np.diff(np.concatenate((run_starts, [n_bins])))
    if len(poles) == 0:
        return None
    tiling = _fused_tiling(offsets, run_starts, run_lengths, smem_limit)
    if tiling is None:
        return None
    k, first, starts, type_gaps, type_ids, n_types_smem, chunk = tiling
    chunk_tiles, split, smem_bytes = chunk
    n_tiles = len(first)
    assert np.array_equal(first, np.arange(n_tiles) * k)
    halo = np.full(n_tiles, n_bins)
    adjacent = offsets[first[1:] - 1] + 1 == starts[1:]
    halo[1:][adjacent] = first[1:][adjacent] - 1
    columns = first[:, None] + np.arange(k)[None, :]
    columns[columns >= np.append(first[1:], n_bins)[:, None]] = n_bins

    poles = cp.ascontiguousarray(poles, dtype=np.complex128)
    signs = cp.ascontiguousarray(counterrotating_pole_signs, dtype=FLOAT)
    n_poles = len(poles)
    pole_dt = poles * bin_dt
    pair = cp.ascontiguousarray(2.0 - (poles.imag == 0), dtype=FLOAT)
    powers = cp.exp(cp.arange(k + 1)[:, None] * pole_dt[None, :])
    type_gaps = cp.asarray(type_gaps, dtype=FLOAT)[:, None]
    step = cp.exp((type_gaps + k) * pole_dt[None, :])
    own = cp.exp(type_gaps * pole_dt[None, :])
    last = cp.where(
        type_gaps > 0, cp.exp((type_gaps - 1) * pole_dt[None, :]), 0.0
    )
    wake = cp.asnumpy((powers[:k] * (residues * pair)[None, :]).sum(1))
    lag = np.arange(k)[None, :] - np.arange(k + 1)[:, None] - 1
    toeplitz = cp.asarray(
        np.where(lag >= 0, wake.real[np.clip(lag, 0, k - 1)], 0),
        dtype=FLOAT,
    )
    last_tile_length = n_bins - int(first[-1])
    n_chunks = -(-n_tiles // chunk_tiles)
    slab = _gemm_slab(0, n_tiles, chunk_tiles, n_chunks, starts, pole_dt)
    n_groups = -(-n_poles // _FUSED_POLES)
    if n_slices is None:
        per_sm = max(1, min(2, _SMEM_PER_SM // (smem_bytes + 1024)))
        n_slices = max(1, -(-_N_SM * per_sm // n_chunks))
    groups_per_slice = -(-n_groups // min(n_groups, max(1, n_slices)))
    n_slices = -(-n_groups // groups_per_slice)

    def per_pole(rows: int = 1) -> CupyArray:
        return cp.zeros((rows, n_poles) if rows > 1 else n_poles, dtype=FLOAT)

    workspace = _FusedWorkspace(
        state_re=per_pole(),
        state_im=per_pole(),
        carry_re=per_pole(),
        carry_im=per_pole(),
        carried_re=per_pole(),
        carried_im=per_pole(),
        end_re=per_pole(n_chunks),
        end_im=per_pole(n_chunks),
        start_re=per_pole(n_chunks),
        start_im=per_pole(n_chunks),
        last_row=cp.zeros(2 * n_poles + k + 1, dtype=FLOAT),
        call=cp.zeros(8, dtype=np.uint64),
    )
    kernels = _fused_kernels(k, chunk_tiles)
    for kernel in kernels:
        kernel.max_dynamic_shared_size_bytes = max(
            kernel.max_dynamic_shared_size_bytes, smem_bytes
        )
    return PoleFusedPlan(
        n_bins=n_bins,
        n_tiles=n_tiles,
        n_poles=n_poles,
        tile_length=k,
        chunk_tiles=chunk_tiles,
        n_chunks=n_chunks,
        smem_bytes=smem_bytes,
        split=split,
        n_types_smem=n_types_smem,
        n_slices=n_slices,
        groups_per_slice=groups_per_slice,
        kernels=kernels,
        bin_dt=bin_dt,
        last_tile_length=last_tile_length,
        second_start=int(starts[1]) if n_tiles > 1 else 0,
        gather=cp.asarray(
            np.concatenate((halo[:, None], columns), axis=1), dtype=np.int64
        ),
        type_ids=cp.asarray(np.append(type_ids, -1), dtype=np.int32),
        pole_dt=pole_dt,
        pair=pair,
        signs=signs,
        step=_planar(step),
        own=_planar(own),
        last=_planar(last),
        advance=_planar(powers[last_tile_length]),
        carried_advance=_planar(cp.exp(pole_dt * int(offsets[-1]))),
        prop=slab.prop,
        stitch_lanes=slab.stitch_lanes,
        by_rotation={
            rotation: _gemm_rotation(
                pair,
                signs,
                residues,
                powers,
                toeplitz,
                last_tile_length,
                rotation,
            )
            for rotation in (False, True)
        },
        workspace=workspace,
        use_graph=use_graph,
    )


def _fused_launches(
    plan: PoleFusedPlan, is_counterrotating_beam: bool
) -> None:
    """A call's launches; the changing arguments come from the call block."""
    k, n_poles, n_bins = plan.tile_length, plan.n_poles, plan.n_bins
    rotation = plan.by_rotation[is_counterrotating_beam]
    ws = plan.workspace
    block = (_GEMM_THREADS, 1, 1)
    pole_blocks = (_blocks(n_poles, _GEMM_THREADS),)
    n_poles_arg = np.int32(n_poles)
    # per pole: the carried charge, the incoming state and its injection
    _pole_gemm_prep(
        pole_blocks,
        block,
        (
            ws.call,
            plan.gather,
            np.int32(n_bins),
            np.int32(0),
            np.int32(0),
            np.int32(k),
            ws.last_row,
            np.int32(0),
            np.int32(0),
            n_poles_arg,
            plan.pole_dt,
            plan.pair,
            plan.signs,
            FLOAT(plan.second_start - 1),
            ws.state_re,
            ws.state_im,
            ws.carry_re,
            ws.carry_im,
            ws.carried_re,
            ws.carried_im,
        ),
    )
    common = (
        ws.call,
        plan.gather,
        np.int32(n_bins),
        np.int32(plan.n_tiles),
        n_poles_arg,
        rotation.f,
        rotation.e,
        plan.type_ids,
        *plan.step,
        *plan.own,
        *plan.last,
        rotation.injection,
        ws.carry_re,
        ws.carry_im,
    )
    grid = (plan.n_chunks, plan.n_slices)
    fused_block = (_FUSED_THREADS, 1, 1)
    layout = (
        np.int32(plan.split),
        np.int32(plan.n_types_smem),
        np.int32(plan.groups_per_slice),
    )
    if plan.phase_cycles is None:
        prof = (np.uint64(0), np.uint64(0))
    else:
        prof = (plan.phase_cycles[0], plan.phase_cycles[1])
    reduce, write = plan.kernels
    reduce(
        grid,
        fused_block,
        (*common, ws.end_re, ws.end_im, ws.last_row, *layout, prof[0]),
        shared_mem=plan.smem_bytes,
    )
    _pole_gemm_scan_stitch(
        (_blocks(n_poles * plan.stitch_lanes, _GEMM_THREADS),),
        block,
        (
            ws.end_re,
            ws.end_im,
            *plan.prop,
            np.int32(plan.n_chunks),
            n_poles_arg,
            np.int32(plan.stitch_lanes),
            ws.state_re,
            ws.state_im,
            ws.start_re,
            ws.start_im,
        ),
    )
    write(
        grid,
        fused_block,
        (*common, ws.start_re, ws.start_im, ws.last_row, *layout, prof[1]),
        shared_mem=plan.smem_bytes,
    )
    n_carried_bins = min(k - 1, n_bins - 1)
    if n_carried_bins > 0:
        _pole_fused_carried(
            (n_carried_bins,),
            block,
            (
                np.int32(k),
                n_poles_arg,
                ws.carried_re,
                ws.carried_im,
                rotation.e,
                ws.call,
            ),
        )
    _pole_gemm_handover(
        pole_blocks,
        block,
        (
            ws.last_row,
            np.int32(2 * n_poles + k + 1),
            np.int32(0),
            np.int32(2 * n_poles),
            np.int32(plan.last_tile_length),
            n_poles_arg,
            rotation.m_re,
            rotation.m_im,
            *plan.advance,
            np.int32(plan.n_tiles == 1),
            ws.carried_re,
            ws.carried_im,
            *plan.carried_advance,
            ws.call,
        ),
    )


def wake_from_pole_residue_fused(
    plan: PoleFusedPlan,
    profile: CupyArray,
    carried_charge: CupyArray,
    carried_is_counterrotating: bool,
    state_lag_dt: float,
    carried_lag_dt: float,
    is_counterrotating_beam: bool,
    factor: float,
    states: CupyArray,
    voltage: CupyArray,
) -> None:
    """`wake_from_pole_residue_gemm`, fused; same arguments and result."""
    assert profile.shape[0] == plan.n_bins
    assert voltage.shape[0] == plan.n_bins
    assert states.dtype == np.complex128
    _pole_gemm_set_call(
        (1,),
        (1,),
        (
            plan.workspace.call,
            profile,
            carried_charge,
            states,
            voltage,
            FLOAT(factor),
            FLOAT(carried_lag_dt / plan.bin_dt - 1.0),
            FLOAT(state_lag_dt / plan.bin_dt),
            np.int32(carried_is_counterrotating),
        ),
    )
    if not plan.use_graph:
        _fused_launches(plan, is_counterrotating_beam)
        return
    graph = plan.graphs.get(is_counterrotating_beam)
    if graph is None:
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            stream.begin_capture()
            try:
                _fused_launches(plan, is_counterrotating_beam)
            finally:
                graph = stream.end_capture()
        graph.upload(cp.cuda.get_current_stream())
        plan.graphs[is_counterrotating_beam] = graph
    graph.launch(cp.cuda.get_current_stream())


__all__ = [
    "FUSED_PHASE_NAMES",
    "PoleFusedPlan",
    "enable_phase_profile",
    "fused_mma_selftest",
    "pole_fused_plan",
    "wake_from_pole_residue_fused",
]
