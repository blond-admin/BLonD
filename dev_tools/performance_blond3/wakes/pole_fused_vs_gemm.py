"""The fused far field against the GEMM path and the tiled kernel (prototype).

On an LHC-like grid (bunches of 32 bins every 800 bins), per pole count:

1. checks that `wake_from_pole_residue_fused` gives the tiled kernel's
   (and, from 20 poles on, the GEMM path's) voltage, so that the FP64
   tensor-core path of sm_80+ GPUs is verified where it runs;
2. times every far field per call, and cuFFT on the dense grid over the
   same span as the reference, up to ``--max-exponent`` (2**e bunches);
3. ``phase_profile``: the fused passes' clock64 cycles per block in each
   phase (waiting for F, first GEMM, scan, waiting for E, read-out GEMM).

    python dev_tools/performance_blond3/wakes/pole_fused_vs_gemm.py \
        --max-exponent 18 --out fused.json

With ``--ncu-case P N`` it only runs the fused far field of P poles and
N bunches three times, without graphs, for Nsight Compute to profile:

    ncu -k regex:pole_fused_ --launch-skip 2 --launch-count 2 --set full \
        python .../pole_fused_vs_gemm.py --ncu-case 1000 32768
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import cupy as cp
import numpy as np

BINS_PER_BUNCH = 32
BUNCH_SPACING_BINS = 800
BIN_DT = 25e-9 / BUNCH_SPACING_BINS
POLE_COUNTS = (1, 100, 1000)
MAX_CALL_S = 1.0
MIN_TOTAL_S = 0.3
MIN_REPEATS = 3
CHECK_BUNCHES = (1, 3, 64, 1000)
#: (poles, bunches) of `phase_profile`: the GPU full of chunks, and few
#: chunks (poles in slices).
PHASE_CASES = ((1000, 2**15), (100, 2**15), (1000, 2**6))
#: The largest relative deviation (to the largest voltage) accepted.
CHECK_TOLERANCE = 1e-9


def sparse_offsets(n_bunches: int) -> np.ndarray:
    """Positions of the bins of ``n_bunches`` bunches, in whole bins."""
    starts = np.arange(n_bunches) * BUNCH_SPACING_BINS
    return (starts[:, None] + np.arange(BINS_PER_BUNCH)).ravel()


def make_poles(n_poles: int, seed: int = 0):
    """Resonator-like poles from 0.1 to 5 GHz, Q from 0.6 to 3e4."""
    rng = np.random.default_rng(seed)
    frequency = rng.uniform(1e8, 5e9, n_poles)
    quality = 10 ** rng.uniform(-0.2, 4.5, n_poles)
    poles = -2 * np.pi * frequency / (2 * quality) + 2j * np.pi * frequency
    residues = rng.normal(size=n_poles) + 1j * rng.normal(size=n_poles)
    return poles, residues


class Case:
    """The far fields of one grid and set of poles, ready to call."""

    def __init__(self, n_bunches: int, n_poles: int):
        from blond.core.backends.cuda.callables import CudaSpecials
        from blond.core.backends.cuda.multipole import pole_fused

        self.specials = CudaSpecials
        self.pole_fused = pole_fused
        self.offsets = sparse_offsets(n_bunches)
        n_bins = len(self.offsets)
        poles, residues = make_poles(n_poles)
        self.poles = cp.asarray(poles, dtype=np.complex128)
        self.residues = cp.asarray(residues, dtype=np.complex128)
        self.signs = cp.ones(n_poles)
        self.profile = cp.asarray(np.random.default_rng(1).random(n_bins))
        self.profile_time = cp.asarray(self.offsets * BIN_DT)
        self.voltage = cp.zeros(n_bins)
        self.states = cp.zeros(n_poles, dtype=np.complex128)
        self.plans: dict[str, object] = {}

    def common(self) -> dict:
        """The arguments every far field takes."""
        return {
            "profile": self.profile,
            "carried_charge": cp.zeros(1),
            "carried_is_counterrotating": False,
            "state_lag_dt": 0.0,
            "carried_lag_dt": BIN_DT,
            "is_counterrotating_beam": False,
            "factor": 1.0,
            "states": self.states,
            "voltage": self.voltage,
        }

    def call(self, kernel: str):
        """``kernel``'s call, or None if it has no plan for this grid."""
        plan_args = {
            "bin_offsets": self.offsets.astype(np.int64),
            "poles": self.poles,
            "residues": self.residues,
            "counterrotating_pole_signs": self.signs,
            "bin_dt": BIN_DT,
        }
        if kernel == "cuda_gemm":
            plan = self.specials.no_parity.pole_tile_gemm_plan(**plan_args)
            if plan is None:
                return None
            gemm = self.specials.no_parity.wake_from_pole_residue_gemm
            return lambda: gemm(plan=plan, **self.common())
        if kernel == "cuda_fused":
            plan = self.fused_plan()
            if plan is None:
                return None
            return self.fused_call(plan)
        assert kernel == "cuda"
        threaded = cp.zeros((1, len(self.offsets)))
        return lambda: self.specials.wake_from_pole_residue(
            profile_time=self.profile_time,
            poles=self.poles,
            residues=self.residues,
            counterrotating_pole_signs=self.signs,
            bin_dt=BIN_DT,
            voltage_threaded=threaded,
            **self.common(),
        )

    def fused_plan(self, use_graph: bool = True):
        """The fused far field's plan, or None."""
        return self.pole_fused.pole_fused_plan(
            bin_offsets=self.offsets.astype(np.int64),
            poles=self.poles,
            residues=self.residues,
            counterrotating_pole_signs=self.signs,
            bin_dt=BIN_DT,
            use_graph=use_graph,
        )

    def fused_call(self, plan):
        """The fused far field's call with `plan`."""
        fused = self.pole_fused.wake_from_pole_residue_fused
        return lambda: fused(plan=plan, **self.common())

    def voltage_of(self, kernel: str):
        """``kernel``'s voltage from zero states, or None without a plan."""
        call = self.call(kernel)
        if call is None:
            return None
        self.states[:] = 0
        self.voltage[:] = np.nan
        call()
        return cp.asnumpy(self.voltage)


def check(n_poles: int) -> dict:
    """Largest deviation of the fused far field from the others."""
    out = {}
    for n_bunches in CHECK_BUNCHES:
        case = Case(n_bunches, n_poles)
        fused = case.voltage_of("cuda_fused")
        for other in ("cuda", "cuda_gemm"):
            reference = case.voltage_of(other)
            if reference is None or fused is None:
                continue
            scale = float(np.max(np.abs(reference)))
            deviation = float(np.max(np.abs(fused - reference))) / scale
            out[f"{other}@{n_bunches}"] = deviation
            status = "ok" if deviation <= CHECK_TOLERANCE else "FAILED"
            print(
                f"check P={n_poles:5d} n={n_bunches:5d} vs {other:9s}: "
                f"{deviation:.2e} {status}",
                flush=True,
            )
    return out


def phase_profile(n_poles: int, n_bunches: int, repeats: int = 5) -> dict:
    """The fused passes' mean cycles per block in each phase."""
    from blond.core.backends.cuda.multipole import pole_fused

    case = Case(n_bunches, n_poles)
    plan = case.fused_plan()
    cycles = pole_fused.enable_phase_profile(plan)
    call = case.fused_call(plan)
    samples = []
    for _ in range(repeats):
        call()
        cp.cuda.Device().synchronize()
        samples.append(cp.asnumpy(cycles))
    median = np.median(samples, axis=0)  # [pass, block, phase]
    out = {
        "n_poles": n_poles,
        "n_bunches": n_bunches,
        "tile_length": plan.tile_length,
        "chunk_tiles": plan.chunk_tiles,
        "n_chunks": plan.n_chunks,
        "split": plan.split,
        "n_types_smem": plan.n_types_smem,
        "n_slices": plan.n_slices,
        "groups_per_slice": plan.groups_per_slice,
        "sm_clock_khz": cp.cuda.runtime.getDeviceProperties(0)["clockRate"],
    }
    for i, name in enumerate(("reduce", "write")):
        mean = median[i].mean(axis=0)
        out[name] = {
            phase: float(mean[j])
            for j, phase in enumerate(pole_fused.FUSED_PHASE_NAMES)
        }
        cells = " ".join(
            f"{phase} {mean[j] / plan.groups_per_slice:8.0f}"
            for j, phase in enumerate(pole_fused.FUSED_PHASE_NAMES)
        )
        print(
            f"phases P={n_poles} n={n_bunches} {name:6s} cycles per block "
            f"and group ({plan.groups_per_slice} groups, "
            f"{plan.n_slices} slices): {cells}",
            flush=True,
        )
    return out


def time_call(call) -> float:
    """Median runtime per call, in [s]."""
    call()
    cp.cuda.Device().synchronize()
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    runtimes: list[float] = []
    begin = time.perf_counter()
    while (
        len(runtimes) < MIN_REPEATS
        or time.perf_counter() - begin < MIN_TOTAL_S
    ):
        start.record()
        call()
        stop.record()
        stop.synchronize()
        runtimes.append(cp.cuda.get_elapsed_time(start, stop) * 1e-3)
        if runtimes[-1] > MAX_CALL_S:
            break
    return statistics.median(runtimes)


def cufft_call(n_bunches: int):
    """``irfft(Z rfft(profile))`` on the dense grid, ready to time."""
    n_dense = n_bunches * BUNCH_SPACING_BINS
    rng = np.random.default_rng(0)
    profile = cp.asarray(rng.random(n_dense))
    impedance = cp.asarray(
        rng.random(n_dense // 2 + 1) + 1j * rng.random(n_dense // 2 + 1)
    )
    return lambda: cp.fft.irfft(impedance * cp.fft.rfft(profile), n=n_dense)


def _out_of_memory(error: Exception) -> bool:
    return "OutOfMemory" in type(error).__name__


def pole_series(kernel: str, n_poles: int, n_bunches_list) -> dict:
    """Runtime per call of ``kernel`` by bunch count, until too slow."""
    series = {}
    for n_bunches in n_bunches_list:
        try:
            call = Case(n_bunches, n_poles).call(kernel)
            if call is None:
                break
            runtime = time_call(call)
        except Exception as error:
            if not _out_of_memory(error):
                raise
            break
        finally:
            cp.get_default_memory_pool().free_all_blocks()
        series[str(n_bunches)] = runtime
        n_bins = n_bunches * BINS_PER_BUNCH
        print(
            f"P={n_poles:5d} {kernel:10s} n={n_bunches:7d} "
            f"{runtime:.3e} s {runtime / n_bins * 1e9:8.3f} ns/bin",
            flush=True,
        )
        if runtime > MAX_CALL_S:
            break
    return series


def run(max_exponent: int, pole_counts=POLE_COUNTS) -> dict:
    """Check, then time, every far field and cuFFT; the measurements."""
    device = cp.cuda.runtime.getDeviceProperties(0)
    data = {
        "gpu": device["name"].decode(),
        "bins_per_bunch": BINS_PER_BUNCH,
        "bunch_spacing_bins": BUNCH_SPACING_BINS,
        "check": {},
        "results": {"cufft": {}},
    }
    from blond.core.backends.cuda.multipole.pole_fused import (
        fused_mma_selftest,
    )

    data["mma_selftest"] = fused_mma_selftest()
    status = "ok" if data["mma_selftest"] < 1e-14 else "FAILED"  # noqa: PLR2004
    print(f"mma selftest: {data['mma_selftest']:.2e} {status}", flush=True)
    n_bunches_list = [2**e for e in range(max_exponent + 1)]
    for n_poles in pole_counts:
        data["check"][str(n_poles)] = check(n_poles)
        data["results"][str(n_poles)] = {
            kernel: pole_series(kernel, n_poles, n_bunches_list)
            for kernel in ("cuda_fused", "cuda_gemm", "cuda")
        }
    for n_bunches in n_bunches_list:
        try:
            runtime = time_call(cufft_call(n_bunches))
        except Exception as error:
            if not _out_of_memory(error):
                raise
            break
        finally:
            cp.get_default_memory_pool().free_all_blocks()
        data["results"]["cufft"][str(n_bunches)] = runtime
        n_dense = n_bunches * BUNCH_SPACING_BINS
        print(
            f"cufft n={n_bunches:7d} {runtime:.3e} s "
            f"{runtime / n_dense * 1e9:8.3f} ns/dense bin",
            flush=True,
        )
        if runtime > MAX_CALL_S:
            break
    return data


def main() -> None:
    """Run from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--max-exponent", type=int, default=12)
    parser.add_argument(
        "--poles", type=int, nargs="*", default=list(POLE_COUNTS)
    )
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--ncu-case", type=int, nargs=2, metavar=("POLES", "BUNCHES")
    )
    parser.add_argument("--phases", action="store_true")
    args = parser.parse_args()
    if args.ncu_case:
        n_poles, n_bunches = args.ncu_case
        case = Case(n_bunches, n_poles)
        call = case.fused_call(case.fused_plan(use_graph=False))
        for _ in range(3):
            call()
        cp.cuda.Device().synchronize()
        return
    if args.phases:
        for n_poles, n_bunches in PHASE_CASES:
            phase_profile(n_poles, n_bunches)
        return
    data = run(args.max_exponent, tuple(args.poles))
    if args.out:
        with open(args.out, "w") as file:
            json.dump(data, file, indent=1)


if __name__ == "__main__":
    main()
