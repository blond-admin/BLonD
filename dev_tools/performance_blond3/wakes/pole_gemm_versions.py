# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

r"""
Time the CUDA GEMM far field of a git revision against this checkout.

`CudaNoParitySpecials.wake_from_pole_residue_gemm` of a baseline revision
and of the working tree run side by side in one process, interleaved
(ABAB...), on the paper's benchmark grid: bunches of 32 bins, a bunch every
800 bins, synthetic poles. The baseline is built from the revision's
sources (``git archive`` of ``blond/core/backends/cuda`` into a cache
folder, compiled by nvcc with the build's flags) and its ``pole_gemm.py``
is loaded against that cubin.

Per configuration it prints the time per call (median of the repeats, and
their spread, and the speed-up over the baseline) and, with ``--stages``,
the time per kernel, from CUDA events recorded after every launch, on
plans without CUDA graphs (a stage includes any idle gap before it, so at
small sizes the launch overhead shows up in the stages). ``--plain`` adds
the working tree without CUDA graphs. The voltages are compared too.

    python dev_tools/performance_blond3/wakes/pole_gemm_versions.py \
        --baseline <rev> --poles 20 100 1000 --bunches 1 64 1024 8192

Time it alone on the machine: other GPU or CPU load skews the numbers.
"""

from __future__ import annotations

import argparse
import inspect
import os
import statistics
import subprocess
import sys
import tempfile
import types

import cupy as cp
import numpy as np

import blond
from blond.core.backends.cuda.multipole import pole_gemm as current_gemm

BINS_PER_BUNCH = 32
BUNCH_SPACING_BINS = 800
BIN_DT = 25e-9 / BUNCH_SPACING_BINS
# the build's nvcc flags (blond/core/backends/cuda/compile.py)
NVCC_FLAGS = ["--cubin", "-O3", "--use_fast_math", "-maxrregcount", "32"]


def _git(*args: str) -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(blond.__file__)))
    return subprocess.run(
        ["git", "-C", root, *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def load_revision(revision: str) -> types.ModuleType:
    """``pole_gemm`` of `revision`, on a cubin built from its sources."""
    sha = _git("rev-parse", "--verify", f"{revision}^{{commit}}")
    major, minor = cp.cuda.Device(0).compute_capability
    folder = os.path.join(tempfile.gettempdir(), "blond_pole_gemm", sha)
    cuda = os.path.join(folder, "blond", "core", "backends", "cuda")
    cubin = os.path.join(folder, f"kernels_sm_{major}{minor}.cubin")
    if not os.path.isfile(cubin):
        os.makedirs(folder, exist_ok=True)
        archive = subprocess.run(
            ["git", "archive", sha, "blond/core/backends/cuda"],
            cwd=os.path.dirname(os.path.dirname(blond.__file__)),
            check=True,
            capture_output=True,
        ).stdout
        subprocess.run(["tar", "-x", "-C", folder], input=archive, check=True)
        include = os.path.join(os.path.dirname(cp.__file__), "core", "include")
        subprocess.run(
            [
                "nvcc",
                *NVCC_FLAGS,
                "-arch",
                f"sm_{major}{minor}",
                "-I" + include,
                "-o",
                cubin,
                os.path.join(cuda, "kernels.cu"),
            ],
            check=True,
        )
    # its pole_gemm.py, importing the kernels from the baseline's cubin
    loader = types.ModuleType("blond.core.backends.cuda.gpu_module")
    loader.FLOAT = np.float64
    loader.gpu_module = cp.RawModule(path=cubin)
    name = f"pole_gemm_{sha[:12]}"
    module = types.ModuleType(name)
    module.__file__ = os.path.join(cuda, "multipole", "pole_gemm.py")
    with open(module.__file__) as handle:
        source = handle.read()
    saved = sys.modules.get(loader.__name__)
    sys.modules[loader.__name__] = loader
    sys.modules[name] = module
    try:
        exec(compile(source, module.__file__, "exec"), module.__dict__)
    finally:
        sys.modules[loader.__name__] = saved
    module.revision = f"{revision} ({sha[:9]})"
    return module


def grid(n_bunches: int) -> np.ndarray:
    """Positions of the bins, in whole bins from the first."""
    bunch_starts = np.arange(n_bunches) * BUNCH_SPACING_BINS
    return (bunch_starts[:, None] + np.arange(BINS_PER_BUNCH)).ravel()


def synthetic_poles(n_poles: int, seed: int = 0):
    """Resonator-like poles up to a few GHz, with residues and signs."""
    rng = np.random.default_rng(seed)
    frequency = rng.uniform(1e8, 4e9, n_poles)
    quality = 10 ** rng.uniform(0, 4, n_poles)
    poles = -np.pi * frequency / quality + 2j * np.pi * frequency
    residues = (rng.normal(size=n_poles) + 1j * rng.normal(size=n_poles)) * 1e9
    signs = np.where(np.arange(n_poles) % 3 == 0, -1.0, 1.0)
    return poles, residues, signs


class Case:
    """One version's plan and call on one grid and set of poles."""

    def __init__(
        self, version, offsets, poles, residues, signs, use_graph=None
    ) -> None:
        self.label, self.module, graph_option = version
        if use_graph is None:
            use_graph = graph_option
        specials = self.module.CudaNoParitySpecials
        options = {}
        planner = specials.pole_tile_gemm_plan
        if "use_graph" in inspect.signature(planner).parameters:
            options["use_graph"] = use_graph
        self.plan = planner(
            bin_offsets=offsets,
            poles=cp.asarray(poles),
            residues=cp.asarray(residues),
            counterrotating_pole_signs=cp.asarray(signs),
            bin_dt=BIN_DT,
            **options,
        )
        n_bins = len(offsets)
        rng = np.random.default_rng(1)
        self.profile = cp.asarray(rng.random(n_bins))
        self.carried = cp.asarray([0.3])
        self.states = cp.zeros(len(poles), dtype=np.complex128)
        self.voltage = cp.zeros(n_bins)
        self.wake = specials.wake_from_pole_residue_gemm

    def __call__(self) -> None:
        """One call of the far field."""
        self.wake(
            plan=self.plan,
            profile=self.profile,
            carried_charge=self.carried,
            carried_is_counterrotating=False,
            state_lag_dt=0.0,
            carried_lag_dt=BIN_DT,
            is_counterrotating_beam=False,
            factor=1.0,
            states=self.states,
            voltage=self.voltage,
        )

    def reset(self) -> None:
        """The state and carried charge as at the start."""
        self.states[:] = 0
        self.carried[:] = 0.3


def time_calls(case: Case, n_calls: int) -> float:
    """Time per call, in [s], of `n_calls` calls back to back."""
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    for _ in range(n_calls):
        case()
    stop.record()
    stop.synchronize()
    return cp.cuda.get_elapsed_time(start, stop) * 1e-3 / n_calls


class StageTimer:
    """
    Records a CUDA event after every kernel and GEMM of a module.

    A context manager: the module's kernels and `_gemm_rows` are wrapped
    on entry and restored on exit.
    """

    def __init__(self, module: types.ModuleType) -> None:
        self.module = module
        self.events: list[tuple[str, cp.cuda.Event]] = []
        self.n_gemms = 0
        self.saved: dict[str, object] = {}

    def __enter__(self) -> StageTimer:
        """Wrap the module's kernels and GEMM."""
        for name, value in list(vars(self.module).items()):
            if name.startswith("_pole_gemm_") or name == "_gemm_rows":
                self.saved[name] = value
                setattr(self.module, name, self._wrap(name, value))
        return self

    def __exit__(self, *exc) -> None:
        """Restore the module's kernels and GEMM."""
        for name, value in self.saved.items():
            setattr(self.module, name, value)

    def _record(self, label: str) -> None:
        event = cp.cuda.Event()
        event.record()
        self.events.append((label, event))

    def _wrap(self, name, function):
        def timed(*args, **kwargs):
            function(*args, **kwargs)
            if name == "_gemm_rows":  # Z, then the read-outs, per slab
                self.n_gemms += 1
                label = "gemm_z" if self.n_gemms % 2 else "gemm_readout"
            else:
                label = name.removeprefix("_pole_gemm_")
            self._record(label)

        return timed

    def stages(self, case: Case) -> dict[str, float]:
        """Time per stage of one call, in [s], summed over the slabs."""
        self.events.clear()
        self.n_gemms = 0
        self._record("start")
        case()
        self.events[-1][1].synchronize()
        times: dict[str, float] = {}
        for (_, before), (label, after) in zip(
            self.events[:-1], self.events[1:], strict=True
        ):
            elapsed = cp.cuda.get_elapsed_time(before, after) * 1e-3
            times[label] = times.get(label, 0.0) + elapsed
        return times


def _calls_for(case: Case, budget_s: float) -> int:
    """Calls that take about `budget_s`, from one timed call."""
    return max(1, min(1000, int(budget_s / time_calls(case, 1))))


def _us(seconds: float) -> str:
    return f"{seconds * 1e6:10.1f}"


def compare(args, versions, n_poles: int, n_bunches: int) -> None:
    """Time `versions` interleaved on one configuration and print it."""
    offsets = grid(n_bunches)
    poles, residues, signs = synthetic_poles(n_poles)
    cases = [Case(v, offsets, poles, residues, signs) for v in versions]
    for case in cases:
        case.reset()
        case()
        case()
    voltages = [cp.asnumpy(case.voltage) for case in cases]
    scale = float(np.max(np.abs(voltages[0]))) or 1.0
    mismatch = max(
        float(np.max(np.abs(voltage - voltages[0]))) / scale
        for voltage in voltages[1:]
    )
    n_calls = _calls_for(cases[0], args.budget)
    per_call: list[list[float]] = [[] for _ in cases]
    for _ in range(args.repeats):
        for case, times in zip(cases, per_call, strict=True):
            times.append(time_calls(case, n_calls))
    medians = [statistics.median(times) for times in per_call]
    print(
        f"\n{n_poles} poles, {n_bunches} bunches ({len(offsets)} bins, "
        f"{cases[0].plan.n_tiles} tiles, {len(cases[0].plan.slabs)} slabs)"
        f", {args.repeats} x {n_calls} calls; max |dV| / max |V| = "
        f"{mismatch:.1e}"
    )
    for case, times, median in zip(cases, per_call, medians, strict=True):
        print(
            f"  {case.label:>32}: {_us(median)} us/call "
            f"[{_us(min(times)).strip()} .. {_us(max(times)).strip()}]"
            f"  {medians[0] / median:5.2f}x"
        )
    if not args.stages:
        return
    # per kernel, on plans without graphs: a graph hides its launches
    modules = list({id(v[1]): v for v in versions}.values())
    stage_cases = [
        Case(v, offsets, poles, residues, signs, use_graph=False)
        for v in modules
    ]
    stage_times: list[dict[str, list[float]]] = [{} for _ in stage_cases]
    for _ in range(args.repeats):
        for case, table in zip(stage_cases, stage_times, strict=True):
            with StageTimer(case.module) as timer:
                for label, value in timer.stages(case).items():
                    table.setdefault(label, []).append(value)
    labels = list(
        dict.fromkeys(label for table in stage_times for label in table)
    )
    print(
        f"  {'us per call, by stage':>32}"
        + "".join(f"{case.label[:15]:>16}" for case in stage_cases)
    )
    for label in labels:
        cells = "".join(
            f"{statistics.median(table[label]) * 1e6:16.1f}"
            if label in table
            else f"{'-':>16}"
            for table in stage_times
        )
        print(f"  {label:>32}{cells}")


def main() -> None:
    """Parse the arguments and compare the versions."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument(
        "--baseline",
        default="blonder_feature/pole_residue-gemm_scan",
        help="git revision to compare against (default: the MR's target)",
    )
    parser.add_argument(
        "--poles", type=int, nargs="+", default=[20, 100, 1000]
    )
    parser.add_argument(
        "--bunches", type=int, nargs="+", default=[1, 64, 1024, 8192]
    )
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--budget",
        type=float,
        default=0.05,
        help="seconds per timed batch of calls",
    )
    parser.add_argument(
        "--stages",
        action="store_true",
        help="also time every kernel (on plans without CUDA graphs)",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="also time the working tree without CUDA graphs",
    )
    args = parser.parse_args()
    baseline = load_revision(args.baseline)
    versions = [
        (baseline.revision, baseline, True),
        ("working tree", current_gemm, True),
    ]
    if args.plain:
        versions.append(("working tree, no graph", current_gemm, False))
    print(
        f"GPU: {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}; "
        f"baseline {baseline.revision} vs the working tree "
        f"({os.path.dirname(blond.__file__)})"
    )
    for n_poles in args.poles:
        for n_bunches in args.bunches:
            compare(args, versions, n_poles, n_bunches)


if __name__ == "__main__":
    main()
