# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""
Time the tiled CUDA pole-residue kernels against an earlier revision.

Builds ``pole_residue.cuh`` of a baseline revision (``git show``) and of
the working tree into two standalone cubins, with the flags of
``blond/core/backends/cuda/compile.py``, and launches each through its
own revision's wrapper, `wake_from_pole_residue_in_chunks` of
``pole_residue.py``, with the same number of time chunks. The calls
alternate, baseline then current, and the script prints the median time
per call, the spread (min-max) and the speedup, plus the largest voltage
difference between the two, relative to the largest voltage.

The grid is the paper's benchmark grid: 32 bins per bunch, a bunch every
800 bins, ``bin_dt = 25e-9 / 800``. Every pole count is forced through the
tiled kernels, also those the GEMM path (`pole_gemm.py`) takes over.

Example::

    python dev_tools/performance_blond3/wakes/\
tiled_pole_kernel_vs_baseline.py --poles 1 4 16 19
"""

from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import tempfile
import time

import cupy as cp  # type: ignore
import numpy as np

from blond.core.backends.cuda.multipole import pole_residue

REPOSITORY = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
HEADER = "blond/core/backends/cuda/multipole/pole_residue.cuh"
WRAPPER = "blond/core/backends/cuda/multipole/pole_residue.py"
DEFAULT_BASELINE = "origin/blonder_feature/pole_residue-direct_inductive_term"
# compile.py's flags; the arch is added per device
NVCC_FLAGS = ["--cubin", "-O3", "--use_fast_math", "-maxrregcount", "32"]
# what kernels.cu defines before it includes the header (double precision)
PRELUDE = "typedef double real_t;\ntypedef long long index_t;\n"

BINS_PER_BUNCH = 32
BUNCH_SPACING = 800  # in bins
BIN_DT = 25e-9 / BUNCH_SPACING  # [s]


def build_launcher(
    header_source: str, wrapper_source: str, folder: str, name: str
) -> callable:
    """
    Build one revision's kernels and load its wrapper on them.

    Compiles `header_source` alone into a cubin, and loads
    `wrapper_source` (a ``pole_residue.py``) on it. Returns its
    `wake_from_pole_residue_in_chunks`.
    """
    source = os.path.join(folder, f"{name}.cu")
    with open(os.path.join(folder, f"{name}.cuh"), "w") as handle:
        handle.write(header_source)
    with open(source, "w") as handle:
        handle.write(PRELUDE + f'#include "{name}.cuh"\n')
    cubin = os.path.join(folder, f"{name}.cubin")
    major, minor = cp.cuda.Device(0).compute_capability
    nvcc = os.environ.get("NVCC", "nvcc")
    subprocess.run(
        [nvcc, *NVCC_FLAGS, "-arch", f"sm_{major}{minor}"]
        + ["-o", cubin, source],
        check=True,
    )
    # the wrapper takes its kernels from `gpu_module` when it is loaded
    owner = importlib.import_module("blond.core.backends.cuda.gpu_module")
    installed = owner.gpu_module
    owner.gpu_module = cp.RawModule(path=cubin)
    namespace = {"__name__": f"pole_residue_{name}"}
    try:
        exec(
            compile(wrapper_source, f"{name}/pole_residue.py", "exec"),
            namespace,
        )
    finally:
        owner.gpu_module = installed
    for kernel in ("_pole_residue_chunk_maps", "_wake_from_pole_residue"):
        _ = namespace[kernel].attributes  # loads the cubin before it goes
    return namespace["wake_from_pole_residue_in_chunks"]


def git_show(revision: str, path: str) -> str:
    """Return `path` at `revision` of the repository."""
    return subprocess.run(
        ["git", "-C", REPOSITORY, "show", f"{revision}:{path}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def make_inputs(
    n_bunches: int, n_poles: int, n_chunks: int = 0, seed: int = 1
) -> dict:
    """
    Inputs of `wake_from_pole_residue_in_chunks` on the paper grid.

    `n_chunks` 0 takes the wrapper's choice, `pole_chunk_count`.
    """
    rng = np.random.default_rng(seed)
    first_bins = BUNCH_SPACING * np.arange(n_bunches)
    offsets = (first_bins[:, None] + np.arange(BINS_PER_BUNCH)).ravel()
    n_bins = len(offsets)
    profile = rng.uniform(0.0, 1.0, n_bins)
    # resonators from 0.2 to 2 GHz, Q from 1 to 1e4
    omega = 2 * np.pi * rng.uniform(0.2e9, 2e9, n_poles)
    quality = 10 ** rng.uniform(0, 4, n_poles)
    poles = -omega / (2 * quality) + 1j * omega
    residues = rng.normal(size=n_poles) + 1j * rng.normal(size=n_poles)
    return {
        "bin_offsets": cp.asarray(offsets, dtype=np.int64),
        "profile": cp.asarray(profile),
        "carried_charge": cp.asarray([0.3]),
        "carried_is_counterrotating": False,
        "state_lag_dt": 0.25 * BIN_DT,
        "carried_lag_dt": 1.5 * BIN_DT,
        "poles": cp.asarray(poles),
        "residues": cp.asarray(residues),
        "is_counterrotating_beam": False,
        "counterrotating_pole_signs": cp.ones(n_poles),
        "factor": 1e-3,
        "bin_dt": BIN_DT,
        "states": cp.zeros(n_poles, dtype=np.complex128),
        "voltage": cp.zeros(n_bins),
        "n_chunks": n_chunks or pole_residue.pole_chunk_count(n_bins, n_poles),
    }


def time_calls(launcher: callable, inputs: dict, n_calls: int) -> float:
    """Mean time of one call over `n_calls` calls, in seconds."""
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    for _ in range(n_calls):
        inputs["states"].fill(0)
        launcher(**inputs)
    stop.record()
    stop.synchronize()
    return cp.cuda.get_elapsed_time(start, stop) * 1e-3 / n_calls


def compare(
    launchers: dict,
    n_bunches: int,
    n_poles: int,
    n_chunks: int,
    budget: float,
    repeats: int,
) -> None:
    """Time the launchers alternately on one grid and print one line."""
    inputs = make_inputs(n_bunches, n_poles, n_chunks)
    voltages = {}
    for name, launcher in launchers.items():  # warm up, and the results
        time_calls(launcher, inputs, 1)
        voltages[name] = cp.asnumpy(inputs["voltage"])
    once = time_calls(launchers["baseline"], inputs, 1)
    n_calls = max(1, int(budget / max(once, 1e-6)))
    times = {name: [] for name in launchers}
    for _ in range(repeats):  # ABAB...
        for name, launcher in launchers.items():
            times[name].append(time_calls(launcher, inputs, n_calls))
    scale = float(np.max(np.abs(voltages["baseline"]))) or 1.0
    difference = (
        float(np.max(np.abs(voltages["current"] - voltages["baseline"])))
        / scale
    )
    base, current = (np.array(times[name]) for name in launchers)
    print(
        f"{n_poles:5d} {n_bunches:7d} {len(inputs['profile']):9d} "
        f"{inputs['n_chunks']:5d} "
        f"{np.median(base) * 1e3:10.4f} "
        f"({base.min() * 1e3:.4f}-{base.max() * 1e3:.4f}) "
        f"{np.median(current) * 1e3:10.4f} "
        f"({current.min() * 1e3:.4f}-{current.max() * 1e3:.4f}) "
        f"{np.median(base) / np.median(current):7.2f}x "
        f"{difference:9.1e}",
        flush=True,
    )


def main() -> None:
    """Parse the arguments and run the comparison."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--baseline", default=DEFAULT_BASELINE)
    parser.add_argument(
        "--current",
        default=None,
        help="a revision to time instead of the working tree",
    )
    parser.add_argument(
        "--poles", type=int, nargs="+", default=[1, 4, 16, 19, 100, 1000]
    )
    parser.add_argument(
        "--bunches",
        type=int,
        nargs="+",
        default=[4**i for i in range(10)],
        help="numbers of bunches (default: 1, 4, ..., 4^9)",
    )
    parser.add_argument(
        "--max-pole-bins",
        type=float,
        default=2e9,
        help="skip grids with more poles x bins than this",
    )
    parser.add_argument(
        "--budget", type=float, default=0.05, help="seconds per sample"
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--warmup",
        type=float,
        default=1.0,
        help="seconds of calls first, to raise the GPU clocks",
    )
    parser.add_argument(
        "--n-chunks",
        type=int,
        default=0,
        help="time chunks; 0 (default) takes the wrapper's choice",
    )
    args = parser.parse_args()

    sources = {"baseline": {}, "current": {}}
    for path in (HEADER, WRAPPER):
        sources["baseline"][path] = git_show(args.baseline, path)
        if args.current is not None:
            sources["current"][path] = git_show(args.current, path)
            continue
        with open(os.path.join(REPOSITORY, path)) as handle:
            sources["current"][path] = handle.read()
    with tempfile.TemporaryDirectory() as folder:
        launchers = {
            name: build_launcher(source[HEADER], source[WRAPPER], folder, name)
            for name, source in sources.items()
        }
    print(f"device: {cp.cuda.runtime.getDeviceProperties(0)['name']}")
    print(
        f"baseline: {args.baseline}; current: {args.current or 'working tree'}"
    )
    print(
        "poles bunches      bins chunks   baseline [ms] (min-max)"
        "    current [ms] (min-max)  speedup  max|dV|/max|V|"
    )
    wall = time.perf_counter()
    warmup = make_inputs(4096, 1)
    while time.perf_counter() - wall < args.warmup:
        for launcher in launchers.values():
            time_calls(launcher, warmup, 10)
    del warmup
    for n_poles in args.poles:
        for n_bunches in args.bunches:
            n_bins = n_bunches * BINS_PER_BUNCH
            if n_poles * n_bins > args.max_pole_bins:
                continue
            compare(
                launchers,
                n_bunches,
                n_poles,
                args.n_chunks,
                args.budget,
                args.repeats,
            )
    print(f"wall time: {time.perf_counter() - wall:.1f} s")


if __name__ == "__main__":
    main()
