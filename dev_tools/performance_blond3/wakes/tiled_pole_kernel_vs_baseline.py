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
``blond/core/backends/cuda/compile.py``, and launches both through the
working tree's wrapper, `wake_from_pole_residue_in_chunks`, so only the
kernels differ (their arguments must match). The calls alternate,
baseline then current, and the script prints the median time per call,
the spread (min-max) and the speedup, plus the largest voltage difference
between the two, relative to the largest voltage.

The grid is the paper's benchmark grid: 32 bins per bunch, a bunch every
800 bins, ``bin_dt = 25e-9 / 800``. Every pole count is forced through the
tiled kernels, also those the GEMM path (`pole_gemm.py`) takes over.

Example::

    python dev_tools/performance_blond3/wakes/\
tiled_pole_kernel_vs_baseline.py --poles 1 4 16 19
"""

from __future__ import annotations

import argparse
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
DEFAULT_BASELINE = "origin/blonder_feature/pole_residue-direct_inductive_term"
# compile.py's flags; the arch is added per device
NVCC_FLAGS = ["--cubin", "-O3", "--use_fast_math", "-maxrregcount", "32"]
# what kernels.cu defines before it includes the header (double precision)
PRELUDE = "typedef double real_t;\ntypedef long long index_t;\n"

BINS_PER_BUNCH = 32
BUNCH_SPACING = 800  # in bins
BIN_DT = 25e-9 / BUNCH_SPACING  # [s]


def build_kernels(header_source: str, folder: str, name: str) -> tuple:
    """Compile `header_source` alone into a cubin; load its two kernels."""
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
    module = cp.RawModule(path=cubin)
    kernels = tuple(
        module.get_function(kernel)
        for kernel in ("pole_residue_chunk_maps", "wake_from_pole_residue")
    )
    for kernel in kernels:  # loads the cubin now, before it is removed
        _ = kernel.attributes
    return kernels


def git_show(revision: str, path: str) -> str:
    """Return `path` at `revision` of the repository."""
    return subprocess.run(
        ["git", "-C", REPOSITORY, "show", f"{revision}:{path}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def make_inputs(n_bunches: int, n_poles: int, seed: int = 1) -> dict:
    """Inputs of `wake_from_pole_residue_in_chunks` on the paper grid."""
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
        "n_chunks": pole_residue.pole_chunk_count(n_bins, n_poles),
    }


def use_kernels(kernels: tuple) -> None:
    """Point the wrapper at `kernels`, from `build_kernels`."""
    (
        pole_residue._pole_residue_chunk_maps,
        pole_residue._wake_from_pole_residue,
    ) = kernels


def time_calls(inputs: dict, n_calls: int) -> float:
    """Mean time of one call over `n_calls` calls, in seconds."""
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    for _ in range(n_calls):
        inputs["states"].fill(0)
        pole_residue.wake_from_pole_residue_in_chunks(**inputs)
    stop.record()
    stop.synchronize()
    return cp.cuda.get_elapsed_time(start, stop) * 1e-3 / n_calls


def compare(
    modules: dict, n_bunches: int, n_poles: int, budget: float, repeats: int
) -> None:
    """Time the kernel sets alternately on one grid and print one line."""
    inputs = make_inputs(n_bunches, n_poles)
    voltages = {}
    for name, kernels in modules.items():  # warm up, and the results
        use_kernels(kernels)
        time_calls(inputs, 1)
        voltages[name] = cp.asnumpy(inputs["voltage"])
    use_kernels(modules["baseline"])
    n_calls = max(1, int(budget / max(time_calls(inputs, 1), 1e-6)))
    times = {name: [] for name in modules}
    for _ in range(repeats):  # ABAB...
        for name, kernels in modules.items():
            use_kernels(kernels)
            times[name].append(time_calls(inputs, n_calls))
    scale = float(np.max(np.abs(voltages["baseline"]))) or 1.0
    difference = (
        float(np.max(np.abs(voltages["current"] - voltages["baseline"])))
        / scale
    )
    base, current = (np.array(times[name]) for name in modules)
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
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as folder:
        with open(os.path.join(REPOSITORY, HEADER)) as handle:
            current = handle.read()
        modules = {
            "baseline": build_kernels(
                git_show(args.baseline, HEADER), folder, "baseline"
            ),
            "current": build_kernels(current, folder, "current"),
        }
    print(f"device: {cp.cuda.runtime.getDeviceProperties(0)['name']}")
    print(f"baseline: {args.baseline}; current: working tree")
    print(
        "poles bunches      bins chunks   baseline [ms] (min-max)"
        "    current [ms] (min-max)  speedup  max|dV|/max|V|"
    )
    wall = time.perf_counter()
    for n_poles in args.poles:
        for n_bunches in args.bunches:
            n_bins = n_bunches * BINS_PER_BUNCH
            if n_poles * n_bins > args.max_pole_bins:
                continue
            compare(modules, n_bunches, n_poles, args.budget, args.repeats)
    print(f"wall time: {time.perf_counter() - wall:.1f} s")


if __name__ == "__main__":
    main()
