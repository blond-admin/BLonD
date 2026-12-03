# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

r"""
Time the C++ ``wake_from_pole_residue`` of two library variants.

Builds a baseline and a candidate variant of the C++ backend (by default
the merge base of HEAD with ``blonder_feature/pole_residue-direct_inductive
_term`` and the working tree; see ``cpp_variants.py``), loads both through
ctypes into one process and times them interleaved -- baseline, candidate,
candidate, baseline, ... -- on identical inputs. Before timing, the two
results are compared; they should agree to about 1e-12 relative.

The inputs follow the paper's kernel scaling figure: a sparse grid of 32
bins per bunch, a bunch every 800 bins, ``bin_dt = 25e-9 / 800``; poles
with real parts in [-5e8, -5e6] 1/s and imaginary parts up to 2 pi 3 GHz,
every fourth one real, as in the unit tests. The mode ``single`` uses the
single-core library (``libblond_double_noOMP``, what ``cpp_single_core``
loads); ``parallel`` uses the OpenMP library with ``--threads`` threads
(default: OpenMP's default, all of them).

OpenMP reads its environment once, when the library loads, so the wait
policy and the thread binding are options here: ``--wait-policy``
defaults to ``passive``, which importing ``blond`` sets unless the user
chose otherwise, so a call pays for waking the team as it does in a
simulation; ``--bind close`` pins the threads (``OMP_PROC_BIND=close``,
``OMP_PLACES=threads``).

The table gives the median time per pole per bin of each variant, its
spread over the rounds ((max - min) / median), and the speedup, the
median over rounds of baseline time / candidate time. A call's fixed
cost (ctypes, thread start) is included, so few bins and poles read
high.

Builds are cached (``dev_tools/results/cpp_variants``), so a build can
run apart from the timing, e.g. on a shared machine::

    python dev_tools/performance_blond3/pole_residue_timing.py --build-only
    python dev_tools/performance_blond3/pole_residue_timing.py \
        --modes single --poles 16 100 1000

Two flag sets of one revision::

    python dev_tools/performance_blond3/pole_residue_timing.py \
        --baseline WORKTREE --baseline-flags=-fno-openmp-simd

The C signature of ``wake_from_pole_residue`` is hard-coded below; both
variants must share it.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from cpp_variants import (
    DEFAULT_BUILD_DIR,
    WORKTREE,
    Variant,
    build_library,
    default_baseline_revision,
    resolve_revision,
)

#: Bins per bunch, bins from one bunch to the next, and bin width, as in
#: the paper's kernel scaling figure.
BINS_PER_BUNCH = 32
BUNCH_SPACING_BINS = 800
BIN_DT = 25e-9 / 800

_DOUBLE_P = ctypes.POINTER(ctypes.c_double)
_ARGTYPES = [
    _DOUBLE_P,  # profile_time
    _DOUBLE_P,  # profile
    _DOUBLE_P,  # carried_charge
    ctypes.c_bool,  # carried_is_counterrotating
    ctypes.c_double,  # state_lag_dt
    ctypes.c_double,  # carried_lag_dt
    _DOUBLE_P,  # poles, complex interleaved
    _DOUBLE_P,  # residues, complex interleaved
    ctypes.c_bool,  # is_counterrotating_beam
    _DOUBLE_P,  # counterrotating_pole_signs
    ctypes.c_double,  # factor
    ctypes.c_double,  # bin_dt
    _DOUBLE_P,  # states, complex interleaved
    _DOUBLE_P,  # voltage
    _DOUBLE_P,  # voltage_threaded
    ctypes.c_int,  # n_bins
    ctypes.c_int,  # n_poles
    ctypes.c_int,  # n_threads
]


def make_inputs(n_poles: int, n_bunches: int, seed: int = 0) -> dict:
    """
    Return the arrays of one benchmark case.

    Parameters
    ----------
    n_poles
        Number of poles.
    n_bunches
        Number of bunches of `BINS_PER_BUNCH` bins.
    seed
        Seed of the random poles, residues and states.

    Returns
    -------
    inputs
        Arrays and scalars, keyed like the kernel's arguments.
    """
    rng = np.random.default_rng(seed)
    bunch = np.arange(n_bunches)[:, None] * BUNCH_SPACING_BINS
    in_bunch = np.arange(BINS_PER_BUNCH)[None, :]
    profile_time = ((bunch + in_bunch) * BIN_DT).ravel()
    shape = np.exp(-0.5 * ((in_bunch - 15.5) / 6.0) ** 2)
    profile = np.broadcast_to(shape, (n_bunches, BINS_PER_BUNCH)).ravel()
    is_real = np.arange(n_poles) % 4 == 1
    poles = -rng.uniform(5e6, 5e8, n_poles) + 1j * np.where(
        is_real, 0.0, rng.uniform(2 * np.pi * 1e8, 2 * np.pi * 3e9, n_poles)
    )
    residues = rng.normal(size=n_poles) + 1j * np.where(
        is_real, 0.0, rng.normal(size=n_poles)
    )
    states = rng.normal(size=n_poles) + 1j * np.where(
        is_real, 0.0, rng.normal(size=n_poles)
    )
    return {
        "profile_time": np.ascontiguousarray(profile_time),
        "profile": np.ascontiguousarray(profile),
        "poles": poles,
        "residues": residues,
        "states": states,
        "signs": np.ones(n_poles),
    }


class Kernel:
    """
    ``wake_from_pole_residue`` of one library, bound to one input case.

    Each call starts from the same states, so every call does the same
    work and the results of two libraries are comparable.

    Parameters
    ----------
    library
        The loaded library.
    inputs
        As returned by `make_inputs`.
    n_threads
        Rows of the per-thread voltage buffer.
    """

    def __init__(self, library: ctypes.CDLL, inputs: dict, n_threads: int):
        function = library.wake_from_pole_residue
        function.argtypes = _ARGTYPES
        function.restype = None
        self._function = function
        n_bins = len(inputs["profile"])
        n_poles = len(inputs["poles"])
        self._initial_states = inputs["states"].copy()
        self.states = inputs["states"].copy()
        self.voltage = np.zeros(n_bins)
        self._voltage_threaded = np.zeros(n_threads * n_bins)
        self._carried_charge = np.zeros(1)
        self._keep = inputs  # the pointers below must stay valid

        def pointer(array: np.ndarray):
            return array.ctypes.data_as(_DOUBLE_P)

        self._arguments = (
            pointer(inputs["profile_time"]),
            pointer(inputs["profile"]),
            pointer(self._carried_charge),
            False,
            0.0,
            BIN_DT,
            pointer(inputs["poles"]),
            pointer(inputs["residues"]),
            False,
            pointer(inputs["signs"]),
            1.0,
            BIN_DT,
            pointer(self.states),
            pointer(self.voltage),
            pointer(self._voltage_threaded),
            n_bins,
            n_poles,
            n_threads,
        )

    def __call__(self) -> None:
        """Run the kernel once, from the initial states."""
        self.states[:] = self._initial_states
        self._function(*self._arguments)


def _relative_difference(first: np.ndarray, second: np.ndarray) -> float:
    scale = max(np.max(np.abs(first)), np.max(np.abs(second)), 1e-300)
    return float(np.max(np.abs(first - second)) / scale)


def _calls_per_round(kernel: Kernel, min_time: float) -> int:
    """Return how many calls take at least `min_time` seconds."""
    n_calls = 1
    while True:
        start = time.perf_counter()
        for _ in range(n_calls):
            kernel()
        elapsed = time.perf_counter() - start
        if elapsed >= min_time:
            return n_calls
        n_calls = max(2 * n_calls, int(1.2 * n_calls * min_time / elapsed))


def _time_round(kernel: Kernel, n_calls: int) -> float:
    start = time.perf_counter()
    for _ in range(n_calls):
        kernel()
    return (time.perf_counter() - start) / n_calls


def time_case(
    kernels: tuple[Kernel, Kernel], rounds: int, min_time: float
) -> tuple[list[float], list[float]]:
    """
    Time two kernels interleaved.

    The order alternates between rounds (AB, BA, AB, ...), so a slow
    drift of the clock affects both alike.

    Parameters
    ----------
    kernels
        Baseline and candidate.
    rounds
        Number of rounds.
    min_time
        Minimum duration of one variant's share of a round, in seconds.

    Returns
    -------
    times
        Seconds per call of the baseline and of the candidate, one per
        round.
    """
    n_calls = _calls_per_round(kernels[0], min_time)
    times: tuple[list[float], list[float]] = ([], [])
    for round_i in range(rounds):
        order = (0, 1) if round_i % 2 == 0 else (1, 0)
        for which in order:
            times[which].append(_time_round(kernels[which], n_calls))
    return times


def _set_threads(n_threads: int | None) -> int:
    """Set the OpenMP thread count; return the count in effect."""
    for name in ("libgomp.so.1", "libgomp.so", "libgomp-1.dll"):
        try:
            gomp = ctypes.CDLL(name)
            break
        except OSError:
            continue
    else:
        sys.exit("libgomp not found; cannot set the thread count.")
    if n_threads is not None:
        gomp.omp_set_num_threads(n_threads)
    return int(gomp.omp_get_max_threads())


def main() -> None:
    """Build, check and time the two variants."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help=f"Git revision or {WORKTREE}. Default: the merge base of "
        "HEAD with blonder_feature/pole_residue-direct_inductive_term.",
    )
    parser.add_argument("--baseline-flags", default="")
    parser.add_argument(
        "--candidate",
        default=WORKTREE,
        help=f"Git revision or {WORKTREE} (default).",
    )
    parser.add_argument("--candidate-flags", default="")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["single", "parallel"],
        choices=["single", "parallel"],
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="OpenMP threads in the parallel mode. Default: all.",
    )
    parser.add_argument(
        "--wait-policy",
        default="passive",
        choices=["passive", "active", "unset"],
        help="OMP_WAIT_POLICY; 'unset' leaves libgomp's default. Default: "
        "passive, as importing blond sets it.",
    )
    parser.add_argument(
        "--bind",
        default="unset",
        choices=["unset", "close", "spread"],
        help="OMP_PROC_BIND, with OMP_PLACES=threads. Default: unset.",
    )
    parser.add_argument(
        "--poles", type=int, nargs="+", default=[1, 4, 16, 100, 1000]
    )
    parser.add_argument(
        "--bunches", type=int, nargs="+", default=[1, 10, 100, 1000, 3000]
    )
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument(
        "--min-time",
        type=float,
        default=0.02,
        help="Minimum seconds of one variant's share of a round.",
    )
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--compiler", default="g++")
    args = parser.parse_args()
    # read by libgomp once, when it loads: before any library is loaded
    if args.wait_policy != "unset":
        os.environ["OMP_WAIT_POLICY"] = args.wait_policy
    if args.bind != "unset":
        os.environ["OMP_PROC_BIND"] = args.bind
        os.environ["OMP_PLACES"] = "threads"

    baseline_revision = args.baseline or default_baseline_revision()
    variants = (
        Variant(
            "baseline",
            resolve_revision(baseline_revision),
            args.baseline_flags,
        ),
        Variant(
            "candidate",
            resolve_revision(args.candidate),
            args.candidate_flags,
        ),
    )
    paths = [
        build_library(variant, args.build_dir, args.compiler)
        for variant in variants
    ]
    if args.build_only:
        return

    threads_in_effect = 1
    if "parallel" in args.modes:
        threads_in_effect = _set_threads(args.threads)
    for variant in variants:
        print(variant.describe())
    print(
        f"OMP_WAIT_POLICY={os.environ.get('OMP_WAIT_POLICY', 'unset')} "
        f"OMP_PROC_BIND={os.environ.get('OMP_PROC_BIND', 'unset')}"
    )
    print(
        f"{'mode':11} {'poles':>5} {'bunches':>7} {'bins':>7} "
        f"{'baseline ns':>11} {'spread':>6} {'candidate ns':>12} "
        f"{'spread':>6} {'speedup':>7} {'rel diff':>8}"
    )
    worst_difference = 0.0
    for mode in args.modes:
        parallel = mode == "parallel"
        libraries = [ctypes.CDLL(str(path[parallel])) for path in paths]
        n_threads = max(
            int(library.blond_omp_get_max_threads()) for library in libraries
        )
        label = f"{mode}" + (f"/{threads_in_effect}" if parallel else "")
        for n_poles in args.poles:
            for n_bunches in args.bunches:
                inputs = make_inputs(n_poles, n_bunches)
                kernels = tuple(
                    Kernel(library, inputs, n_threads) for library in libraries
                )
                for kernel in kernels:
                    kernel()
                difference = max(
                    _relative_difference(
                        kernels[0].voltage, kernels[1].voltage
                    ),
                    _relative_difference(kernels[0].states, kernels[1].states),
                )
                worst_difference = max(worst_difference, difference)
                times = time_case(kernels, args.rounds, args.min_time)
                work = n_poles * len(inputs["profile"])
                medians = [statistics.median(t) for t in times]
                spreads = [
                    (max(t) - min(t)) / statistics.median(t) for t in times
                ]
                speedup = statistics.median(
                    base / cand for base, cand in zip(*times, strict=True)
                )
                print(
                    f"{label:11} {n_poles:5d} {n_bunches:7d} "
                    f"{len(inputs['profile']):7d} "
                    f"{medians[0] / work * 1e9:11.3f} {spreads[0]:6.1%} "
                    f"{medians[1] / work * 1e9:12.3f} {spreads[1]:6.1%} "
                    f"{speedup:6.2f}x {difference:8.1e}",
                    flush=True,
                )
    print(
        f"largest relative difference of the results: {worst_difference:.1e}"
    )


if __name__ == "__main__":  # pragma: no cover
    main()
