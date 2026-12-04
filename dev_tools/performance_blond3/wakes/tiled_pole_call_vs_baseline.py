# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""
Time a call of the tiled CUDA pole far field against another checkout.

Times ``CudaSpecials.wake_from_pole_residue`` as a whole, its host side
(the launches) and its GPU side, with ``cupyx.profiler.benchmark``, in
two BLonD checkouts: this one and ``--baseline``, a directory holding
another (``git worktree add``). Each checkout runs in its own process,
alternately, ``--rounds`` times; the script prints the median of each
over the rounds. On short profiles the host side sets the time per call.

The grid is the paper's benchmark grid: 32 bins per bunch, a bunch every
800 bins, ``bin_dt = 25e-9 / 800``.

Example::

    python dev_tools/performance_blond3/wakes/\
tiled_pole_call_vs_baseline.py --baseline ../blond-baseline
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

REPOSITORY = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
BINS_PER_BUNCH = 32
BUNCH_SPACING = 800  # in bins
BIN_DT = 25e-9 / BUNCH_SPACING  # [s]
POLE_COUNTS = (1, 100, 1000)
BUNCH_COUNTS = (1, 64, 2048)


def measure() -> dict:
    """Host and GPU time per call, in [s], of the importable BLonD."""
    import cupy as cp  # type: ignore
    from cupyx.profiler import benchmark  # type: ignore

    from blond.core.backends.cuda.callables import CudaSpecials

    rng = np.random.default_rng(1)
    times = {}
    for n_poles in POLE_COUNTS:
        omega = 2 * np.pi * rng.uniform(0.2e9, 2e9, n_poles)
        quality = 10 ** rng.uniform(0, 4, n_poles)
        poles = cp.asarray(-omega / (2 * quality) + 1j * omega)
        residues = cp.asarray(
            rng.normal(size=n_poles) + 1j * rng.normal(size=n_poles)
        )
        for n_bunches in BUNCH_COUNTS:
            first_bins = BUNCH_SPACING * np.arange(n_bunches)
            offsets = (first_bins[:, None] + np.arange(BINS_PER_BUNCH)).ravel()
            n_bins = len(offsets)
            arguments = {
                "profile_time": cp.asarray(1e-6 + offsets * BIN_DT),
                "profile": cp.asarray(rng.uniform(0.0, 1.0, n_bins)),
                "carried_charge": cp.asarray([0.3]),
                "carried_is_counterrotating": False,
                "state_lag_dt": 0.25 * BIN_DT,
                "carried_lag_dt": 1.5 * BIN_DT,
                "poles": poles,
                "residues": residues,
                "is_counterrotating_beam": False,
                "counterrotating_pole_signs": cp.ones(n_poles),
                "factor": 1e-3,
                "bin_dt": BIN_DT,
                "states": cp.zeros(n_poles, dtype=np.complex128),
                "voltage": cp.zeros(n_bins),
                "voltage_threaded": cp.zeros((1, n_bins)),
            }
            result = benchmark(
                CudaSpecials.wake_from_pole_residue,
                kwargs=arguments,
                n_repeat=200,
                n_warmup=20,
            )
            times[f"{n_poles} poles, {n_bins} bins"] = (
                float(np.median(result.cpu_times)),
                float(np.median(result.gpu_times[0])),
            )
    return times


def run_in(checkout: str) -> dict:
    """`measure` in a process importing BLonD from `checkout`."""
    environment = dict(os.environ, PYTHONPATH=os.path.abspath(checkout))
    output = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--measure"],
        env=environment,
        cwd=os.path.abspath(checkout),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(output.strip().splitlines()[-1])


def main() -> None:
    """Alternate the two checkouts and print the medians."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--baseline", help="the other BLonD checkout")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--measure", action="store_true", help="internal")
    args = parser.parse_args()
    if args.measure:
        print(json.dumps(measure()))
        return
    rounds = {"baseline": [], "current": []}
    for _ in range(args.rounds):
        rounds["baseline"].append(run_in(args.baseline))
        rounds["current"].append(run_in(REPOSITORY))
    print(
        f"{'case':24s} {'host base':>10s} {'host now':>10s}"
        f" {'GPU base':>10s} {'GPU now':>10s}   [us]"
    )
    for case in rounds["current"][0]:
        medians = [
            np.median([r[case][side] for r in rounds[which]]) * 1e6
            for side in (0, 1)
            for which in ("baseline", "current")
        ]
        print(f"{case:24s}" + "".join(f" {m:10.1f}" for m in medians))


if __name__ == "__main__":
    main()
