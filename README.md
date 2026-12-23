<div align="center">
<img src="resources/BLonD3_centered.png" alt="drawing" width="300"/>
</div>

[![Pipeline Status](https://gitlab.cern.ch/blond/BLonD/badges/blonder/pipeline.svg)](https://gitlab.cern.ch/blond/BLonD/-/commits/blonder) [![Coverage Report](https://gitlab.cern.ch/blond/BLonD/badges/blonder/coverage.svg)](https://gitlab.cern.ch/blond/BLonD/-/commits/blonder) [![Latest Release](https://gitlab.cern.ch/blond/BLonD/-/badges/release.svg)](https://gitlab.cern.ch/blond/BLonD/-/releases) [![PyPi](https://img.shields.io/pypi/v/blond.svg)](https://pypi.org/project/blond/) [![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](https://www.python.org) [![Documentation Pages](https://img.shields.io/badge/docs-sphinx-blue)](https://blond-code.docs.cern.ch/)


# Beam Longitudinal Dynamics Code (BLonD)




> CERN code for the simulation of longitudinal beam dynamics in synchrotrons.


**BLonD** is a Python-based simulator for **longitudinal beam dynamics** in circular particle accelerators. It models complex phenomena based on **macro-particle tracking**, such as:

* Beam-induced voltages
* Beam and cavity feedback mechanisms

BLonD also features **parallel backends** for efficient execution on both **CPUs** and **GPUs**, enabling scalable and high-performance simulations.
It also ships with the [**BLonD Assistant**](#blond-assistant-ai-helper), an AI skill that helps you set up and debug simulations effectively.


## Dependencies

* [Python 3.11+](https://www.python.org/downloads/)
* [Git](https://git-scm.com/)
* Optional
    * C++ on Linux: [GCC (recommended)](https://gcc.gnu.org/install/), `icc` or `clang`
    * C++ on Windows: [mingw-w64](https://winlibs.com/#download-release)
    * CUDA Compiler Driver - [NVCC](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/)

## Installation

### Your own simulation study (recommended)

Start from the [BLonD 3 Simulation Template](https://gitlab.cern.ch/blond/blond3-simulation-template).
It installs BLonD 3 with uv, contains an example study with tests, explains how to edit BLonD itself alongside your study, and, at CERN, how to run simulations on LXPlus/HTCondor.

### Into an existing environment

BLonD 3 is not on PyPI yet: `pip install blond` still installs BLonD 2. Install BLonD 3 from GitLab instead:
```bash
pip install "blond @ git+https://gitlab.cern.ch/blond/BLonD.git@blonder"
```
or, if a GPU is available, with CUDA 12 or CUDA 13:
```bash
pip install "blond[gpu_cuda12] @ git+https://gitlab.cern.ch/blond/BLonD.git@blonder"
```
```bash
pip install "blond[gpu_cuda13] @ git+https://gitlab.cern.ch/blond/BLonD.git@blonder"
```
With uv, use `uv add` with the same argument.

### Developing BLonD

Follow the [Developer Guide](CONTRIBUTING.md) for an editable installation of BLonD itself.

### Configuration
Optional backends can be compiled after installation using the commands `blond-compile-cpp` or `blond-compile-cuda`
for improved performance. The backend can be selected in Python using ```setup_backend(...)```.

NB: check your cuda version with `nvidia-smi`, to ensure you select the correct optional dependency.


## Documentation
See full documentation [here](https://blond-code.docs.cern.ch/).


## Usage
A collection of examples can be found in the folder [blond/examples](blond/examples).

Below, a basic example for a beam in LHC at flat-bottom is given.
```python
import matplotlib.pyplot as plt

from blond import (
    Ring,
    SingleHarmonicRFStation,
    ConstantMagneticCycle,
    proton,
    Simulation,
    DriftSimple,
    Beam,
    BiGaussian,
    setup_backend,
    momentum_compaction_factor,
)

setup_backend("auto")  # set any backend you want

ring = Ring(26658.883)  # general definition of ring
rf_station_1 = SingleHarmonicRFStation(harmonic=35640, voltage=6e6, phi_rf=0)
drift1 = DriftSimple(orbit_length=26658.883, momentum_compaction_factor=momentum_compaction_factor(transition_gamma=55.759505))
ring.add_elements([rf_station_1, drift1])  # add elements that resemble one turn

# Define the ramp
magnetic_cycle = ConstantMagneticCycle(value=450e9, reference_particle=proton)

# Define the general beam properties
beam1 = Beam(intensity=1e9, particle_type=proton)

# Assemble simulation, will trigger late-init processes that link the
# objects together
sim = Simulation(ring=ring, magnetic_cycle=magnetic_cycle)
sim.print_one_turn_execution_order()

# As the physics case is defined in the simulation,
# the beam can be populated with particles according to the separatrix.
sim.prepare_beam(
    beam=beam1,
    preparation_routine=BiGaussian(sigma_dt=0.1e-9, n_macroparticles=1e6),
)

plt.figure(0)
plt.subplot(2, 1, 1)
plt.title("Beam before simulation")
beam1.plot_hist2d()

# Artificially introduce offset to show filamentation
dts = beam1.write_partial_dt()
dts += 0.05e-9

sim.run_simulation(
    beams=(beam1,),

    n_turns=10_000,
)
plt.figure(0)
plt.subplot(2, 1, 2)
plt.title("Beam after simulation")
beam1.plot_hist2d()
plt.tight_layout()
plt.show()
```

## BLonD Assistant (AI helper)

This repository ships a **`blond-assistant`** agent skill (in `.agents/skills/`,
alongside two others — see the table below) that turns an AI coding assistant
into a BLonD expert.
It knows the simulation building blocks (`Ring`, RF stations, `Drift`, `Beam`,
`MagneticCycle`, `WakeField`, profiles, observations, …) and the idiomatic way
to assemble them, and points to the relevant `blond/examples/` and docs.

Use it to:

* scaffold a new simulation input file,
* debug or explain an existing BLonD script,
* add intensity effects (wakes/impedances), backends, or observations,
* look up the exact parameters of a BLonD class.

It works with any assistant that supports the skill format — **Claude Code**,
**GitHub Copilot CLI**, **Gemini CLI**, and **Codex** — and activates
automatically when you mention BLonD topics.

### Installing the assistant

**For Claude Code there is nothing to install.** `.agents/skills/` is the
source of truth, and the `sync-agent-docs` pre-commit hook mirrors it verbatim
into `.claude/skills/`, which is tracked — so a fresh clone already has the
skills where Claude Code looks for them. Do not `cp` or `ln -s` over that
mirror: the hook regenerates it from `.agents/skills/` and will overwrite a
hand-made copy, and a symlink in its place fights the hook on every commit.
Edit `.agents/skills/`, and let the hook rewrite `.claude/skills/`,
`CLAUDE.md` and `AGENTS.md`.

For other assistants, point them at `.agents/skills/`, or copy the folder into
their respective skills directory (e.g. Copilot CLI / Gemini CLI plugin paths).
No additional dependencies are required — the skills are plain Markdown.

Three skills ship in this repo:

| skill | use it for |
|---|---|
| `blond-assistant` | *using* BLonD — writing and debugging simulation input files against the public API |
| `blond-dev` | *developing* BLonD itself — backends, tests, docs, pre-commit and CI gotchas |
| `blond-migration` | *porting* BLonD 2 scripts to the BLonD 3 API |

## Contributing

See the [Developer Guide](CONTRIBUTING.md) if you want to contribute.

## Further Reading

[Repository](https://gitlab.cern.ch/blond/BLonD)

[Documentation](https://blond-code.docs.cern.ch/)

[Project website](http://blond.web.cern.ch)



## Copyright Notice

*Copyright 2019-2026 CERN. This software is distributed under the terms of the
GNU General Public Licence version 3 (GPL Version 3), copied verbatim in
the file LICENSE.txt. In applying this licence, CERN does not waive the
privileges and immunities granted to it by virtue of its status as an
Intergovernmental Organization or submit itself to any jurisdiction.*
