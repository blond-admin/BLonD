# BLonD API Reference

## Table of Contents
1. [Ring](#ring)
2. [RF Stations](#rf-stations)
3. [Cavity Feedbacks](#cavity-feedbacks)
4. [Drift](#drift)
5. [Magnetic Cycles](#magnetic-cycles)
6. [Beam & Particles](#beam--particles)
7. [Simulation](#simulation)
8. [Beam Preparation](#beam-preparation)
9. [Observations](#observations)
10. [Intensity Effects](#intensity-effects)
11. [Backends](#backends)
12. [Utility helpers](#utility-helpers)

---

## Ring

```python
from blond import Ring
ring = Ring(circumference: float)
```

- `circumference` — machine circumference in metres
- `ring.add_elements(elements, reorder=True)` — add a list/tuple of elements
  - `reorder=True`: BLonD sorts elements into the canonical order (drifts → RF → wakefields → profiles)
  - `reorder=False`: use your explicit ordering (required for multi-section machines)
- `ring.add_element(element, section_index=0)` — singular variant; adds one element
- `ring.circumference` — read back circumference

---

## RF Stations

### SingleHarmonicRFStation

```python
from blond import SingleHarmonicRFStation
rf = SingleHarmonicRFStation(
    harmonic=None,        # harmonic number h (integer)
    voltage=None,         # peak RF voltage [V]
    phi_rf=None,          # RF phase offset [rad]
    section_index=0,      # section index for multi-section rings
)
```

Attributes (can also be set after construction):
- `rf.harmonic` — harmonic number
- `rf.voltage` — RF voltage [V]
- `rf.phi_rf_design` — design/target RF phase [rad]
- `rf.phi_rf` — actual instantaneous phase [rad] (read/write)
- `rf.schedule(attribute, value)` — schedule a per-turn array for any attribute
  - e.g. `rf.schedule("phi_rf_design", noise_array)` for RF noise

### MultiHarmonicRFStation

```python
from blond import MultiHarmonicRFStation
import numpy as np
rf = MultiHarmonicRFStation(
    voltage=np.array([V1, V2, ...]),       # voltages per harmonic [V]
    phi_rf=np.array([phi1, phi2, ...]),    # phases per harmonic [rad]
    harmonic=np.array([h1, h2, ...]),      # harmonic numbers
    n_harmonics=N,                          # number of harmonics
    main_harmonic_idx=0,                    # index of the fundamental harmonic
    section_index=0,
)
```

---

## Cavity Feedbacks

Beam loading and generator regulation of one RF station, on the complex (IQ)
antenna-voltage envelope. It already contains the fundamental mode's beam
loading: do not add a `WakeField` for the same mode. Physics and validation:
`docs/feedbacks/mucol_cavity_feedback.rst`; recording:
[Cavity-feedback observations](#cavity-feedback-observations). Not exported from
`blond`; import from the submodules.

### IQCavityFeedbackCoarseGrid

```python
from blond.physics.feedbacks.cavity_feedback import IQCavityFeedbackCoarseGrid
feedback = IQCavityFeedbackCoarseGrid(
    profile,                          # StaticProfile, one per station
    R_over_Q: float,                  # R/Q of one whole cavity [Ohm], circuit convention
    Q_L: float,                       # loaded quality factor
    generator_current_bias: complex,  # generator current per cavity [A]
    n_cavities,                       # cavities in the station (may be fractional)
    initial_voltage=30.0e6,           # antenna voltage per cavity at the start [V]
    n_rf_periods_per_coarse_grid=1,   # coarse step [RF periods]: whole number or 0.5
    delta_omega_cavity_resonance=0.0, # detuning omega_res - omega_rf [rad/s]
    second_order_fine_grid_solver_enable=False,  # more accurate on coarse bins
    controller=None,                  # None: constant generator_current_bias
    voltage_setpoint=None,            # per cavity [V], real > 0; None: station voltage / n_cavities
    controller_update_interval=1,     # coarse cells per controller sample
    n_pretrack=None,                  # turns of constant-current fill replacing initial_voltage
    injection_voltage=None,           # start where that fill reaches this |V| [V]
    harmonic_index=0,                 # overwritten by the slot it is attached at
    setpoint_feedforward=None,           # FeedforwardTable [V], added to the setpoint
    generator_current_feedforward=None,  # FeedforwardTable [A], added to the bias; needs a controller
)
feedback.generator_power()            # klystron power per cavity [W], last passage
```

- `R_over_Q` is `V^2 / (2 omega U)` as in `Resonators`: half the linac value, and for the
  whole multi-cell cavity, not per cell (nine-cell TESLA: 518 Ohm).
- Currents, setpoint and coarse grids are per cavity; the station's `voltage` and
  `antenna_voltage_fine_grid` are the station total.
- Bias that holds `V` per cavity without beam:
  `V / R_over_Q * (1 / (2 * Q_L) - 1j * delta_omega_cavity_resonance / omega_rf)`.
- The detuning is relative to the moving RF: on a ramp the resonance follows it.

### Generator controllers

```python
from blond.physics.feedbacks.generator_current_controller import (
    GeneratorCurrentPIController,
    GeneratorCurrentPController,            # the same without gain_integral, anti_windup
    current_limit_from_power,               # (power [W], R_over_Q, Q_L) -> max_output [A]
    klystron_time_constant_from_bandwidth,  # (bandwidth [Hz], attenuation_db=1.0) -> [s]
)
controller = GeneratorCurrentPIController(
    gain_proportional: float,         # K_p [A/V]
    gain_integral: float,             # K_i [A/(V s)]
    generator_current_bias: complex,  # [A]; the same value as the feedback's
    n_delay=0,                        # loop delay [controller samples]
    max_output=None,                  # klystron limit on |I_gen| [A]; None: no limit
    anti_windup="conditional",        # clamped: freeze the integral; "directional":
                                      # drop only the increment's outward part
    klystron_time_constant=0.0,       # one-pole klystron after the clamp [s]; 0: none
)
```

- `n_delay` counts controller samples: the delay is `n_delay *
  controller_update_interval * n_rf_periods_per_coarse_grid * t_rf`. Rescale it
  when changing the update interval.
- Controllers hold state (delay line, integral): one instance per station.
- `FeedforwardTable(values, cells_per_entry, first_cell=0)` from
  `blond.physics.feedbacks.feedforward_table` is a complex programme on the
  feedback's running count of coarse cells, zero outside its range. BLonD applies
  such tables, it does not compute them.

### StationPhaseLoop

Beam phase loop of one station, run on its feedback's controller samples.

```python
from blond.physics.feedbacks.station_phase_loop import GainSchedule, StationPhaseLoop
loop = StationPhaseLoop(              # keyword-only; attaches itself to the feedback
    feedback=feedback,                # carries at most one loop
    reference_phase: float,           # target of omega_rf * mean(dt) [rad]
    gain: float,                      # RF phase per phase error [1]; 0 only records
    gain_schedule=None,               # GainSchedule, replaces gain
    n_delay=1,                        # latency [controller samples]
    offset_programme=None,            # real FeedforwardTable [rad], added to the output
    integral_gain=0.0,                # per radian of error and passage [1]
    integral_gain_schedule=None,      # GainSchedule, replaces integral_gain
    record=None,                      # StationPhaseLoopRecord; None: its own
    name=None,
)
schedule = GainSchedule(gains=(0.1, 0.2), cells_per_entry=1000, first_cell=0)
times, errors, corrections = loop.record.as_arrays()   # [s], [rad], [rad] per passage
```

A `GainSchedule` runs on the same cell count but holds its end values outside its
range. The loop acts on every passing bunch, of either beam, and writes
`station.phi_rf_loop`.

### Attaching and layout rules

Pass `cavity_feedback=feedback` to the station constructor, or call
`station.attach_cavity_feedback(feedback)` before the run. A
`MultiHarmonicRFStation` takes a list with one feedback or `None` per harmonic;
its `attach_cavity_feedback` also takes one feedback with `harmonic_index=`.

- **Frequency**: a nonzero station `delta_omega_rf` raises `NotImplementedError`
  (no global frequency loop); use `StationPhaseLoop`.
- **Profile**: must be a `StaticProfile`, with bins no wider than a coarse step.
  The feedback fills it at every passage, so it need not be a ring element.
  Particles outside its window get no RF voltage (warned once per station).
- **Harmonic**: whole RF periods between stations; for half-drift / station /
  half-drift sections, `harmonic % (2 * n_sections) == 0`. Anything else raises.
- **Counter-rotating beams**: mirror-symmetric half-drift / station / half-drift
  sections, an even number of them, added with `reorder=False`. A station where
  the beams meet raises `NotImplementedError`.

```python
# Two counter-rotating beams, two stations, one turn
import numpy as np
from blond import (Beam, ConstantMagneticCycle, DriftSimple, Ring, Simulation,
                   SingleHarmonicRFStation, StaticProfile, mu_minus, mu_plus)
from blond.physics.feedbacks.cavity_feedback import IQCavityFeedbackCoarseGrid
from blond.physics.feedbacks.generator_current_controller import (
    GeneratorCurrentPIController)

circumference, energy, n_sections, harmonic = 5990.0, 63e9, 2, 25900
n_cavities, v_cavity, r_over_q, q_l = 2, 0.5e6, 518.0, 1.29e6
cycle = ConstantMagneticCycle(
    value=energy, reference_particle=mu_plus, in_unit="total energy")
t_rf = cycle.get_t_rev_init(circumference, particle_type=mu_plus) / harmonic
bias = v_cavity / (2 * r_over_q * q_l) + 0j   # on resonance, no beam
k_p = 0.1 / (r_over_q * 2 * np.pi)            # demonstration gain
ring = Ring(circumference, check_section_indices=False)
for i in range(n_sections):
    feedback = IQCavityFeedbackCoarseGrid(
        profile=StaticProfile(t_rf, 2 * t_rf, n_bins=256, section_index=i),
        R_over_Q=r_over_q, Q_L=q_l, n_cavities=n_cavities,
        generator_current_bias=bias, initial_voltage=v_cavity,
        controller=GeneratorCurrentPIController(
            k_p, k_p / (30 * t_rf), bias, n_delay=2),
    )
    station = SingleHarmonicRFStation(
        voltage=n_cavities * v_cavity, phi_rf=0.0, harmonic=harmonic,
        cavity_feedback=feedback, section_index=i)
    before, after = (DriftSimple(
        circumference / n_sections / 2, section_index=i,
        momentum_compaction_factor=1.04e-3) for _ in range(2))
    ring.add_elements([before, station, after], reorder=False)
beams = []
for particle, counter_rotating in ((mu_plus, False), (mu_minus, True)):
    beam = Beam(1e10, particle, is_counter_rotating=counter_rotating)
    beam.reference.total_energy = energy
    beam.setup_beam(dt=np.random.normal(1.5 * t_rf, 0.06 * t_rf, 1000),
                    dE=np.random.normal(0.0, 10e6, 1000))
    beams.append(beam)
Simulation(ring=ring, magnetic_cycle=cycle).run_simulation(beams, n_turns=1)
print(np.abs(feedback.antenna_voltage_fine_grid).min())  # just below 1e6 V: beam loading
```

---

## Drift

```python
from blond import DriftSimple, momentum_compaction_factor
drift = DriftSimple(
    orbit_length: float,                    # length of drift section [m]
    momentum_compaction_factor=None,        # α (float or result of helper)
    section_index=0,
)
# or set after construction:
drift.momentum_compaction_factor = momentum_compaction_factor(transition_gamma=55.76)
```

### momentum_compaction_factor helper

```python
from blond import momentum_compaction_factor
alpha = momentum_compaction_factor(transition_gamma=γ_tr)
# Returns α = 1/γ_tr²  (non-relativistic approximation for large γ_tr)
```

### ReferenceEnergyChange

For multi-section ramps where the reference energy changes mid-turn:
```python
from blond import ReferenceEnergyChange
rec = ReferenceEnergyChange(section_index=i)
```

---

## Magnetic Cycles

All cycles accept `in_unit` with options:
- `"momentum"` (default) — synchronous momentum [eV/c]
- `"total energy"` — total energy [eV]
- `"kinetic energy"` — kinetic energy [eV]
- `"bending field"` — magnetic rigidity [T·m]

### ConstantMagneticCycle

No acceleration — flat energy throughout simulation.
```python
from blond import ConstantMagneticCycle, proton
cycle = ConstantMagneticCycle(
    value: float,               # energy/momentum value
    reference_particle=proton,
    in_unit="momentum",         # unit of value
)
```

### MagneticCyclePerTurn

Turn-by-turn energy ramp (most common for acceleration).
```python
from blond import MagneticCyclePerTurn
import numpy as np
cycle = MagneticCyclePerTurn(
    value_init: float,                    # energy at turn 0
    values_after_turn: np.ndarray,        # energy after each turn, shape (N_TURNS,)
    reference_particle=proton,
    in_unit="momentum",
)
```
Note: `len(values_after_turn)` must equal `N_TURNS` passed to `run_simulation`.

### MagneticCycleByTime

Energy ramp defined by interpolation over continuous time.
```python
from blond import MagneticCycleByTime
import numpy as np
cycle = MagneticCycleByTime(
    reference_particle=proton,
    base_time: np.ndarray,       # time points [s]
    base_values: np.ndarray,     # energy values at each time point
    in_unit="momentum",
    interpolator=np.interp,      # interpolation function (default: np.interp)
)
```

### MagneticCyclePerTurnAllRFStations

Full control over each RF station's energy contribution per turn.
```python
from blond.cycles.magnetic_cycle import MagneticCyclePerTurnAllRFStations
cycle = MagneticCyclePerTurnAllRFStations(
    value_init: float,
    values_after_rf_station_per_turn: np.ndarray,  # shape (n_rf_stations, N_TURNS)
    reference_particle=proton,
    in_unit="momentum",
)
```

---

## Beam & Particles

### Beam

```python
from blond import Beam, proton
beam = Beam(
    intensity: float,          # number of real particles (not macroparticles)
    particle_type=proton,
)
```

Key methods/attributes:
- `beam.read_partial_dt()` — view of time coordinates [s] (read-only reference)
- `beam.write_partial_dt()` — writable view of time coordinates [s]
- `beam.read_partial_dE()` — view of energy deviation coordinates [eV]
- `beam.write_partial_dE()` — writable view of energy deviation coordinates [eV]
- `beam.intensity` — total real particle count
- `beam.plot_hist2d()` — quick 2D phase space histogram (requires matplotlib)

For multi-bunch:
```python
from blond import make_multibunch_beam
beam = make_multibunch_beam(n_bunches=4, intensity_per_bunch=1e9, particle_type=proton)
```

### Particle types

```python
from blond import proton, electron, positron, mu_plus, mu_minus, uranium_29
```

The muons carry their decay rate, but the decay is off by default:
```python
beam = Beam(intensity=2.7e12, particle_type=mu_plus.with_decay_active())
```
Every element that advances the reference time (e.g. a drift) then scales
`beam.intensity` by `exp(-time_elapsed * decay_rate / gamma)`. The number of
macroparticles is unchanged.

### EmptyBeam

Beam with no particles (useful for testing machine setup):
```python
from blond import EmptyBeam
beam = EmptyBeam(particle_type=proton)
```

---

## Simulation

### Construction

```python
from blond import Simulation

# Explicit (recommended):
sim = Simulation(ring=ring, magnetic_cycle=cycle)

# Auto-discover from local variables (convenient for scripts):
sim = Simulation.from_locals(locals())
# WARNING: all components must be defined BEFORE this call
```

### Key methods

```python
sim.print_one_turn_execution_order()    # print element execution order (debugging)

sim.prepare_beam(
    beam=beam,
    preparation_routine=BiGaussian(...),
)

sim.run_simulation(
    beams=(beam,),                # tuple of beams
    n_turns=int(1e4),
    observe=(obs1, obs2, ...),   # optional observation objects
    callbacks=my_function,       # optional: called each turn with (sim, beam)
)

# Load previously saved results instead of rerunning:
sim.load_results(
    beams=(beam,),
    n_turns=N_TURNS,
    observe=(obs1, obs2, ...),
)
```

---

## Beam Preparation

### BiGaussian (standard, most common)

```python
from blond import BiGaussian
routine = BiGaussian(
    sigma_dt: float,            # time spread σ_t [s]
    sigma_dE=None,              # energy spread σ_E [eV] (optional, matched if None)
    n_macroparticles=1e6,       # number of macroparticles (can be float)
    seed=1,                     # random seed for reproducibility
    reinsertion=False,          # re-insert lost particles back into bucket
)
```

### SemiEmpiricMatcher (experimental, physics-based)

```python
from blond.experimental import SemiEmpiricMatcher
routine = SemiEmpiricMatcher(
    n_macroparticles=1e6,
    seed=0,
    hamilton_max=1e-6,          # Hamiltonian cutoff
    density_modifier=1.0,       # density profile sharpness
    time_limit=(t_min, t_max),  # phase space time window [s]
    maxiter_intensity_effects=0,
)
```

### FilamentationMatcher (experimental, brute-force filamentation)

```python
from blond.experimental import FilamentationMatcher
routine = FilamentationMatcher(
    time_limit=(t_min, t_max),       # phase space time window [s]
    energy_limit=(e_min, e_max),     # energy window [eV]
    n_macroparticles=3000,
    n_iter=1000,                     # number of filamentation iterations
    every_iter_to_plot=10,           # animate every N iterations (optional)
    animate=False,
    purge_limit_time=(t_min, t_max), # time window for purging lost particles [s]
    purge_limit_energy=(e_min, e_max),
    purge=True,
)
```

### XsuiteRFBucketMatcher (requires xpart)

```python
from blond.interfaces.xsuite import XsuiteRFBucketMatcher
from xpart.longitudinal.rfbucket_matching import QGaussianDistribution
routine = XsuiteRFBucketMatcher(
    distribution_type=QGaussianDistribution,
    sigma_z=2.5e-9 / 4,        # bunch length [m or s depending on version]
    n_macroparticles=int(1e3),
    seed=42,
)
```

---

## Observations

All observations share:
- `each_turn_i: int` — record every Nth turn (1 = every turn)
- `folder: str` (optional) — path prefix for saving/loading data

### BeamObservationOncePerTurn

Records full phase space (dt, dE) of all macroparticles once per turn.
```python
from blond import BeamObservationOncePerTurn
obs = BeamObservationOncePerTurn(each_turn_i=1)
# After simulation:
obs.dts     # shape (n_recorded_turns, n_macroparticles) [s]
obs.dEs     # shape (n_recorded_turns, n_macroparticles) [eV]
obs.flags   # particle status flags
```

Alias: `BeamObservationOncePerTurn` (same class, different import name).

### RFStationPhaseObservation

Tracks RF station parameters turn by turn.
```python
from blond import RFStationPhaseObservation
obs = RFStationPhaseObservation(each_turn_i=1, rf_station=rf)
# After simulation:
obs.phases    # RF phase [rad], shape (n_recorded_turns, n_harmonics)
obs.omegas    # angular frequency [rad/s]
obs.voltages  # RF voltage [V]
```

### StaticProfileObservation

```python
from blond import StaticProfileObservation
obs = StaticProfileObservation(each_turn_i=1, profile=profile, obs_per_turn=1)
obs.hist_y   # shape (n_observations, n_bins)
```

### BeamHist2dOncePerTurn

Records a 2D histogram of the phase space (dt vs dE) once per turn.
```python
from blond import BeamHist2dOncePerTurn
obs = BeamHist2dOncePerTurn(each_turn_i=1)
```

### BeamStatisticsOncePerTurn

Records summary beam statistics (bunch position, energy spread, etc.) once per turn.
```python
from blond.handle_results.observables import BeamStatisticsOncePerTurn
obs = BeamStatisticsOncePerTurn(each_turn_i=1)
# After simulation:
obs.bunch_position   # mean dt [s], shape (n_recorded_turns,)
obs.energy_spread    # rms dE [eV], shape (n_recorded_turns,)
```

### BeamObservationInRingElement

```python
from blond import BeamObservationInRingElement
obs = BeamObservationInRingElement(each_turn_i=1)
```

### BunchObservationMetaParams (per beam, counter-rotating aware)

A *ring element* (`blond.handle_results.observables_as_elements`) that records
`mean_dt`, `sigma_dt`, `mean_dE`, `sigma_dE`, `rms_emittance`, `total_energy`
and `intensity` where it sits in the element list, at that beam's own passage.
The once-per-turn observables above bind `beams[0]` only; this one takes a
`beam=` filter, so a counter-rotating run gets one instance per beam. Placing
one per beam behind every RF station gives `n_sections` samples per turn
(`turns` carries the fractional turn via `turn_fraction`); one at each beam's
own end of turn -- the end of the list for the co-rotating beam, its *start*
for the counter-rotating one, which walks the list backwards -- gives the
once-per-turn record.

```python
stats_co = BunchObservationMetaParams(
    each_turn_i=1, beam=beam_co, section_index=i, label="co_rotating",
    turn_fraction=(i + 0.5) / n_sections,
)
ring.add_elements([..., station, stats_co, ...], reorder=False)
```

All statistics of a sample come from one pass over the particles. With several
bunches, list the filled buckets to get the statistics of each bunch, still in
one pass (a loop over the bunches would cost one pass each):

```python
stats = BunchObservationMetaParams(
    each_turn_i=1,
    filled_buckets=[0, 10, 20],  # RF bucket numbers, counted from 0
    rf_station=station,          # its main harmonic defines the buckets
    bucket_start_phase=0.0,      # omega_rf * dt + phi_rf where bucket 0 starts
)
stats.sigma_dt           # shape (n_samples, 3), as mean_dt, rms_emittance, ...
stats.n_macroparticles   # shape (n_samples, 3), particles per bucket
stats.n_outside_buckets  # shape (n_samples,), particles elsewhere
```

With the default `bucket_start_phase=0` a bunch at phase `pi` is centred in
bucket 0 (positive charge and voltage above transition); use `-np.pi` for
bunches around phase 0 (below transition). The same numbers for a beam at hand:
`phase_space_statistics` and `phase_space_statistics_per_bucket` in
`blond.core.backends.mpi_distributed.callables`.

### Cavity-feedback observations

All in `blond.handle_results.observables`, for an `IQCavityFeedback*` feedback:

| class | records | cost |
|---|---|---|
| `IQCavityFeedbackObservation` | the full coarse and fine grids, once per turn | one station only |
| `FullTurnCavityObservation` | the coarse grid at *every* passage of both counter-rotating beams, so the union covers the whole turn; also the reflected current | one station, large |
| `CavityEnvelopeSummary` | min / mean / max / end `|V_ant|` and end phase of the coarse envelope, once per turn | five scalars: every station |
| `ControllerCorrectionSummary` | the loop's amplitude and phase correction, charge-weighted over the profile (what the *bunch* received) plus window mean and spread | six scalars: every station |

The two summaries can be handed to `run_simulation(observe=...)` (end-of-turn
state) or attached to a station with `station.add_observable(beam, summary)`,
which fires at that beam's own passage so both counter-rotating passages are
kept.

### SimulationObservation / DriftObservation

```python
from blond import SimulationObservation, DriftObservation
```

### Custom observations

Subclass `ObservablesEndOfTurnBase` from `blond.handle_results.observables`
and implement `on_run_simulation()` and `update()`.

---

## Intensity Effects

Intensity effects (collective effects / wake fields) require:
1. A **Profile** (beam profile / line density)
2. A **WakeField** with sources and a solver

### Profiles

```python
from blond import StaticProfile
profile = StaticProfile(
    cut_left: float,    # left edge of profile window [s]
    cut_right: float,   # right edge [s]
    n_bins: int,        # number of bins
    section_index=0,
)
# Convenience: from_rad() creates profile in rad units
profile = StaticProfile.from_rad(phi_left, phi_right, n_bins, t_period)  # t_period: 2 pi, e.g. t_rf
```

```python
from blond import DynamicProfileConstNBins
profile = DynamicProfileConstNBins(
    n_bins: int,        # number of bins (edges adapt to beam extent each turn)
    section_index=0,
)
```

```python
from blond import EquidistantMultiProfile
profile = EquidistantMultiProfile(
    filling_pattern,    # boolean array — True for filled buckets
    bins_per_profile,   # number of bins per individual bucket profile
    offset=0.0,         # offset all profiles by this amount
    section_index=0,
)
# For multi-bunch beams with sparse fill patterns
```

Profile attributes:
- `profile.hist_x` — bin centres [s]
- `profile.hist_y` — bin amplitudes (line charge density)

### WakeField

```python
from blond import WakeField
wakefield = WakeField(
    sources: tuple,     # tuple of impedance/wake sources (see below)
    solver,             # wake field solver (see below)
    profile=None,       # if None, uses the Profile already in the ring
)
```

**Sources:**

```python
from blond import Resonators
wake = Resonators(
    R_shunt,    # shunt impedance [Ω], array or scalar
    f_res,      # resonant frequency [Hz], array or scalar
    Q_factor,   # quality factor, array or scalar
)
```

```python
from blond import InductiveImpedance
wake = InductiveImpedance(Z_over_n: float)  # broadband inductive impedance [Ω]
```

```python
from blond import ImpedanceTableFreq
wake = ImpedanceTableFreq.from_file(filepath, reader)
# reader is a class that parses the file format (see blond.physics.impedances.readers)
```

**Solvers:**

```python
from blond import PeriodicFreqSolver
solver = PeriodicFreqSolver(t_periodicity=1/f_rev)   # frequency-domain, periodic
# t_periodicity=None for non-periodic

from blond import TimeDomainFftSolver
solver = TimeDomainFftSolver()   # time-domain FFT solver

from blond import InductiveImpedanceSolver
solver = InductiveImpedanceSolver()   # fast solver for pure inductive impedance
```

**Accessing results:**
```python
wakefield.induced_voltage   # induced voltage array [V]
```

### WakeFieldObservation

```python
from blond.handle_results.observables import WakeFieldObservation
obs = WakeFieldObservation(each_turn_i=1, wakefield=wakefield, obs_per_turn=1)
obs.induced_voltage   # shape (n_observations, n_bins)
```

---

## Losses

### BoxLosses

Flags or removes particles outside a rectangular phase-space box each turn.
```python
from blond import BoxLosses
losses = BoxLosses(
    purge_flagged_macroparticles=True,  # True = remove; False = only flag
    t_min=None,   # lower time bound [s]
    t_max=None,   # upper time bound [s]
    e_min=None,   # lower energy bound [eV]
    e_max=None,   # upper energy bound [eV]
)
ring.add_elements([..., losses], reorder=True)
```

---

## Backends

```python
from blond import backend

backend.set_specials("cpp")    # compiled C++ (compile first: blond-compile-cpp)
backend.set_specials("cuda")   # GPU via CUDA (compile first: blond-compile-cuda)
backend.set_specials("numpy")  # pure NumPy (default, no compilation needed)

backend.is_gpu   # True if GPU backend active
```

Helper for programmatic backend selection:
```python
from blond import setup_backend
setup_backend("cpp")   # equivalent to backend.set_specials("cpp")
```

Backend classes (for type hints / advanced use):
```python
from blond import Numpy64Bit, Cupy64Bit
```

`copy_to_cpu(array)` — moves a CuPy array back to NumPy (no-op on NumPy arrays):
```python
from blond import copy_to_cpu
arr_np = copy_to_cpu(arr)
```

---

## Utility helpers

### UserDefinedElement

Base class for custom tracking elements inserted into the ring:
```python
from blond import UserDefinedElement
class MyElement(UserDefinedElement):
    def track(self, beam):
        ...   # modify beam.write_partial_dt() / write_partial_dE() each turn
```

See `custom_trackable.py` for a complete example.

### callers_relative_path

Resolves file paths relative to the calling script (useful for example scripts):
```python
from blond.handle_results.helpers import callers_relative_path
path = callers_relative_path("resources/my_file.txt", stacklevel=1)
```

### AllowPlotting

Context manager to enable plotting (BLonD suppresses matplotlib by default in
non-interactive mode):
```python
from blond import AllowPlotting
with AllowPlotting():
    plt.plot(...)
    plt.show()
```

### VariNoise (experimental)

Generate phase noise schedules for RF stations:
```python
from blond.cycles.noise_generators.vari_noise import VariNoise
noise_array = VariNoise(...).get_noise(n_turns=200)
rf.schedule("phi_rf_design", noise_array)
```

---

## Examples quick index

All examples are in `./blond/examples/scripts/`.

| File | What it shows |
|------|---------------|
| `minimum_working_example.py` | Simplest possible simulation (LHC, proton, stationary) |
| `EX_01_Acceleration.py` | Basic acceleration with observations and caching |
| `EX_01_Acceleration_no_beam.py` | Machine setup without beam (`DriftObservation`, `SimulationObservation`) |
| `EX_01_Acceleration_interrupted.py` | Interrupted / resumable simulation using `finalize`+`mainloop` |
| `EX_01_Acceleration_revolution_time.py` | Revolution time tracking with `DriftObservation` and `SimulationObservation` |
| `EX_01_Acceleration_match_density.py` | Beam preparation with density matching |
| `EX_01_Acceleration_sparse_profiles.py` | Multi-bunch sparse profiles with `EquidistantMultiProfile` |
| `EX_02_Main_long_ps_booster.py` | PS Booster with impedance tables and WakeField |
| `EX_03_RFnoise.py` | RF phase noise, `VariNoise`, `DynamicProfileConstNBins` |
| `EX_04_Stationary_multistation.py` | Multi-RF-station ring, two DriftSimple + two RF stations |
| `EX_05_Wake_impedance.py` | SPS with resonators, time-domain and frequency-domain solvers |
| `EX_05_Wake_impedance_pooled.py` | Wake impedance with pooled/parallelised solver |
| `EX_07_Xsuite_Matching.py` | XSuite RF bucket matching for beam preparation |
| `EX_08_MuCol_asynchronous_ramp.py` | Muon collider, `MagneticCycleByTime`, `mu_plus`, `ReferenceEnergyChange` |
| `EX_09_Semi_empiric_matcher.py` | `SemiEmpiricMatcher` beam preparation |
| `EX_10_MultiRFManipulation_TripleSplitting.py` | PS triple splitting with `MultiHarmonicRFStation` and `copy_to_cpu` |
| `EX_Filamentation_Matcher.py` | `FilamentationMatcher` brute-force beam preparation, multi-section ring |
| `EX_Synchrotron_Radiation.py` | Synchrotron radiation (`SynchrotronRadiationMaster`), `positron`, `BeamStatisticsOncePerTurn` |
| `EX_observable_as_element.py` | `BeamObservationInRingElement` placed inside the ring element order |
| `main_user.py` | Object-oriented helper class pattern, multi-harmonic, `WakeField` |
| `custom_trackable.py` | How to define a `UserDefinedElement` custom tracking element |
