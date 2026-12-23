# Muon-Collider Cavity Feedback — Work Context & Handoff

Working notes for the mucol cavity-feedback branch
(`blonder_feature/mucol_feedbacks`), started July 2026.

**Sync point: 2026-12-22, `f9f77d4ee` plus uncommitted work in the tree** (§6),
including the one-resonance model (§2.41). At that point the header and §0, §1,
§3–§6 were rewritten or checked against the code. §2 is a dated log: entries
keep the names and numbers of their day, and where one no longer describes the
code it carries a **Superseded** note.

**What this file is.** A maintainer's handoff map: the invariants, the
decisions (including the rejected ones and the user directives behind them),
the module layout, and the open questions. It is a working note: it is not
published documentation and is not to be merged into `blonder`.

**What it is not.** It is not the design doc and it is not the test
inventory. Those are:

- `docs/feedbacks/mucol_cavity_feedback.rst` — design, including *Known
  limitations*.
- `docs/feedbacks/mucol_feedback_history.rst` — reasoning behind earlier
  fixes.
- `docs/tests/mucol_cavity_feedback_tests.rst` — test inventory.

The branch review and the list of open work live in the outer repo:
`docs/2026-12-08-blond-mucol-feedbacks-review.md` and
`docs/2026-12-22-blond-mucol-feedbacks-open-work.md`.

**Precedence.** The code wins over all of them. This file has asserted the
*opposite* of the code before, and has recorded a deletion that had not
happened (§3.2). **Grep before you rely on any claim here, absence claims
above all.**

---

## 0. Scope, constraints, and how to work in this repo

**Scope**: muon-collider (mucol) cavity feedbacks and their base classes.
Shared code (impedance solvers, `rf_beam_current`, `profiles.py`,
`rf_station.py`) was touched only where explicitly authorised.

**Hard invariants (must always hold):**

- **n = 1 / single-beam path bit-identical**: a refactoring must not change a
  single co-rotating beam's results by a bit, and a single counter-rotating
  µ⁻ beam must reproduce the co-rotating µ⁺ run bit-for-bit. A deliberate
  physics fix that moves a pin records the old value and the reason beside
  it.
- **Design RF only**: the coarse `rf_centers` geometry is a pure function of
  `calc_omega_rf_design` and the reference times, and the demodulation
  carrier and the generator drive run on the same clock. A station
  `delta_omega_rf` other than zero at the feedback's harmonic is refused
  with `NotImplementedError` (`_refuse_rf_frequency_offset`, at run start and
  at every passage). Decision 2026-12-22: a global frequency loop is
  incompatible with the MuCol architecture.
- **One cavity resonance**: the beam- and the generator-driven envelope part
  both ring at the design RF of every ring segment plus
  `delta_omega_cavity_resonance`. There is no phase between two resonance
  histories, pinned by `TestNoPhaseBetweenBeamAndGeneratorHistories`.
- **Phases never move the grid.** `phi_rf_design` and `phi_rf_loop` enter as
  demodulation and composition phases (§1.5). The one rotation applied to
  propagated state is the counter-rotation of the carried beam-sourced
  component where the RF reference *steps*.
- **`_segments` is the single source of truth** for the per-turn grid; the
  flat `_rf_centers` / `_rf_centers_lengths` arrays are derived from it
  (`_rebuild_grid_arrays`). Read through the public read-only properties
  `rf_centers`, `rf_centers_lengths` and `forward_offset`, pinned by
  `TestCoarseGridAccessorsAreStatedPublic`.
- **Every segment holds ≥ 2 coarse centres** (`RFCenterSegment.__post_init__`);
  see §2.12(b) for the gates that rely on it.
- **`harmonic_index` == list slot** on a `MultiHarmonicRFStation`. Attaching
  sets it from the slot; `_validate_multi_harmonic_slot` checks it at run
  start.
- `IQCavityFeedbackBase` keeps its name because
  `@requires(["IQCavityFeedbackBase"])` in `handle_results/observables.py`
  string-matches the MRO. `n_cavities` is legally `int | float` (a fractional
  effective-voltage scale) and must NOT be int-coerced.

**Guards a run can hit** (all deliberate):

- a `ProbeBeam` through a station with a cavity feedback raises `TypeError`
  (`_refuse_probe_beam_through_cavity_feedback`);
- two beams meeting at a station raise `NotImplementedError`
  (`_guard_simultaneous_passage`);
- a two-beam ring whose elements were reordered is refused;
- a layout that is not mirror-symmetric about the ring start stops a two-beam
  run on an empty segment, with a message naming the layout;
- `injection_voltage` without `n_pretrack` raises `ValueError`;
- a grid that does not sit on the RF bucket raises `ValueError`
  (`_assert_demodulation_frame_aligned`): `harmonic` must be divisible by
  `2 * n_sections`, and 0.5 is the only usable sub-step;
- charge in the last coarse cell, or a profile window longer than the forward
  segment, raises.

Not a guard, but a precondition: particles outside the feedback's profile
window get no RF voltage and fall behind the ramp. The window must cover the
whole bunch, tails included, before an emittance from a cavity-feedback run
is quoted.

**The LHC/SPS cavity feedbacks and their blond2 comparison suite were
removed on 2026-07-25.** The global beam feedbacks survived (`beam_feedback.py`
and the four modules under `accelerators/`, §4), so "LHC feedback removed"
does not mean "no LHC feedback code left". `rf_beam_current_partial` was
folded into `rf_beam_current`, and `helpers.py` was deleted
(`cavity_response_sparse_matrix` lives in `cavity_solvers.py`).

**Environment / gotchas:**

- **Repo layout.** This `BLonD/` checkout is a git **submodule** of the outer
  `muon-collider-blonder` repo, which owns `muon_collider_blonder/`, the study
  scripts and its own `tests/`. "The outer repo" below means that parent
  checkout. In a standalone BLonD clone there is no outer repo, and the
  cross-repo pins cannot be checked.
- **Running the tests.** There is no venv inside `BLonD/`; use the outer
  repo's **`.venv_312`** (Python 3.12.8), from the BLonD root:
  - Windows: `..\.venv_312\Scripts\python.exe -m pytest tests\unittests -m "not mpi" -n 8`
  - Linux/macOS: `../.venv_312/bin/python -m pytest tests/unittests -m "not mpi" -n 8`

  The `.venv` next to it is Python 3.14 without pytest: do not use it. A
  standalone clone needs its own venv, per `CONTRIBUTING.md`.
- `MPLBACKEND=Agg` is not needed: `BLonD/conftest.py` selects the backend when
  the variable is unset.
- **Docs.** `.venv_312` has Sphinx 9.1.0, numpydoc and nbsphinx, and pandoc
  and graphviz `dot` are on PATH. `docs/create_docs.sh` is what CI runs.
  `docs/create_docs.bat` is the Windows port and activates the outer
  `.venv_312`. Run one build at a time: two builds share `docs/examples/` and
  `docs/_build/` and wipe each other's files.
- **Pre-commit: commit only when all hooks pass** (`CLAUDE.md`, *MR / TDD
  workflow*). Several hooks are `language: system` with a bare `python`
  entry (`check copyright`, `sync-agent-docs`). If one fails because `python`
  resolves to the Microsoft Store stub or to MSYS2, that is a PATH problem:
  put a real CPython first on PATH and re-run until everything is green.
- **Skills**: edit `.agents/skills/` only. `sync-agent-docs` regenerates
  `CLAUDE.md`, `AGENTS.md` and `.claude/skills/` from it.
- Module-docstring summaries start on the line **after** the opening `"""`.
- All mucol test files gate debug plotting on `DEBUG_PLOT = False`; never
  leave it `True`.

---

## 1. Conventions and decisions the published docs do not own

The *physics* of §1.1/§1.2 is stated in the design RST's *Counter-rotating
beams*. What follows is the decision record behind it: why the conventions
are what they are, and what was rejected.

### 1.1 Direction-signed charge (counter-rotating beams)

`beam.signed_charge_with_direction()` (`blond/core/beam/base.py`, returns
`particle_type.charge * -1` for a counter-rotating beam) is used on **every
source-current site and every kick**. Sites (checked 2026-12-22):

- source: `feedbacks/beam_current.py` (`rf_beam_current`),
  `impedances/base.py` `WakeField` deposit, and the three solver deposits in
  `impedances/solvers.py` (SingleTurnResonatorConvolution, MultiPassResonator,
  MultiPoleSparse);
- kicks: `physics/rf_station.py` — `_track_interp` and both
  `_track_no_interp` overrides, plus the two analytic
  `calc_phi_s_main_harmonic` / `calc_synchrotron_tune_main_harmonic` (the
  **tune is sign-robust** — it uses `|charge|` and `|cos φ_s|` — so only
  `phi_s` changes value for a CR µ⁻ beam); `impedances/base.py`
  `WakeField._track`; `experimental/physics/kick_pooling.py`;
- matching: `beam_preparation/bigaussian.py` (since 2026-12-21);
- test double: `blond/testing/mocks.py` patches it onto `beam_mock`.

**Why the deposits had to change (not just the labels).** The kick side was
*already* signed before this work (shared with the design RF kick,
immovable). Raw deposits × signed kick meant a µ⁻ counter-rotating beam's
self-wake **accelerated** it (measured `dE = −(µ⁺co)`). Signing the deposits
was the only fix. For a co-rotating beam signed == raw, so those paths are
bit-unchanged.

`blond/physics/barrier_bucket.py` still kicks with the raw
`beam.particle_type.charge` — **user decision (2026-07-24): IGNORE.** Out of
feedback scope; still true on 2026-12-22.

### 1.2 `shunt_impedances_counter_witness` (R_CR) convention

The sign table and the field-symmetry rationale are in the design RST
(*Counter-rotating beams*). Decision record only:

- Public kwarg renamed from `shunt_impedances_counter_rotating` (2026-07-22,
  **with** a sign-convention flip). The old name is a **trapped kwarg** that
  raises `TypeError` with a migration message — deliberately not a
  pass-through alias, because the meaning changed with the name.
- The internal attribute is `_shunt_impedances_counter_witness` (user
  directive); the MultiPole solver guard, `EX_28` and the direct test accesses
  were swept together, so no old-name attribute survives.
- `blonder` has the same sign convention since 2026-12-22 (blond/BLonD!779)
  under the **old** name `shunt_impedances_counter_rotating`. One of the two
  names has to go before anything that touches it is merged there.
- `|R_CR|` must equal `|R|` — enforced in `Resonators.__init__` as a
  `raise ValueError` (converted from a bare `assert`, which `python -O`
  strips). Only the sign is free.
- A single beam / self-wake / same-direction interaction **never consults
  R_CR** (XOR wake selection), so single-turn / single-beam behaviour is
  independent of it. Pinned by
  `test_single_beam_never_consults_the_counter_rotating_shunt`.
- Closed form for two counter-rotating passages offset by Δ on the ringing
  tail: `v₂ = (s₂ − F·g)·v₁`, with `s₂` the signed charge of the CR beam,
  `F = sign(R_CR/R)` and `g = exp(−ωΔ/2Q)`. Build when `s₂F = −1`, cancel
  when `s₂F = +1`.

### 1.3 "backfill" (time) vs "reverse" (space) — naming rule

The walk that reconstructs the stretch of grid **already elapsed since this
feedback's previous passage** is called **BACKFILL**. It is a *time*
direction, and **every multi-section ring needs it**, whichever way its beam
goes.

"**Reverse**" is reserved for the *space* direction: a counter-rotating beam
meets the ring's reference-altering elements in the reversed order.

The distinction is the whole point of the rename: a reviewer reading the old
names cold concluded the walk existed *for counter-rotating beams*. Canonical
statement in source: the "Two independent notions share the word 'backwards'"
paragraph of `rf_center_grid.py`'s module docstring.

Renames applied (no old name survives in `blond/` or `tests/`):

| old (time-sense "reverse") | new |
|---|---|
| `calculate_rf_centers_for_reverse_direction` | `calculate_rf_centers_for_backfill` |
| `get_time_omega_array_reverse_direction` | `get_time_omega_array_backfill` |
| `_replay_reverse_span` | `_replay_backfill_span` |
| `_reverse_tracking_time_array` | `_backfill_time_array` |
| `_reverse_tracking_omega_list` | `_backfill_segment_omega_design_list` |
| `PerTurnGridSpan.n_reverse_centers` | `.n_backfill_centers` |
| `residual_from_reverse_span` | `residual_from_backfill_span` |
| `_generate_reverse_segments_if_due` | `_generate_backfill_segments_if_due` |
| `_unify_same_frequency_time_points_reverse` | `..._backfill` |
| `_forward_tracking_omega_rf` | `_forward_segment_omega_design` |
| `_last_forward_tracking_freq` | `_last_segment_omega_design` |
| `_generate_rf_centers(omega_rf=)` | `(omega_design=)` |
| `reset_arrays(n_reverse_cells=)` | `(n_backfill_cells=)` |

**Space-sense "reverse" deliberately KEPT** (all in `cavity_feedback.py`
`__init__` / `on_run_simulation` and `rf_center_grid.py`):
`_reference_altering_elements_reverse`, `_own_index_in_reference_list_reverse`,
`_reference_index_until_tracked_reverse`, and the two selector helpers that
dispatch on them, `_reference_list_for_direction` /
`_own_index_for_direction`.

### 1.4 One quantity, one name: `omega_times_dt`

The RF phase advanced in one step [rad] is spelled `omega_times_dt`
**everywhere** in the mucol feedback. Two earlier spellings were retired:
`samples_per_rf` (which asserted the *reciprocal* of what it held — callers
pass ω·dt ≈ 0.06 rad, not a sample count) and `omega_times_T_s` (which
collided with `T_s` = *synchrotron* period). Rationale is recorded in the
*On naming* paragraph of `cavity_solvers.py`'s module docstring; do not
reintroduce a synonym.

### 1.5 Frames and formulas

Canonical statement: the docstrings of `_update_frame_rotations` and
`_write_station_readout` (`cavity_feedback.py`), and *One cavity resonance*
on the design page.

Between two passages both envelope parts advance by
`sum_k (omega_k + delta_omega_cavity_resonance) T_k` over the ring segments.
The envelope is written against each segment's design RF `omega_k`, so that
part is in the grid itself; the detuning is the propagator's per-step phase.
Nothing else is carried from passage to passage.

The two parts differ only in the phase they are referred to: the beam part to
the station phase `phi_rf`, the generator part to the design clock. The one
phase between them is `phi_loop`, the station's phase-loop offset
`phi_rf_loop` in force at each coarse cell. It is not a frequency slip.

| what | formula |
|---|---|
| composed sum, the envelope of the kick | `V = V_beam + V_gen exp(-i phi_loop)` |
| error handed to the controller | `(V_set + V_ff - V) exp(+i phi_loop)` |
| step of the RF reference | carried `V_beam` times `exp(-i step)` at the cell where it happens |
| demodulation | stated frame `pi`, plus `carrier_phase_offset = -phi_rf` |
| readout | `phase_correction = angle(V) - angle(V_station)` |
| kick | `sin(omega_rf t + phi_rf + phase_correction)` |

Here `phi_rf = phi_rf_design + phi_rf_loop`; the station's third term,
`delta_phi_rf`, only accumulates under a `delta_omega_rf`, which the feedback
refuses. Every rotation is exactly `1 + 0j` when its phase is zero.

A step is a change of `phi_loop` between two cells (the first cell steps from
`_phi_rf_loop_seen`), or a change of `phi_rf_design` between two passages,
which acts at the first forward cell. The generator component is anchored to
the design clock and follows `phi_rf_design` at once. The fine solve and the
readout run in the frame of the bunch's own cell (`_readout_frame_cell`), so
the seed takes the product of all steps up to it
(`_beam_step_rotation_into_readout_frame`).

### 1.6 Two different "delta omega"

`delta_omega_cavity_resonance` (feedback constructor argument and attribute,
called `delta_omega` until `f9f77d4ee`) is the detuning of the cavity
*resonance* from the RF. `delta_omega_rf` is the station's RF-*frequency*
offset, which the feedback refuses. Do not shorten the first one again.

---

## 2. Work completed (by theme)

**HISTORY** unless noted. For *what the code does*, read the design RST; for
*what is tested*, read the test-inventory RST. These bullets exist to record
decisions, root causes and rejected alternatives.

**Reading old entries.** `cavities.py` / `test_cavities.py` are now
`rf_station.py` / `test_rf_station.py`; the feedback's `delta_omega` is
`delta_omega_cavity_resonance`. Everything about an RF-frequency offset
inside the feedback (the slip gaps, `delta_phi_rf` in the frame rotations,
the station's `delta_omega_rf` guard and its tests) was removed on 2026-12-22
(§2.40). So were, the same day, the registration phase (Ψ, `phi_acc`, `phi_c`,
`accumulated_phase`) and the kick-frame rotation (§2.41): the coarse sum now is
the kick frame. §1.5 has the current formulas. Outer-repo tests have moved to
`<outer>/tests/`. "Uncommitted" in an entry means on its
date; all of it has been committed since.

### 2.1 Review-driven cleanup & bug fixes (earliest pass)

> **Superseded:** the multi-station `delta_omega_rf` guard is gone; the
> feedback itself refuses the offset (§2.40).

`PassiveCavity` deleted after porting its pre-fill capability into
`IQCavityFeedbackCoarseGrid`; `"yorak"` placeholders removed; `±π/2`
demodulation convention verified; base-class `np.floor→int` crash fixed;
`voltage_setpoint` read-only-property bug fixed; multi-station
`delta_omega_rf` guard added; `delta_omega_rf` phase-slip reworked to
elapsed-reference-time (**must stay at the END of `_track`** — still true).
Five production bugs were found *by* the test-hardening campaign: substepped
demod sign flip, LHC centering convention, multi-section frame drift, stale
backfill re-pass, bistable demod residual.

### 2.2 P1 — exact exponential coarse propagator (option)

> **RETIRED 2026-09-11 (§2.19).** The "default forward-Euler" below, the
> switch and the guard no longer exist: the exact propagator is the only
> coarse step. Kept as a record.

`exponential_coarse_solver_enable: bool = False`. `cavity_response` routes
through `_advance_coarse_voltage`, which does either forward-Euler (default,
**bit-unchanged**) or the exact `V_{n+1} = e^L V_n + src·(e^L−1)/L`. Under
pure detuning the exponential step preserves `|V|` (a rotation) where Euler
grows it by `√(1+(δω·dt)²)`.

The step-size / beam-kick guards must not gate the exact solver (they were
previously unreachable in the low-`Q_L` / large-detuning regime the option
exists for). Since 2026-08-07 that is expressed once, as a constructor flag:
`self._euler_guard = ForwardEulerValidityGuard(enabled=not
exponential_coarse_solver_enable)` — not as hand-written early returns.

Public kwarg was renamed to `exponential_coarse_solver_enable` (user's second
rename); all docs/tests aligned.

### 2.2b P6 — numba coarse-envelope kernel (performance item #1, DONE)

> **Superseded:** `envelope_pi_scan` is in `control_law_kernels.py` (§2.32),
> the per-cell multipliers come from `_segment_step_multipliers` (§2.39), and
> the beam-kick checks went with the Euler step (§2.19). The Python fallback
> for a coincident step still applies.

The per-cell coarse recursion (~10⁵ cells/turn, ~95 % interpreter overhead)
is compiled to a numba **host** kernel `envelope_pi_scan`
(`envelope_kernel.py`). Host-only by design (sequential signal processing —
no GPU parallel scan) and **on by default**
(`use_numba_envelope_kernel: bool = True`, a class attribute; set `False` per
instance to force the reference). Measured ~79× on a 1000-cell RCS segment.

`_circuit_track_cells` dispatches to `_circuit_track_cells_python`
(byte-identical reference **and** fallback) or `_circuit_track_cells_kernel`.
The glue precomputes the *state-independent* per-cell voltage multiplier `B`
(`1+L` Euler / `e^L` exponential) and drive weight `W` (`1` / `(e^L−1)/L`),
so the kernel is **solver-agnostic** and byte-identical to *both* solvers
without numba ever evaluating `exp`/`expm1`.

**CORRECTION (2026-08-11).** The controller marshalling this section used to
name (`_kernel_controller_params` / `_store_controller_state` on the
feedback) no longer exists. Since the controller separation (§2.11) the
kernel glue calls the *controller's* own
`envelope_scan_kernel()` / `envelope_scan_state()` /
`absorb_envelope_scan_state()`. Step sizes (`_coarse_step_sizes`), the
per-cell multipliers (`_kernel_step_multipliers`) and the beam current
(`_kernel_beam_current`) are still marshalled per segment by the feedback.

One exact-fallback path keeps it byte-identical:

- **Coincident (zero) coarse step** → the Python reference (skip-and-warn
  can't vectorise).

**HISTORY — the second fallback was REMOVED (2026-09-04, §2.17).** Until
then the kernel flagged any cell within a 1e-9 guard band of `max_output`
(`saturation_possible`) and the caller discarded the whole segment and
re-ran it on the reference path, because numba's complex `abs` differs
from numpy's complex `np.abs` by 1–2 ULP on ~38 % of values. A saturated
segment is now committed from the kernel and the two paths are compared
to `SATURATED_RTOL = 1e-12` there, bit-identity being kept everywhere
the clamp does not fire.

`_check_beam_kick_magnitude` runs as a vectorised post-pass
(`_check_beam_kicks`) that *delegates* to the per-cell checker for message
fidelity + warn-then-raise ordering.

**Adversarial review found & fixed 3 carried-state divergences the first
tests missed** (they seeded `last_val_beam_current=0` and
`last_val_generator_current=bias` — the values that *hide* the bugs), all in
the carried index-0 cell of a `no_beam` (backfill) segment starting at grid
index 0, i.e. the **first backfill segment of a multi-section ring on turn
≥ 1**:

1. **Generator-current drive** (HIGH): the kernel held
   `generator_current_init` for every cell; the reference uses
   `last_val_generator_current` only at cell 0 and the static grid at
   `idx-1` for cells ≥ 1. Fix: the kernel reads each cell's drive from the
   pre-filled `generator_current_out[cell-1]`.
2. **Beam current at cell 0** (HIGH): `_kernel_beam_current` zeroed cell 0
   for `no_beam`; the reference `idx==0` branch uses
   `last_val_beam_current` unconditionally. Fix: set it before the `no_beam`
   early return.
3. **Warn/assert ordering on an invalid grid** (LOW): `_coarse_step_sizes`
   defers *any* non-positive step to the reference loop instead of a
   pre-emptive vectorised assert.

REFUTED by that review: float32-grid NEP-50 (unreachable), hard-kick
post-raise state (simulation aborts), the test-coverage observations (since
covered).

### 2.3 P2 — PI on the forward passage only

> **Superseded in part:** the frame rotations are per cell (§2.20, §2.28)
> and only a phase-loop offset rotates anything (§2.40, §2.41).

**SUPERSEDED (2026-09-02, maintainer ruling).** The controller is now
stepped on EVERY tracked coarse cell, the `no_beam` backfill reconstruction
segments included — all three gates (`cavity_response`, the
`_circuit_track_cells` dispatcher, the kernel glue) read
`self._controller_active` alone. Rationale: a real LLRF regulates
continuously; confined to the forward passage the loop was open-loop for
`(N - 1) / N` of every turn (a 6 % duty cycle on 16-section RCS1) and
merely held the last forward command, which was what pinned the generator
at the klystron limit for 100 % of the recorded cells. The error on a
backfill cell is formed with the passage's frame rotations, which
`_update_frame_rotations` sets BEFORE `_replay_backfill_span`; they are
exactly unity without an RF-frequency offset and without multi-section
acceleration (verified: n=2/4 constant energy, `Psi = gap = 0`, all three
rotations `1+0j` on every passage). The ramped-case per-segment frame
residual (`Psi ~ 7e-5` rad on the test ramp) was MEASURED to have no
footprint: on a beam-free driven run (`_run_config`, intensity 0) the
readout phase is `|phi_corr| ~ 1e-12 deg` on both the pre- and
post-change engine for the 2/4-section fast ramp and the slow ramp, the
ramped `v_dev_grid` is identical to 4 digits between the two engines
(0.6687 / 0.9814 / 0.1407 -- a PRE-EXISTING harness property: a fixed
`V_DESIGN` setpoint held against a ramping carrier, gated by the
multi-section classes only on `v_last`, never on the whole grid), and the
constant-energy hold got TIGHTER (`1.4e-12 -> 6.2e-16`). Per-segment
rotations are therefore not needed for the no-op guarantee; a Phase 2 is
only warranted if a ramped multi-section pin is later found to need
sub-1e-6 agreement over the backfill span. (Per-cell rotations came anyway
on 2026-09-11, for a kick-frame jump with beam that this beam-free check
could not see: §2.20.) Consequences elsewhere:
`TestPIFullTrackingMultiSection{Slow,Fast}Ramp::test_pinned_trajectories`
move (slow: max rel 1.76e-6, just over the 1e-6 rtol, frame-residual
scale; fast: ~0.75 %, the physics) and were REGENERATED 2026-09-02,
programmatically rather than by transcription, with the reason recorded in
each class's pin comment; that module is 32 passed and the pins are stable
across 6 random-order seeds;
`TestClosedLoopRobinsonStability` was RE-SCOPED 2026-09-02 (maintainer
ruling: rewrite it at a lower gain where the effect still holds). Its two
growth assertions failed because their premise no longer held -- with the
loop acting all turn both detuning signs damp identically at -1.8e-4/turn
and the gap collapses from 2.55e-3 to 6.7e-8, while the detuning still
reaches the physics (`i_max_dev` differs by 2.84 A, 2.6 %). A 61-point
parameter search established what the operative knobs are, contradicting
that module's own claim that "loop gain and loop delay are dynamically
inert on the dipole": ONLY gain and delay TOGETHER work. Measured inert:
integral time (five orders of magnitude, and pure-P), detuning magnitude
(three orders, gap < 6e-7). Gain alone either leaves the gap at 7e-8,
INVERTS its sign (x1e-3), or loses the bunch (x1e-4 and below,
in_window 0.53/0.20). Delay alone is inert to N_DELAY=11 and numerically
divergent from 12 (forward-Euler blow-up of the controller, unbounded
because `max_output=None`); a realistic ~1 us latency (N_DELAY ~ 1300) is
~120x past that cliff and unreachable even with the gain cut 1e-3, so
modelling a real LLRF here needs a current limit AND a longer integral
time first -- logged as an open item.
The test now runs at `LOOP_AUTHORITY = 5e-3`, `N_DELAY = 25` (19.3 ns) and
asserts the DAMPING DIFFERENTIAL, not growth. Nine adversarial probes
(three lenses x three candidates) rejected every "perturbed grows"
formulation: the perturbed envelope is not exponential but beats with a
~200-turn period and net-decays over 400 turns (log-fit r^2 = 0.15..0.17
vs 0.96..0.98 nominal), so its fitted sign is set by where the horizon
stops -- negative at 200 and 400 turns, positive only in roughly
[285, 365] -- and ~1/5 of seeds fail a >5e-4 gate. Independently
confirmed over 4 seeds x 3 fit windows x 2 horizons: nominal spans
-6.16e-3..-4.34e-3 (always damped), gap +4.05e-3..+6.81e-3 (always
positive, ~15x the seed scatter), perturbed -2.00e-3..+2.26e-3 (SIGN
FLIPS). Thresholds sit ~1.3x inside the worst case. Teeth verified: the
assertion FAILS at full authority (gap 6.7e-8), at full gain with this
delay (-6.1e-16) and at this gain with N_DELAY=2 (2.5e-5), so both knobs
are load-bearing. Headline effect on the outer example, RCS1 default config:
generator saturated fraction 100 % -> 30.95 %, `|V_ant|` reaching the
setpoint every turn (0.9546..1.0000 vs 0.9128..1.0965). Pinned by
`TestPIStepsOnEveryTrackedCell` (replaces the inverted
`TestPIBackfillSpanFrameConsistency`), which counts controller calls
against `n_total` and asserts a non-constant backfill-span current. The
structural call-count tests still need `use_numba_envelope_kernel=False`.

HISTORY (2026-07..09-01): the controller was stepped only on the real
forward passage (`if self._controller_active and not no_beam`), never on
the backfill segments, on the grounds that they carry a per-segment frame
phase.

### 2.4–2.7 Coverage, audits, counter-rotating work, five-dimension review

Superseded as an inventory: see the test RST (*Test modules*) for what each
file covers, and the design RST (*Validation*) for what the model is
certified against. What survives as a decision record:

- **CR-3 two-beam.** Offset passages work at reference accuracy; the
  **meeting-azimuth / simultaneous** case is refused with
  `NotImplementedError` in `_guard_simultaneous_passage`, and the equal-time
  patch path is **deferred by user decision**.
- **CR-4 sign flip.** Three negations in `sources.py`
  (`get_wake_counter_rotation`, its quadrature, `get_vectorfit`) plus the
  `get_impedance` counter-rotating branch (found in review — it was
  inconsistent with the wake path). All consumers inherit; deposits, kicks,
  kernels and the feedback were untouched.
- **MultiPole cannot take two coincident same-time passes** (sequential state
  machine), so the 2×2 cross-solver matrix uses a 2·t_rf offset.
- **`samples_per_rf` docstring was 2π-wrong** (it is ω·dt, not dt·f) — fixed,
  and the name has since been retired entirely (§1.4).
- Every production sign/gate change is **mutation-verified** (reverting the
  fix fails the pinning test): P2 gate, exponential branch, T7 xfail reason,
  CR-1/CR-2 sign matrices, CR-4 matrix, MultiPole deposit.

### 2.8 Module partition (P1–P5, behaviour-preserving)

See §4.

### 2.9 Misc

`DEBUG_PLOT` in `test_mucol_cav_fdbk.py` was `True` (the last stray) →
`False`. The `shunt_impedances_counter_rotating` → `..._counter_witness`
sweep (see §1.2) also fixed a unit typo `\omega` → `\Omega` on both shunt
docstrings.

### 2.10 LHC blond2-comparison suite — speed refactor

**HISTORY, and now moot.** The suite (pinned `.npz` references via
`support.blond2_reference`, `BLOND_REGEN_BLOND2_REFERENCE=1`, the two
approved physics tightenings: `open_tuner=True` on the phase-error
commissioning and wrapped-difference `angle(H3·conj(H2))` phase assertions
replacing three vacuous `atol=7` ones) **no longer exists in this tree** —
verified 2026-08-11. It went with the LHC/SPS feedback purge (§0). The three
follow-up items it generated (npz vs the large-files hook, CI visibility of
the repo-root `unittests/` tree, pytest-xdist over the comparison directory)
are therefore **MOOT** and have been dropped from §3.

### 2.11 Structural pass, 2026-08-06/07

> **Superseded:** the phase list of `_track` below (current one: §4),
> `_carrier_slip_gap` and the registration phase (§2.40, §2.41),
> `ForwardEulerValidityGuard` (§2.19), and the place of the compiled scans
> (§2.32).

Committed: `46d9d989`, `db86a65b`, `d2ce9d19`, `9b870c1b`, `a30e8acc`.
Behaviour-preserving except where noted.

- **`_track` decomposed into named per-turn phases.** `_track` does no work
  itself — it only names the phases in order, and where a phase depends on a
  value another produced, that value is *returned and passed* rather than
  left on `self`, so the argument lists are the dependency graph.
  **CORRECTED 2026-08-11:** this section used to list *nine* phases including
  `_close_previous_turn_grid` and `_write_debug_readout`.
  **CORRECTED AGAIN 2026-08-12 (split envelope, §2.13):** `_track` now calls
  **nine**, in this order: `_guard_simultaneous_passage`,
  `_carrier_slip_gap_at_passage` (assigned to `_kick_clock_slip_gap` — reset
  per passage), `_rebuild_per_turn_grid` (returns a
  `PerTurnGridSpan`; it is the one that calls `_close_previous_turn_grid`,
  and `reset_arrays` last), `_accumulate_registration_phase` (its total plus
  the kick-clock gap forms `_carrier_slip_gap`), `_update_frame_rotations`
  (the per-passage generator/kick frame rotations — must precede every
  `circuit_track` of the passage), `_replay_backfill_span`, then either
  `_write_no_correction_readout`
  (early return, `grid_only_no_correction` only) or `_track_forward_span` +
  `_write_station_readout`. Note the registration phase and the rotations
  moved BEFORE the backfill replay: the replay's cell updates already
  compose the demod-frame sum with this passage's rotations.
  Two orderings cannot be expressed as arguments and are stated in the
  respective docstrings (the first is additionally asserted per turn):
  `reset_arrays` must size the coarse state before any `circuit_track`, and
  `_carrier_slip_gap` must be complete before
  `calculate_rf_beam_current_partial` reads it off the instance. The
  registration phase Ψ is *accumulated* by `_accumulate_registration_phase`;
  `_track` only folds it into `_carrier_slip_gap` — so "the `_track` frame
  correction" is no longer the right name for it.
- **Backfill-span generator prefill (zero-order hold).** `reset_arrays`
  gained `n_backfill_cells`: the generator grid is seeded with the
  feedforward bias, *except* over the leading no-beam backfill cells, which
  are seeded with `_last_val_generator_current`. Those cells replay an
  already-elapsed interval during which the loop issued no new command, so
  the generator kept running at whatever it was last told — it did not snap
  back to the bias. `cavity_response` already drove the *first* backfill cell
  from the held value; this extends it over the rest of the span. Without a
  controller the held value *is* the bias, so the constant-current path is
  bit-unchanged. This fixed a real detuned-cavity defect
  (3.1e-2 / 4.6e-2 relative setpoint error at 2 / 4 sections).
- **Segment-boundary residual fix.** `RFCenterSegment.residual` is now
  actually **consumed**: `RFCenterGridMixin._preceding_segment_residual`
  reads it back to form the first coarse step of the *following* segment
  (`rf_centers` are segment-local, so that step is the following segment's
  first local centre plus the preceding segment's unfilled tail). The live
  host scalar `_residual_time_last_rf_centers_calculation` cannot serve there
  — the whole per-turn grid is generated before any of it is walked, so by
  consumption time it holds the last-generated (forward) segment's value. The
  first segment of a turn takes `_residual_time_carried_into_turn`
  (snapshotted before this turn's generation); hand-built grids with no
  segment list fall back to the live scalar, bit-for-bit as before.
  `__post_init__` bounds `residual` to `[0, duration]` (± 1e-9 s of float
  slack).
  **CORRECTED 2026-08-11:** this bullet used to end "**Still write-only**:
  `RFCenterSegment.omega` and `.duration` are validated in `__post_init__`
  and never read back". That is **no longer true** — all four fields are
  load-bearing. `_replay_backfill_span` walks `_segments[:-1]` and drives
  each segment's `circuit_track` from `segment.omega`, and
  `_accumulate_registration_phase` computes
  `Ψ = Σ_k (segment.omega − ω_0) · segment.duration` over the same records.
  Both replaced earlier slices of loose parallel arrays, which is exactly why
  the value class exists.
- **Unified profile-span guard `ProfileBaseClass.check_fits_in_span`**
  (`profiles.py`), plus the new `profile_duration` cached property (the
  outer-edge span `cut_right - cut_left`, i.e. `n_bins * hist_step` — one
  `hist_step` MORE than the first-to-last-bin-centre distance the ad-hoc
  checks used to compute, which understated the window by one bin). One guard
  now serves every consumer that must place the profile window inside a span
  it does not control, and in each case `span` is the same physical quantity:
  the interval between two consecutive passages of the consuming element.
  Exactly two call sites (verified 2026-08-11): `rf_beam_current`
  (`beam_current.py`, span = `n_points * sampling_time`, the FORWARD segment
  only — 1/n_sections of a turn, not a full turn and **not periodic**) and
  `MultiPassResonatorSolver._update_past_profile_times_wake_times`
  (`solvers.py`, span = the depositing beam's own previous passage interval).
  Both mechanisms destroy charge (re-bin fold at exactly 50 % loss;
  past-deposit self-overlap), so both raise.
  **Correction to an earlier note, still standing:** there was never a symbol
  named `check_profile_span_within_passage_time` — nothing of that name was
  deleted (verified again 2026-08-11 with `git log -S`: the string appears
  only in this file's own history). `check_fits_in_span` and
  `profile_duration` are both new, and what they replaced were inline ad-hoc
  width computations.
  Consequence in `rf_beam_current`: the `% n_points` **wrap-around was
  removed** from the coarse-charge writes (a wrap would overwrite an earlier
  cell rather than accumulate into it, because the coarse grid is not
  periodic), backed by the span guard plus the explicit index bounds of
  §2.12(h).
  On the solver side the span judged is deliberately **not** `delta_t` (the
  inter-deposit gap): that is shorter than a passage interval whenever the
  element is first reached mid-turn, and interleaved two-beam deposits
  legitimately overlap because they carry different beams' charge. A beam
  with no previous passage skips the check.
- **`ForwardEulerValidityGuard` extracted** to `cavity_solvers.py`, beside
  the solvers it certifies, because it is pure numerics: it reads no grid, no
  RF station and no beam, all cavity parameters are passed per call, and the
  only state it owns is the once-only beam-kick warning flag. It holds the
  three tripwires (`check_step_sizes`, `check_beam_kick_magnitude`,
  `check_beam_kicks`) and the four thresholds (`max_step_angle`,
  `max_step_angle_hard`, `max_relative_kick`, `max_relative_kick_hard`). The
  feedback owns one instance (`self._euler_guard`); the `_check_*` methods on
  `IQCavityFeedbackCoarseGrid` survive as thin delegating wrappers.
- **Controller separated from the feedback.** `generator_current_controller.py`
  gained the `GeneratorCurrentController` ABC above
  `GeneratorCurrentPIController`, so the feedback holds only an instance of
  the interface and need not know the control law. The compiled path is now
  an opt-in *controller* capability, not a feedback special case: a
  controller advertises `supports_envelope_scan` (class attribute, `False` on
  the ABC, `True` on the PI controller) and then owns its scan kernel
  (`envelope_scan_kernel`), the marshalling of its own tuning/state
  (`envelope_scan_state`) and the write-back (`absorb_envelope_scan_state`).
  Controllers that do not advertise it are driven cell-by-cell through
  `update_generator_current`. `envelope_kernel.py` keeps `envelope_pi_scan`
  and gained `inactive_controller_scan_state`.

### 2.12 Capability + hardening pass, 2026-08-08…11

> **Superseded in part:** (a) `RFStationBaseClass` has a public `n_rf`;
> (f) there is no offset frequency any more, the design clock is the only one;
> (g) the charge guard sits on the last coarse cell, not the first (§2.22);
> (h) the two guards do not fire for exactly the same configurations: the
> run-start one tests only the first main cavity.

Commits `51f3f604`, `6086b0d4`, `531ff49b`, `4566b5cd`, `a678e72f`,
`d93eaf3c` (plus uncommitted working-tree changes at the time of writing —
`git status` showed ~24 modified files).

**(a) Multi-harmonic support.** The feedback takes `harmonic_index`
(default 0) and can regulate one harmonic of a `MultiHarmonicRFStation`. All
RF parameters go through `IQCavityFeedbackBase._resolve_main_harmonic`
(scalar pass-through for a `SingleHarmonicRFStation`, `value[harmonic_index]`
otherwise), and the coarse grid is built from **that harmonic's** design
frequency.

**INVARIANT**: the feedback's `harmonic_index` must equal its slot in the
station's `cavity_feedback_list`, because
`calc_gap_voltage_with_feedbacks` applies each feedback's corrections at the
LIST index (`enumerate(...)`) while the feedback computes them from its own
index. A mismatch is silent wrong physics, not a crash. Guarded at two
layers (prevention at attach, validation at run start):

- at attach time — **SUPERSEDED (2026-08-12, maintainer ruling — see
  §3.3)**: the original mismatch `ValueError`
  (`RFStationBaseClass._check_feedback_harmonic_index_matches_slot`,
  called from both `attach_cavity_feedback` branches) was replaced by
  SET-from-slot: attaching now *overwrites* the feedback's
  `harmonic_index` with the slot, so a mismatch cannot arise through the
  attach at all;
- at run start — `IQCavityFeedbackCoarseGrid._validate_multi_harmonic_slot`,
  from `on_run_simulation` (the first hook that both knows the parent and
  still precedes every grid build). It also rejects a feedback that is
  *missing* from the list, and one occupying several slots. Reached only
  by mutating `cavity_feedback_list` directly after the attach.

`attach_cavity_feedback` additionally rejects out-of-range slots — both
`harmonic_index > self._n_rf - 1` and `harmonic_index < 0` (`cavities.py`
~1038 / ~1042; the attribute is the private `_n_rf` — there is no public
`n_rf` on `RFStationBaseClass` to grep for). A negative index passed
the old upper-bound check and silently addressed a slot from the END.

**(b) ≥ 2 coarse centres per segment**, enforced in
`RFCenterSegment.__post_init__` with an actionable message (it reports the
segment duration in RF periods and names the two remedies). This retired
three defects at once, and the latter two gates now **RELY** on the
invariant — both say so at the gate:

1. the meeting-azimuth coincidence tolerance
   `rf_centers[-1] - rf_centers[-2]` (in `_rebuild_per_turn_grid`) only
   measures a genuine forward cell width when both entries lie inside the
   forward segment; a single-centre forward segment made it cross a segment
   boundary, go negative, and silently **disarm the guard**;
2. an empty segment carried the preceding residual through without adding its
   own duration to the bridging coarse step;
3. the registration-phase gate `n_backfill_centers > 0` is only equivalent to
   "no backfill segments at all" when no segment can be empty — otherwise an
   all-empty backfill span **permanently drops its Ψ** from the running
   total.

**(c) Fine-grid seed: the centre BEFORE the forward span.**
`_resolve_fine_grid_voltage` seeds from `_state_before_forward_span()` — the
last backfill centre, or the carried `_last_val_*` when the passage has no
backfill — and propagates beam-free to `cut_left`. The seed therefore
predates the window AND every deposit of the passage, so the first forward
cell may carry charge and the window start is unconstrained (§2.22). The
causality guard and `forbid_charge_in_first_coarse_cell` were retired with
that move.

Record the counter-intuitive, **MEASURED** fact that still applies: the seed
is a SINGLE coarse sample and is **NOT** interpolated toward later cells.
Cell 1 typically already holds ~50 % of the bunch, so interpolating drags up
to ~10 % of the beam-induced voltage **backwards in time**, into an initial
condition that predates the charge that produced it — and the fine solve
then integrates the same current twice. Interpolating broke 57 tests. The
docstring at the seed says no LATER coarse voltage enters it; believe it.

**(d) The `debug` flag was SPLIT into three.** Previously `debug=True`
silently disabled the feedback (unit gain, zero phase) as a side effect of
asking for diagnostics. Now: `debug` records the inspection-only snapshots
only; `validate_grid_each_turn` runs the per-turn grid-vs-`_segments`
integrity check (and asserts that the forward segment's boundary residual
equals its demodulation frame — the two used to be derived independently and
silently disagree); `grid_only_no_correction` — **and nothing else** — stops
the turn before any correction and writes the neutral readout. All three
default `False`, which is bit-for-bit the old `debug=False` path.
**MOVED 2026-09-11 (§2.21):** the three switches now exist only on the
test variant `blond.testing.cavity_feedback.DiagnosticIQCavityFeedbackCoarseGrid`.

**(e) Coincident coarse point DUPLICATES the previous cell** (with a warning)
instead of skipping it. A zero-length step carries zero elapsed time, so
`V(t+0) = V(t)`; leaving the zeros prefill would advance the *next* cell from
`v_prev = 0`, destroying the coherent cavity voltage and refilling it only
over `τ = 2 Q_L / ω` (hundreds of turns at `Q_L ~ 1e6`). Duplication also
keeps the two downstream readers honest — `reset_arrays` carries the LAST
cell into the next turn, and the fine solve seeds from the FIRST forward
cell.

**(f) The pre-fill seed is evaluated on the DESIGN clock.**
`on_run_simulation` passes `omega=self.omega_rf_design` and the matching
`t_rev` to `pretrack_fill_voltage`, because the seed initialises the coarse
recursion, which is driven at `_forward_segment_omega_design`. Evaluating at
the actual (offset) frequency would miss the no-beam fixed point by
`O(delta_omega_rf / omega)` — an injection transient the PI would then have
to burn off.

**(g) `rf_beam_current` guards** (all in `beam_current.py`):

- profile-window-vs-span → `profile.check_fits_in_span` (raises);
- `hist_step > sampling_time` → **raises**: the downsampling loop derives each
  coarse cell from *consecutive-index* steps in `ind_fine`, so a fine grid
  coarser than the coarse grid lets the index jump by ≥ 2, the running
  counter falls behind and charge is placed at the **wrong time** while the
  total stays conserved (silent corruption). Reachable from a
  legitimate-looking setup, since sub-stepping shrinks `sampling_time`;
- index bounds, `_check_coarse_index_bounds`: mapping **past** the last cell
  always raises; mapping **before** the first cell (which NumPy's negative
  indexing would deposit into the *last* cells, ~one forward span late and
  out of reach of the first-cell guard) raises when those bins carry
  > 1e-9 of the total demodulated charge and otherwise still only **warns** —
  the same relative-threshold idiom the first-coarse-cell guard uses, because
  far Gaussian tails are non-zero in float arithmetic (~1e-100) without being
  physically populated. So "raises instead of warning-then-wrapping" is true
  for charge-carrying underflow, not for a numerically-noisy tail.

**(h) `cavity_sum_phase` raises `NotImplementedError` whenever the station
carries ANY cavity feedback.** It used to consult
`get_main_harmonic_cavity_feedback` (main-harmonic slot only), so a feedback
regulating a non-main harmonic of a `MultiHarmonicRFStation` slipped through
and the phase loop ran as if the cavity were unregulated. It now uses
`any_feedback_not_none` — the same predicate the beam controls use at run
start, so both guards fire for exactly the same configurations. With no such
feedback it stays a silent no-op, which is a normal supported configuration
(the beam controls call it unconditionally every turn).
The neighbouring `check_main_rf_stations_with_cavity_feedback` had a
tautological condition and warned on every run; it now warns only on a
genuine **mixture** (`any(...) and not all(...)`).

**(i) `_track` decomposition, `circuit_track` split, and the module moves.**
`circuit_track` now does two things: advance the coarse cells
(`_circuit_track_cells`) and — only when the segment carries beam — resolve
the envelope onto the fine grid (`_resolve_fine_grid_voltage`). The
coarse-step arithmetic (`coarse_step_exponent`, `euler_voltage_multiplier`,
`exponential_voltage_multiplier`, `exponential_drive_weight`) lives in
`cavity_solvers.py` beside `ForwardEulerValidityGuard`, so the per-cell
reference and the vectorised kernel spell it once. `PerTurnGridSpan` lives in
`rf_center_segment.py` next to `RFCenterSegment`.
`_validate_voltage_setpoint` (the explicit-setpoint constructor policy) and
`_limit_fine_grid_generator_current` (the fine-grid klystron clamp) moved
from the timing class onto `GeneratorRegulationMixin`. The fine-grid clamp
was later **removed** as redundant: the controller clamps every coarse
command, and the fine-grid current is a linear interpolation of those, which
cannot leave the limit circle (measured: ~1e-17 A changes with 98 % of the
coarse cells saturated). The klystron limit now lives in the controller only.

### 2.13 Split coarse envelope — driven readout-phase residual FIXED (2026-08-12)

> **Superseded in part:** the source split stands, and the loop still
> regulates the applied voltage, which is now the coarse sum itself. The slip
> gaps, the walk-off under an RF-frequency offset (§2.40), Ψ and the kick-frame
> rotation (§2.41) are gone; in the formulas below read `phi_rf_loop` for
> `delta_phi_rf` and drop `gap` and Ψ.

The residual caveat of the Ψ fix (2026-07-24) is CLOSED. The coarse envelope is
now TWO components propagated by the same recursion (the ODE is linear —
superposition is exact): `antenna_voltage_gen_coarse_grid`
(generator-sourced) and `antenna_voltage_beam_coarse_grid` (beam-sourced).
The public `antenna_voltage_coarse_grid` remains the DEMOD-FRAME SUM,
recomposed per passage as
`V_beam + V_gen · exp(−i(delta_phi_rf + gap + Ψ))`
(`_compose_coarse_sum` / the kernel's per-cell composition) — exactly
`1+0j` rotation without an offset and without multi-section acceleration,
hence undriven runs bit-identical (originally also enforced by a
`_generator_active` gate, which skipped the gen-component update and every
composition multiply for undriven feedbacks; removed 2026-09-12, §2.24 —
the component is exactly zero there, so the composition adds an exact
zero).

- **Anchoring decision (maintainer-settled): the klystron drive follows the
  DESIGN frequency.** The gen component is natively design-clock-anchored —
  a constant injection per segment at each segment's own design frequency
  is exactly right (those *are* samples of the design program), and it
  carries no registration phase Ψ at readout. Under a station
  `delta_omega_rf` the design-locked drive physically walks off at MINUS
  the kick-clock slip relative to the actual RF — modelled physics, pinned
  by `TestDesignLockedDriveWalkOffUnderRFOffset`
  (`phase_correction == −delta_phi_rf`, atol 1e-9). The beam component
  keeps the pre-existing demod/readout closure byte-for-byte.
- **`_carrier_slip_gap` contract update:** its two constituents are
  held separately — `_kick_clock_slip_gap` (live kick-clock tail, reset per
  passage) and `_grid_carrier_phase` (running Ψ total). The demod/readout
  sides subtract/add the identical folded total, unchanged.
  **CORRECTED 2026-09-02:** this bullet used to justify the split by
  claiming the generator frame rotation "needs the kick-clock part with
  the station clock on top". It does not, and did not by the time the
  claim was written: `_update_frame_rotations` computes
  `total_generator_slip = delta_phi_rf + _carrier_slip_gap`, i.e. the
  **full** gap including Ψ. `_kick_clock_slip_gap` survives only as the
  named intermediate of that sum, so the split is presentational — which
  is what the design RST (*Signal path of one turn*, step 2) has said all
  along. The formulas quoted here were right
  (`exp(−i(delta_phi_rf + gap + Ψ))` for composition, `exp(+i(gap + Ψ))`
  for the kick frame); only the reason attached to them was wrong.
- **PI regulates the KICK-frame sum**
  (`error = V_set − V·exp(+i(gap + Ψ))`), python
  (`_update_generator_current`) and kernel identically; the
  `envelope_pi_scan` signature grew (the two component in/out arrays, the
  `generator_active` gate — dropped again 2026-09-12, §2.24 — and **three**
  rotation scalars — this bullet
  said two until 2026-09-02, missing `_pi_error_frame_rotation`, which
  `afd5d96a` had already added alongside `_generator_frame_rotation` and
  `_kick_frame_rotation`; see the design RST).
- **`initial_voltage` / the pre-fill seed the GEN component** (flagged
  corner, decided): the seed models a generator-established,
  design-anchored field, so `reset_arrays` puts it on
  `_last_val_ant_voltage_gen`; the beam component starts empty.
- **Result:** at intensity 0 the feedback is exactly phase-neutral — the
  synchronous-phase bug is gone (RCS1 example probe: −4.65 deg growing over
  8 turns before, ~1.5e-6 deg after; measured in the fix session). Pinned
  in-repo by `TestDrivenFeedbackIsPhaseNeutralWithoutBeam` (both drive
  variants, 1e-12 rad gate) and in the outer repo by
  `test_feedback_is_a_no_op_without_beam`, whose strict `xfail` became a
  plain pass.
- **Re-pins:** the multi-section FAST-ramp PI pins were regenerated (the
  old set encoded the artefact — Ψ ~0.14 rad/turn/station fought by the
  PI; `i_max_dev` dropped ~9 %, `|V_ant|` moved ≤ 1.8e-2 relative). The
  multi-section SLOW-ramp pins were regenerated too: the kick-frame PI
  error shift is `V_beam·(1 − e^{iΨ})` with Ψ ~7e-6 rad/turn there, moving
  `|V_ant|` ≤ 2.4e-6 and the current response ≤ 1.7e-6 relative —
  marginally past the 1e-6 pin tolerance, declared in the pin comments.
  **ACCEPTED by the maintainer (2026-08-13).** The shift is a real
  modelling improvement -- the loop now regulates the frame the beam
  actually sees -- and its magnitude was reproduced independently by
  the verifier before acceptance. The rejected alternative was to
  restore the pre-fix values and widen that test's `rtol` to ~5e-6,
  which would hide future drift of exactly this size.

### 2.14 Design energy gain vs reference move — ledger (2026-09-01)

**The defect.** `DriftSubstepped` (and `ReferenceEnergyChange`) move the
reference energy themselves, so by the time the RF station runs,
`target - reference.total_energy` is identically 0. The station therefore
reported a NON-ACCELERATING machine on a genuinely ramping one: measured on a
20 MeV/turn cycle, `phi_s = 3.141592654` (exactly pi, the stationary-bucket
value) and the symbolic Hamiltonian's `dt` tilt = 0, while `DriftSimple` on
the same cycle gave `phi_s = 2.730076` and a tilt of 2.0e7 eV. The *tracking*
was never wrong — only the analytic layer (`calc_phi_s_main_harmonic`,
`calc_synchrotron_tune_main_harmonic`, both `get_hamilton_symbolic`, and hence
`SymbolicSeparatrixHelper`).

**Two quantities, deliberately separated.** `_last_reference_energy_change` is
how much THIS element moved the reference — it drives the `acceleration_kick`
and must stay 0 here, or absolute energy is double-counted.
`design_energy_gain` (new public property on `RFStationBaseClass`) is the ramp
the RF must SUPPLY this turn — it drives phi_s, Q_s and the Hamiltonians. They
are equal only in the classic `DriftSimple` + station layout.

**The bridge** is `reference.pending_rf_energy_gain`. A naive `+=` / clear on
shared mutable state was WRONG IN THREE WAYS, all found by an adversarial audit
of the first implementation, all reproduced before fixing, all now
mutation-verified in `tests/unittests/physics/test_drifts.py`:

1. **Unbounded growth.** With a reframing element running but no station
   consuming (`active=False`, `each_turn_i>1`, or no station at all) the sum
   piled up: after 6 idle turns the next station reported `1.199988e8` eV
   against a correct per-turn `2.0e7` — 6x too large, growing linearly with no
   bound. FIX: the ledger is TURN-SCOPED. Use
   `reference.add_pending_rf_energy_gain(delta, turn_i)`, which DROPS a total
   tagged with an earlier turn. Never `+=` the attribute directly.
2. **Silent destruction.** `RFManipulationBaseClass.track_reference` (the
   barrier-bucket path) cleared the ledger. It reports no phi_s and no
   Hamiltonian, so clearing there destroyed a drift's entire design gain and
   drove the next station back to 0.0 eV — exactly the failure this work
   exists to prevent. FIX: it does NOT touch the ledger; boundedness comes
   from the per-turn scoping above, not from destruction. Only a real station
   consumes, via `reference.take_pending_rf_energy_gain()`.
3. **Read-order dependence.** `calc_phi_s_main_harmonic` derived from the live
   reference returned exactly pi once the station had tracked — contradicting
   the station's own `design_energy_gain` by 30 deg in the measured case. FIX:
   it reuses `_last_design_energy_gain` when that was computed for this turn.

**A fourth defect was introduced by fix 3 and caught before it landed.** The
reuse was keyed by turn alone, but every beam in a ring shares one station
object, so a second beam was handed the first one's gain — an untracked beam
returned `2.730076471` instead of pi. The cache is now keyed by turn AND a
`weakref` to the beam's own `ReferenceCoordinates`
(`_last_design_energy_gain_reference`); the weak ref is so a station never
keeps a beam's clock alive.

- **Invariant to preserve:** over one turn, the sum of every station's
  `design_energy_gain` equals the reference's total energy change, up to the
  ring-tail carry into the NEXT turn's first station. Measured exact
  (`0.00e+00` relative closure) on a 10-section EX_16-shaped ring from turn 1
  onward; turn 0 is short by the tail (6.897 %), which is the transient, not a
  defect.
- **EX_16 deliberately moved.** Its stations previously saw only ~1/3 of a
  section's ramp (one `DriftSimple` third between two `ReferenceEnergyChange`
  elements). They now see the full section share, which is the physically
  correct number — with 10 stations the kicks must sum to the turn's ramp.
  phi_s and the matched distribution shift accordingly; the example's test has
  no numeric pin and still passes.
- **Mock trap:** `Mock(spec=ReferenceCoordinates)` provides neither
  `pending_rf_energy_gain` nor a usable `take_pending_rf_energy_gain`. Any mock
  reaching `track_reference` needs the attribute set to `0.0` AND the method's
  `return_value` set to `0.0`. Six such sites in `test_cavities.py`.
- **Look-ahead is safe, verified:** every `track_reference` call site that is a
  prediction rather than real tracking uses a copy — `rf_center_grid.py` and
  `solvers.py` take `deepcopy(beam.reference)`, `simulation.py:1636` uses
  `copy()`, and `simulation._exec_track_reference` / `magnetic_cycle.py` build
  their own fresh `ReferenceCoordinates`. None can consume the real ledger.
- **Known limitation (inert):** the accumulate side is direction-blind —
  `DriftSubstepped` / `ReferenceEnergyChange` do not flip `section_i` for a
  counter-rotating beam the way the station does. Harmless today because
  `MagneticCycleByTime.get_target_total_energy` ignores `section_i` entirely;
  commented at both call sites.

### 2.15 Smaller fixes shipped alongside (2026-09-01)

- **Headless `WakeField` fed the profile window as the revolution period.**
  `get_t_rev_init()` returned `profile.profile_duration`, which
  `PeriodicFreqSolver` then adopted as `t_periodicity` — a 5 ns bunch in a
  1 us ring wrapped the wake 200x too often, silently. `WakeField.headless`
  now takes `t_rev=`, and a wrap-at-one-turn solver with no periodicity RAISES
  rather than guessing. `ContinuousMultiTurnTimeDomainSolver` keeps the
  profile-duration fallback — its window IS the turn and it asserts so.
- **`DriftSubstepped.headless()` silently returned a plain `DriftSimple`** (the
  inherited `staticmethod` hard-codes the base class): no sub-stepping, no
  ramp. Overridden; `n_substeps`, alpha and `section_index` now round-trip.
  NOTE `headless` takes no `magnetic_cycle`, so the caller must `configure()`
  one — and must RE-PASS `turn_counter` in that same call, because
  `DriftSimple.configure` rebinds it to its `None` default.
- **`relative_voltage_correction` had no zero-voltage guard**, giving a NaN
  gap voltage for a harmonic driven at `V = 0`; the correction is now zeroed,
  which is what `calc_gap_voltage_with_feedbacks` reproduces anyway.
- **Several feedbacks on one station** share the FIRST one's profile grid.
  Not an error — the usual multi-harmonic setup shares one profile — but now
  a one-shot warning when they differ.
- **`InducedVoltageObservationCR.total_voltage` now INCLUDES the feedback.**
  It previously raised `NotImplementedError` for a station carrying both a
  local wakefield and a cavity feedback; the maintainer confirmed that setup is
  valid, and recording the uncorrected RF drive would drop the whole generator
  contribution. Interpolates onto the wakefield grid when the two differ, with
  a one-shot warning.
- **numba-vs-CUDA whole-feedback equivalence** now has an end-to-end test
  (`test_backend_equivalence_numba_vs_cuda.py`, ~8 s). Agreement 1e-15..1e-17
  against a 1e-11 tolerance; verified non-vacuous (no compared array is
  bit-identical between backends) and shown to catch faults down to 1 ppb.
  See its module docstring for what it does NOT reach.

### 2.16 Two review findings answered, no code change (2026-09-01)

- **`check_fits_in_span` one-bin tolerance is CORRECT**, including for
  `MultiPassResonatorSolver` (which does use it, unconditionally). One bin is
  exact geometry, not float slop: `profile_duration` is the OUTER-EDGE span,
  one `hist_step` wider than the first-to-last-bin-centre extent the stored
  deposits carry charge over, so two consecutive deposits separated by `span`
  first coincide at `profile_duration == span + hist_step`. The worst accepted
  case touches exactly one bin, and only if the edge bins are non-empty — a
  condition the solver already warns about. Reasoning added to the docstring
  so it is not re-raised.
- **`n_substeps` changes the beam map, and that is physics.** The reference
  does NOT move identically across `n_substeps` — it CONVERGES (that is the
  element's purpose; `n=1` is 0.045 t_rf/turn off the converged value). The
  map converges with it, by exactly `eta_0 * gamma**2` times the clock
  correction: measured ratio 0.0066 at transition (where the factor is 0) and
  -0.995 at `alpha_0 = 0` (where it is -1, i.e. the map shift exactly cancels
  the clock shift and the ABSOLUTE arrival time is n-independent — only the
  frame moved). "The map should be independent of `n_substeps`" is the wrong
  invariant. Documented in the class docstring and pinned by a test.

---

### 2.17 Klystron-saturation fallback removed (2026-09-04)

**What.** `envelope_kernel.envelope_pi_scan` no longer returns
`saturation_possible`, the `max_output * (1 - 1e-9)` guard band is gone,
and `cavity_feedback._circuit_track_cells_kernel` no longer discards a
saturated segment to re-run it cell by cell in Python. The kernel's own
clamp (`output * (max_output / |output|)`, already computed) is committed.
`np.abs` was left untouched at both sites in
`generator_current_controller.py` (the clamp scale at `clamp_magnitude`
and the anti-windup threshold in `_update_generator_current`) — see
*rejected* below.

**Why it was there, measured (2 M complex samples, 1e-300…1e300).**
numba's complex `abs` matches `np.hypot(re, im)` and the naive
`sqrt(re²+im²)` bit-for-bit in the normal range, but numpy's complex
`np.abs` takes a different code path and disagrees with all of them by
1–2 ULP on ~38 % of values (max relative 4.4e-16), uniformly across
magnitudes — no pathological subset. So no numba spelling reproduces
`np.abs(complex)`.

**Why it could go.** Measured on a saturating 64-cell segment: all three
antenna-voltage grids and the PI integral come out **exactly** equal on
the two paths; only 16/64 generator-current cells differ, by 3.1e-16
relative. The anti-windup branch flip that the ULP could in principle
cause (the threshold test gating `self._integral = candidate_integral`)
did not occur. Power goes as |I|², ~6e-16 — below physical meaning.
Maintainer ruling: compare saturated segments with an `rtol`, not
bit-identity. `SATURATED_RTOL = 1e-12` sits four orders above the
measured floor and still catches any real algorithmic divergence.

**Rejected: aligning the reference to `np.hypot`.** It was implemented
and reverted the same day. It does make the two paths bit-identical under
saturation (verified: 0 mismatches over the whole double range) at no
cost, but it adds a helper, a docstring defending it and a test pinning
it, to protect a property nobody needs. Less code won.

**Cost.** RCS4, 2 turns, 200 k macroparticles, `realistic`: 13.1 s → 6.8 s
at `n_rf_periods_per_coarse_grid = 1`; 2.7 s → 0.3 s at 4. `idealised`
unchanged (never saturated). The BLonD unit suite itself dropped from
224 s to 152 s. Runtime is CPU-bound in the per-cell recursion and linear
in coarse cells; RSS stays ~600 MB — it was never memory-bound.

**Pins.** None moved: 1635 passed / 86 skipped / 0 failed after the
change (1636 before, minus the deleted alignment test). Tests:
`test_forward_pi_saturating` compares via `_compare_close` /
`SATURATED_RTOL`; new
`test_saturating_segment_is_not_deferred_to_python` spies on
`_circuit_track_cells_python` and asserts zero calls; both in
`test_envelope_kernel.py`. `test_scan_state_hands_out_a_copy`'s rationale
(a discarded kernel result must not have touched the controller) is now
historical — the copy is still the right contract.

### 2.18 Registration phase stored per segment (2026-09-11)

> **Superseded:** the phase and everything that carried it are gone
> (§2.41), and the RF-frequency offset is refused on every ring (§2.40).

**What.** The multi-section grid-vs-carrier phase is no longer bookkeeping
on `IQCavityFeedbackCoarseGrid`. `RFCenterSegment` gained
`accumulated_phase` [rad], the running phase difference up to the end of
that segment. `RFCenterGridMixin._close_previous_turn_grid` keeps the
previous passage's forward segment (`_forward_segment_carried_into_turn`);
the backfill generation continues its phase against its `omega` through the
pure `rf_center_segment.accumulated_phases`
(`_backfill_accumulated_phases`), and the forward segment inherits the last
backfill value (`_accumulated_phase_for_forward_segment`). `_track` reads
`_segments[-1].accumulated_phase` into `_carrier_slip_gap`. Deleted from the
feedback: the running total, the method that advanced it, and the held copy
of the previous passage's carrier (the carried forward segment stores it) —
pinned absent by `TestRegistrationPhaseRunningTotalStaysDeleted`. The symbol
Ψ is dropped from the code and the design RST in favour of `phi_acc`; the
older sections of this log keep their original names as records.

**Why.** The frequency change inside the backfill grid and this phase are
one piece of information. Storing it on the records the grid is built from
removes a parallel copy that had to be kept in step by ordering rules
(snapshot outside the gate, gate relying on the ≥ 2-centres invariant). The
invariant no longer guards any phase gate.

**Not removable, measured first.** Forcing the phase to zero (pytest plugin,
no source change) breaks `test_multiturn_secular_drift_long_horizon`: slope
4.8 pp/turn and 98 % error at turn 19, against −0.0026 pp/turn and 0.021 %.
The driven beam-free steady state is unaffected, as expected — the phase
only reaches carried beam deposits. On the RCS example the phase reaches
2.5–5.5° over the RCS1 ramp (16 sections) and 0.02–0.12° on RCS2/RCS4.

**Behaviour-preserving, verified.** Each prefix is summed as one array
slice, so the value a passage uses equals the former
`total + float(np.sum(increments))` bit-for-bit. The whole
`tests/unittests/physics/feedbacks` suite passes unchanged, pins and
convolution comparisons included (601 passed, 8 skipped). New tests:
`TestAccumulatedPhaseField`, `TestAccumulatedPhases`,
`TestSegmentsCarryTheAccumulatedPhase` (`test_rf_center_segment.py`, which
replace the five former running-total tests of
`TestBackfillSpanWalksSegments`) and the end-to-end
`TestTrackReadsTheForwardSegmentPhase` (`test_pi_feedback_full_tracking.py`).

**Also relevant to a future phase loop.** The RF-frequency offset never
enters this phase (it is built from design frequencies only) and is carried
separately. Changing the offset mid-run is refused on a multi-section ring
with a cavity feedback; if that is ever lifted, the offset's history across
the backfill segments needs the same per-segment accumulation, and the
segment records are the natural place for it.

### 2.19 Forward-Euler coarse step retired (2026-09-11)

> **Superseded in part:** `_kernel_step_multipliers` is now
> `_segment_step_multipliers` (§2.39).

**User decision:** "Remove the Euler solver entirely, keep a note in the
calculation of the voltage of how this is derived from the Euler and why the
Euler is an approximation of the exact solver."

**What went.** The `exponential_coarse_solver_enable` switch (passing it now
raises `TypeError`); `euler_voltage_multiplier`; `ForwardEulerValidityGuard`
with all four tripwires (per-step decay, detuning phase, coupled `|1 + L|`,
relative beam kick) and `self._euler_guard`; the wrappers
`_check_step_sizes`, `_check_beam_kick_magnitude`, `_check_beam_kicks` and
their call sites (`on_run_simulation`, `cavity_response`, the kernel glue);
the kernel glue's `voltage_init` local, which only the kick guard read. The
`@requires` on `_check_step_sizes` was inert metadata: the simulation only
collects `.requires` from the `on_*` hook it executes. Kept, because other
code or tests still use them: `_last_val_ant_voltage` (written by
`reset_arrays`, read by tests), `sampling_time_coarse` (public; it was named
in the causality-error remedy until that was corrected later on 2026-09-11 to
state the checked condition, and it has no reader in the tracking code), the
sub-stepping mode, the fine-grid solvers, `propagate_beam_free_voltage` and
the kernel with its bit-identity to the Python path.

**Why.** Euler had stayed the default after f0e7b68ce only to keep numbers
bit-unchanged. It is the first-order truncation of the exact step, needed a
guard of its own, and costs the same, because the multipliers are
precomputed per cell.

**The note** (envelope ODE, the exact step, Euler as its truncation, why
Euler is only an approximation, size and cost) lives in the Notes of
`IQCavityFeedbackCoarseGrid._advance_coarse_voltage`. The docstrings of
`exponential_voltage_multiplier`, `exponential_drive_weight`,
`_kernel_step_multipliers` and the `envelope_kernel` module point to it.

**Measured.** On the multi-turn convolution harness, Euler and the exact
step differ by 3e-14, 7.1e-7 and 8.5e-7 relative on turns 0/1/2 (1 section
static, and 4 sections accelerating alike). Re-baselined:
`TestPIFullTrackingSingleSectionFastRamp` and
`TestPIFullTrackingMultiSectionSlowRamp` pins (<= 1.22e-6; with Euler
patched back in, the old pins were reproduced exactly and to 9.3e-10). NOT
re-baselined: `TestPIFullTrackingMultiSectionFastRamp`. With Euler patched
back in it still misses its pin by 3.5e-6 (`v_min`) and 1.0e-4
(`i_max_dev`), so work running concurrently in the tree moved it, not this
change, whose own share there is 4.0e-8 / 1.22e-6. **RESOLVED 2026-09-11,
see §2.20** (the rest was the per-cell backfill frame rotation).

### 2.20 Backfill frame rotations per cell (2026-09-11)

> **Superseded:** `phi_c` and the kick-frame rotation are gone (§2.41). The
> rotations are still per cell, over the whole grid (§2.28), but carry only the
> phase-loop offset: `_cell_generator_frame_rotations = exp(-i phi_rf_loop)`.

**What.** Committed in 31ad16458, together with the forward-Euler removal
of §2.19. `_update_frame_rotations` set one generator and one kick frame
rotation per passage from the FORWARD segment's `accumulated_phase`, and
`_replay_backfill_span` composed and PI-regulated every backfill cell with
them. It now also builds, one entry per backfill centre,
`_backfill_generator_frame_rotations = exp(-i (delta_phi_rf + gap + phi_c))`
and `_backfill_kick_frame_rotations = exp(+i (gap + phi_c))`, `gap` being
`_kick_clock_slip_gap` (exact zero -> exactly `1+0j`). `phi_c` comes from
`RFCenterGridMixin._backfill_center_phases` -> the pure
`rf_center_segment.accumulated_phases_at_centers`: the centre at
segment-local time `c` of backfill segment `k` gets
`phi_start_k + (omega_carrier - omega_k) c`, with `phi_start_0` the carried
forward segment's phase and `phi_start_k` the stored phase of segment
`k - 1`. `_frame_rotations_of_cell` / `_frame_rotations_of_cells` hand the
per-cell values to `_compose_coarse_sum`, `_update_generator_current` and,
as complex128 arrays, to `envelope_pi_scan`. The forward span, the fine
grid and the beam-free seed propagation keep the passage scalars, the
demodulation and readout the forward segment's phase;
`_pi_error_frame_rotation` (`delta_phi_rf` only) stays a scalar.

**On top, in the working tree (uncommitted).**
`GeneratorRegulationMixin.reflected_current`, when `generator_frame_rotation`
is `None` and `antenna_voltage` *is* `antenna_voltage_coarse_grid` (the
default, or that very array object), takes the per-cell rotations
(`_frame_rotations_of_cells(0, len)`); any other antenna voltage (fine grid,
scalars) keeps the passage's. `reflected_power` passes it through; both
accept an array rotation. `FullTurnCavityObservation.reflected_current_coarse`
records the default, so recorded reflected currents are right on backfill
cells now.

**Why.** The backfill span replays the interval since the station's
previous passage, over which the phase is still accumulating. Rotated with
the passage's final phase, the beam-induced part of the carried voltage was
turned by the phase still to come, so the kick-frame voltage the loop
regulates jumped by the whole per-passage increment where the previous
passage's forward span hands over to this passage's backfill span. The
reflected-current default, left on the passage's rotation once the grid
was composed per cell, turned the same increment into spurious reflection.

**Measured** (fast test ramp: 4 GeV mu+, 20 MeV/turn).

- Kick-frame voltage steps (`TestKickFrameVoltageIsContinuousAcrossBackfill`).
  Before: 0.136–0.140 rad (2 sections) and 0.203–0.211 rad (4 sections) at
  the passage boundary, 400–650x the phase gate. After: largest steps
  5.4e-6 / 2.7e-6 rad at the passage boundary (2 / 4 sections), 1.1e-5 /
  1.6e-5 rad inside a backfill segment, 5.4e-6 / 8.1e-6 rad
  backfill-to-forward. Gates 3.27e-4 rad (phase) and 3.65e-5 (magnitude),
  10x the analytic bounds derived in the class docstring. The controls
  (constant energy at 4 sections, single section) pass before and after.
- Reflection of a driven, beam-free, on-resonance cavity
  (`TestReflectedPowerIsTotalOnEveryCell`). Before: 1.038–1.039x (2
  sections) and 1.084–1.089x (4 sections) its forward power on the first
  backfill cell of every station's second and later passages, i.e.
  `2 delta^2` of the 0.14 / 0.21 rad increments above. After: within
  2.2e-15 of 1 on every cell.
- `TestPIFullTrackingMultiSectionFastRamp` pins: `v_min` moved by
  <= 3.46e-6 relative (101.7 V, turn 5 / section 1), `i_max_dev` by
  <= 1.03e-4 (5.8 mA, turn 4 / section 0); both maxima re-derived from the
  pin diff of 457ea795d. The exact coarse step's share is 4.0e-8 / 1.22e-6
  (§2.19), including the whole turn-0 move; the rest is the per-cell
  rotation, which has no phase to act on before turn 1. The arrays were
  regenerated in 457ea795d (row shape fixed in 359cc3f4d); the class's pin
  comment saying so is uncommitted.
- RCS example, estimate only (a scratch per-segment patch, not this exact
  code): on RCS1 the accumulated phase gap reaches ~2° per passage, and the
  correction moved the voltage correction by <= 1.1e-3, the centroid by
  <= 0.019° and the emittance by +3.8e-4; negligible on RCS4.

**Tests.** Committed with 31ad16458:
`TestKickFrameVoltageIsContinuousAcrossBackfill` in
`test_pi_feedback_full_tracking.py` (two- and four-section fast ramp,
constant-energy and single-section controls; a zero-drive recording
controller, so the kick-frame voltage of every cell is
`pi_setpoint - error`), and in `test_rf_center_segment.py`
`TestAccumulatedPhasesAtCenters` plus the four `_backfill_center_phases`
tests of `TestSegmentsCarryTheAccumulatedPhase`. Uncommitted:
`TestReflectedPowerIsTotalOnEveryCell` (`test_two_sections_fast_ramp`,
`test_four_sections_fast_ramp`, `test_constant_energy_control_four_sections`;
gate 1e-8; non-vacuity: the readout with the passage's rotation passed
explicitly must deviate by more than 1e-3 on the backfill span of the
ramped runs; RED shown before the fix), and
`TestEnvelopeKernelBitIdentity.test_multi_section_per_cell_backfill_rotations`
(`test_envelope_kernel.py`; `_run_multi_section` gained `backfill_phases` /
`forward_phase`): phases `linspace(0, 0.28, 20)` on the 20 backfill cells,
0.3 rad on the forward span, PI with a 2-sample delay; kernel vs Python bit
identity, plus non-vacuity (the regulated backfill generator current
differs from a run with the passage's rotation on every cell).
Mutation-verified: a `_frame_rotations_of_cells` that returns the passage
scalars on every cell fails exactly this test (1 failed, 23 passed;
unmutated 24 passed). Also uncommitted:
`TestReflectedPower.test_default_rotation_is_per_cell_on_the_coarse_grid`
(`test_generator_current_pi_feedback.py`), which pins the default rule on a
three-cell grid -- the grid itself or that very array gets the per-cell
rotations, a copy gets the passage's; the pre-fix default patched back in
fails exactly it (1 failed, 8 passed). Docstrings that still described a
backfill "per-segment frame residual" were corrected in
`TestPIStepsOnEveryTrackedCell`, the slow-ramp pin comment and
`test_default_rotation_is_the_feedbacks_current_one`.

### 2.21 Diagnostic switches moved to a test variant (2026-09-11)

**User request:** "B13: implement this into a separate feedback testing
class" -- audit item B13: `debug`, `validate_grid_each_turn` and
`grid_only_no_correction` were constructor arguments consumed only by
tests.

**What.** New `blond/testing/cavity_feedback.py` with
`DiagnosticIQCavityFeedbackCoarseGrid(IQCavityFeedbackCoarseGrid)`, which
takes the three switches as keyword-only arguments and forwards everything
else. `IQCavityFeedbackCoarseGrid` lost the three constructor arguments
(passing one now raises `TypeError`), their attributes, the grid-only early
return in `_track`, the validation block in `_rebuild_per_turn_grid` and
`_write_no_correction_readout`; `RFCenterGridMixin` lost both `_debug`
snapshot blocks. The variant gets the same behaviour from overrides:
`_rebuild_per_turn_grid` validates after the production method returns,
with the span's `n_backfill_centers` and `residual_from_backfill_span`;
`_track_forward_span` and `_write_station_readout` skip the forward span
and write the neutral readout in grid-only mode;
`get_time_omega_array_backfill` records where the walk and the beam ended.
The forward snapshot needs a value local to
`get_passed_time_forward_direction`, so the mixin gained one no-op hook,
`_record_forward_projection(next_reference_altering_element_index)`, which
the variant overrides. Production docstrings name the variant as a
literal, not a Sphinx role: `blond.testing` is excluded from the docs
build, so a role would be an unresolved reference under `-W`.

**Why the moves are equivalent.** The validation used to run before
`_last_forward_cell_width` and `reset_arrays`; neither touches `_segments`,
the flat arrays or the residual scalars it reads. Grid-only used to return
before `_track_forward_span` and `_write_station_readout`; the overrides
skip the first and replace the second. The backfill snapshot was the last
statement of a method with no early return.

**Flagged, not changed.** The forward snapshot slices
`_reference_altering_elements` from `_own_index_in_reference_list`, while
the index it is handed counts through the direction's list
(`_reference_list_for_direction`). For a counter-rotating beam the slice is
therefore taken from the co-rotating list with a reversed-list index.
Preserved as it was; only the grid tests read the snapshot.

**Tests.** `tests/unittests/testing/test_cavity_feedback.py`:
`TestProductionFeedbackHasNoDiagnosticSwitches` (a `TypeError` per switch,
RED before the move; production tracking never calls `_validate_grid`; no
snapshot attribute appears), `TestDiagnosticsDoNotDisableTheFeedback`
(moved from `physics/feedbacks/test_cavity_feedback.py`, now a
`unittest.TestCase`, with the production class as the bit-identity
reference over two turns), `TestGridValidationSwitch` (one `_validate_grid`
per passage, none by default) and `TestGridSnapshotSwitch`. The
multi-section fixture of `test_rf_center_grid.py` builds the variant, so
its snapshot assertions now exercise the overrides and the hook. RED: the
new module failed to import, and the production constructor accepted all
three switches. GREEN, with `test_rf_center_grid.py`,
`test_cavity_feedback.py`, `test_rf_center_segment.py` and
`test_station_readout_edge_cases.py`: 309 passed, 33 subtests.

### 2.22 Carried beam current removed, fine-grid seed moved (2026-09-12)

**User request:** fix both E items of the audit at once — "Window-start
constraint as well as Carried beam current counted twice --> fix both by
ensuring that the beam current is 0 on the last entry of the previous and
then set 0 to the first coarse grid. For any reasonable implementation,
there should not be any beam current in the last cell."

**The defect.** A cell's beam current drives the coarse step that ENDS at
its own centre (unlike the generator current, which drives from `i-1`).
Index 0 of a span — the step from the previous passage's last centre to
this passage's first — instead read `_last_val_beam_current`, the previous
demodulation's LAST cell, which had already driven its own step. Charge
there was counted twice. Measured exactly 0.0 in every shipped
configuration, so the bias was latent, never observed.

**What changed.**
1. `_last_val_beam_current` is gone. `cavity_response` and
   `_kernel_beam_current` read the beam current from THIS passage's grid at
   every index, index 0 included (0 for a no-beam backfill segment).
2. `rf_beam_current` lost `forbid_charge_in_first_coarse_cell` and gained
   `forbid_charge_in_last_coarse_cell` (raises, same relative threshold).
   The boundary step has no cell of its own, so the last cell must stay
   charge-free; charge past the last centre already raised.
3. The fine solve is seeded from `_state_before_forward_span()` — the
   coarse state at the centre BEFORE the first forward cell (last backfill
   centre, or the carried `_last_val_*` without backfill), composed with
   the FORWARD passage's generator rotation. That centre and its held
   command are prepended to the arrays `propagate_beam_free_voltage` and
   the fine-grid interpolation consume.
4. `_check_fine_grid_initial_condition_is_causal` is deleted: the seed
   centre is at or before the passage origin while `cut_left` is asserted
   non-negative (`>= 0` since 2026-10-08; the exact profile window of the
   merged-in upstream makes `from_cutoff(0, ...)` an exact 0.0 where the
   old roundoff gave 6e-27 s), so it could never fire again.
5. New helper `_step_into_first_cell`, shared by `_coarse_step_sizes` and
   the seed, so the step into a segment's first cell has one spelling.

**Why the window start is now free.** The seed predates every deposit of
the passage, so the first forward cell is an ordinary cell: its charge
drives the step into its own centre once, and the fine solve integrates
the same charge once.

**Tests.** RED first, 7 failures.
`test_beam_loading_sign_vs_design_rf_phase.TestBunchInTheFirstCoarseCell`
puts the fixture bunch at 0.3 `t_rf` — inside the first coarse cell, which
spans `(-0.5, +0.5] t_rf` on that grid — and requires the induced kick to
equal the same bunch one RF period later to 1e-6 of peak; the double count
would roughly double it. Plus a non-vacuity check that the demodulation
really fills cell 0, and that the bunch still loses energy to its own wake.
`test_mucol_cav_fdbk.TestFineGridSeedPrecedesTheWindow` (renamed from
`TestFineGridInitialConditionCausality`) pins the seed directly: a 50 A
deposit in cell 0 with a charge-free window leaves the fine grid at zero.
`test_helpers` swaps the first-cell raise for a last-cell raise. GREEN over
the whole `tests/unittests/physics/feedbacks` tree: 604 passed, 8 skipped,
311 subtests.

**Outer repo, NOT changed.** `muon_collider_blonder` still places the bunch
so the whole window clears the first RF period (`simulation.py:1237-1239`,
guards at `:2013-2028` and `run_chain.py:563-568`). That is now stricter
than BLonD requires; relaxing it would move the bunch and force a
re-calibration of `MATCHED_LOADING_PASSAGES`.

### 2.23 Demodulation frame stated, first-passage tail folded in (2026-09-12)

Audit item B5 — "demodulation frame derived from grid geometry, then
asserted constant". The assert was KEPT deliberately; the two things around
it are what changed.

**What (A): the first passage's tail comes from the grid bookkeeping.**
`IQCavityFeedbackCoarseGrid._seed_initial_demodulation_frame` (61 lines,
called from `on_run_simulation`) is gone. The rule it carried now lives in
`RFCenterGridMixin._close_previous_turn_grid`, which produces every other
segment tail: when no segment has ever been generated
(`_last_segment_omega_design is None`) AND a parent RF station exists, the
live `_residual_time_last_rf_centers_calculation` is continued backwards out
of the segment tiling — `n t_rf - t_rf / 2`, i.e.
`omega_c * tail = 2 pi n - pi`, which is `pi` (mod `2 pi`) for integer `n` —
before the `_residual_time_carried_into_turn` snapshot. The
`_parent_rf_station is not None` half matters: hand-built grids (tests,
direct `circuit_track` callers) have none and keep the `__init__`
placeholder exactly as before. Only the
time is continued, never `_residual_taps_last_rf_centers_calculation`: the
taps say where the NEXT segment is seeded, and the first forward segment
must still start at the design bucket phase, so the grid geometry — and
every `delta_t` the coarse recursion consumes — is bit-identical. The
reasoning now sits in that method's FIRST PASSAGE docstring note.

**Why.** A run-start hook had to be ordered by hand against the first
`_track`, while the value it writes is consumed by the grid twice (the first
passage's demodulation frame and the first coarse step's length). Same rule,
in the place that owns it.

**Measured (A).** Byte-identical. A 3-turn tracked run of the 1- and
2-section fixtures of `test_pi_feedback_full_tracking._run_config` (4 GeV,
20 MeV/turn) reproduces `v_min`, `v_last`, `i_max_dev` and `phi_corr`
character for character before and after.

**What (B): the demodulation frame is stated, not derived.**
`rf_beam_current` gained `demodulation_phase: float | None = None`. Given,
it replaces the `dT`-derived rotation `dT * omega_c`; `dT` keeps its second
role, the fine-to-coarse binning shift, which follows physical sample times.
`carrier_phase_offset` still adds on top. `None` — every other caller, e.g.
the fine-grid-only reference calls at `dT=0.0` — is unchanged.
`calculate_rf_beam_current_partial` passes `demodulation_phase=np.pi`, the
convention value the grid is built to deliver, after
`_assert_demodulation_frame_aligned(dT_demodulation)` has checked the grid.
The "KNOWN APPROXIMATION — stale-residual frequency lag" note at that call
site is deleted: the lag no longer reaches the beam current. The guard is
unchanged in substance and still raises (a sub-step other than 0.5, a
harmonic that is not a whole number of RF periods per segment); its
docstring gained a paragraph saying the demodulation no longer consumes the
product, and its message was reworded from "The beam-current demodulation
frame is not aligned with the RF bucket" to "The coarse grid is not aligned
with the RF bucket. The beam current is demodulated at the convention value
pi, and the grid must sit there too …". The two tests that asserted the old
wording now assert the stable substring `not aligned with the RF bucket`
(`test_misaligned_sub_step_is_rejected` and the harmonic-divisibility test
in `test_mtw_vs_nondriven_feedback.py`).

**Why.** `dT` is the tail left by the PRECEDING segment while `omega_c` is
THIS segment's carrier, so under a ramp their product misses `pi` by the
fractional per-segment frequency change. The convention admits exactly one
value, so state it and leave the guard to check the geometry against it.

**Measured (B).** Frame lag |frame − nearest odd multiple of pi|, in units
of pi, on the `_run_config` ramp (4 GeV, 20 MeV/turn, 3 turns): 3.5e-6 at
one section, 1.7e-6 at two, 8.7e-7 at four (more sections, smaller frequency
step per segment), against 1.9e-11 at constant energy. The shipped
programmes are the other end of the range and stay valid: 7.9e-8 pi on RCS1,
9.4e-10 pi on RCS2. Trajectories moved, but inside the 1e-6 pin tolerance,
so NO pin was regenerated: `v_min` by at most 4.8e-7 relative (1 section) /
2.4e-7 (2 sections), `i_max_dev` 7.7e-8 / 8.3e-8, `v_last` 2e-16 / 4e-16.
`phi_corr` moved 1.1e-5 / 3.4e-6 relative (of ~0.029 rad); no pin covers it
— it is gated only at zero intensity, where the beam current cannot move.

**Tests.** RED first, once per half:
`test_the_feedback_has_no_run_start_seed_hook` for A,
`KeyError: 'demodulation_phase'` for B. New classes:
`TestFirstPassageDemodulationFrame`
(`test_beam_loading_sign_vs_design_rf_phase.py`) — a ring whose RF station
is the FIRST reference-altering element, so the backfill walk generates
nothing on turn 0, tracked 3 turns with `rf_beam_current` wrapped in a mock;
it gates every passage's `omega_c * dT` at 1e-6 rad from pi and pins the
hook absent. `TestRfBeamCurrentDemodulationPhase` (`test_helpers.py`, 3
tests: the stated phase replaces the derived rotation; the binning still
follows the time, with a non-vacuity check that a changed `dT` does move the
coarse cells; `carrier_phase_offset` still adds on top).
`TestDemodulationFrameIsStatedNotDerived`
(`test_pi_feedback_full_tracking.py`, 3 tests: every passage demodulated at
exactly pi; the geometry it replaces carries the ramp lag, bounded below by
1e-7 pi and above by the guard's 1e-3 pi at 1/2/4 sections; a
constant-energy control below 1e-9 pi). GREEN over
`tests/unittests/physics/feedbacks`: 612 passed, 8 skipped, 323 subtests
(604 / 8 / 311 before these changes, +8 tests).

### 2.24 `_generator_active` gate removed (2026-09-12)

Audit item B14. The gate was a per-turn boolean, refreshed in
`reset_arrays` from everything that can source the generator component (an
attached controller, the feedforward bias, the held command carried over
the turn boundary, the carried component voltage — the last of which an
`initial_voltage` or pre-fill seeds). While False it skipped the
generator-component update, the kernel's write of
`antenna_voltage_gen_coarse_grid`, and every composition multiply, so that
a feedback with nothing driving it stayed bit-identical to the pre-split
single-state recursion.

**Why it could go.** When the flag was False the component was identically
zero, so the skipped work was arithmetic on exact zeros: `0 * rotation` is
`0` and `x + 0` is `x` for every finite double. The gate could therefore
never change a value — it was an optimisation plus insurance, and it bought
the insurance with an asymmetric invariant (the kernel not writing the
generator grid made its zeros prefill load-bearing) plus a `bool` threaded
through eight read sites, the `envelope_pi_scan` signature included. It
also never fired in production: every example run has a controller or at
least the feedforward bias and `initial_voltage`, each of which sets it
True. The False branch was reachable only for a feedback with no
controller, zero bias and no initial voltage — a pure beam-loading test
object.

**Removed, all eleven sites**: the attribute in
`_init_turn_boundary_carries` and its refresh in `reset_arrays`; the
`generator_active` kernel argument and its `if/else` in `envelope_pi_scan`;
the conditional grid write in `_circuit_track_cells_kernel`; the early
return in `_compose_coarse_sum`; the skipped component update in
`cavity_response`; the early return in `_state_before_forward_span`; the
skipped rotation of the generator current in `_resolve_fine_grid_voltage`
and in `cavity_response_fine`; and the four docstring paragraphs that
explained the gate.

**Tests.** New `TestUndrivenGeneratorComponentNeedsNoGate`
(`test_envelope_kernel.py`, 4 tests): the gate absent (the RED), the
generator component exactly zero on both paths, the composed sum bit-for-bit
the beam component although the frame rotation is `exp(-0.7j)` rather than
unity, and the two paths bit-identical on an undriven segment. The harness
grew two keywords (`_make_feedback(generator_current_bias=...)`,
`_seed_single_segment(generator_current=...)`) so a feedback with nothing
driving it can be built at all — the module's fixtures all carried the
0.02 A bias, so the inactive branch was never exercised there.

**GREEN.** `tests/unittests/physics/feedbacks`: 616 passed, 8 skipped, 329
subtests (612 / 8 / 323 before, +4 tests / +6 subtests). Full
`tests/unittests`: **1806 passed / 89 skipped / 382 subtests / 0 failed**,
362 s.

### 2.25 LLRF sampling rate decoupled from the cavity step (2026-09-12)

The coarse grid is the CAVITY MODEL's step. At the default
`n_rf_periods_per_coarse_grid = 1` that is one RF period, so stepping the
controller on every cell modelled an LLRF sampling at **1.3 GHz** — which
no hardware does. `IQCavityFeedbackCoarseGrid` now takes
`controller_update_interval` (default 1): the controller is evaluated every
x-th coarse cell and its command is held, zero order, over the cells in
between, while the cavity recursion keeps stepping every cell.

- **Free-running clock.** The phase is carried across spans and turns in
  `_circuit_track_cells` (`_controller_update_phase`, advanced by the cells
  each span consumed), and passed to the kernel as an offset, so no extra
  kernel return value was needed and a segment boundary or a passage does
  not re-phase the loop. Coincident cells count as cells: they carry no
  time, but the clock is a cell counter, and the jitter is one cell of a
  sub-step.
- **The hold is written, not implied.** Between samples the cell's
  generator current is set to the command that drove it, so the grid — and
  the fine-grid solve that interpolates it — is a faithful staircase. The
  drive chain reads `generator_current_coarse_grid[idx-1]`, so leaving the
  prefilled bias there would have snapped the drive back between samples.
- **`n_delay` now counts CONTROLLER samples**, not coarse cells. A physical
  round-trip delay must therefore be discretised on
  `controller_update_interval * coarse_step`; the outer `llrf_tuning` does
  that. Getting this wrong multiplies the latency by x silently.
- **The integrator credits the whole interval.** `delta_t` is the cavity
  step times the interval, exact inside a segment (uniform steps) and one
  sample's approximation across a boundary.
- **Gains stay physical.** K_p and K_i are A/V and A/(V s); the sampling
  rate does not rescale them. The outer derivation keeps deriving them
  from the delay in CAVITY steps, so `stability_product` is unchanged and
  the shipped tuning is untouched.

**Tests.** `TestControllerUpdateInterval` (`test_envelope_kernel.py`, 8
tests, incl. the bit-identity pin at interval 1 and the free-running clock
across two spans). GREEN over `tests/unittests/physics/feedbacks`: 624
passed, 8 skipped, 335 subtests (616 / 8 / 329 before). The 17-turn RCS1
example reproduces line for line at the default.

**Shipped default (outer repo).** `RunConfig.llrf_update_interval`
defaults to `LLRF_UPDATE_INTERVAL = 16` cavity-model steps — 81 MHz at the
one-RF-period coarse grid — and `ChainConfig` carries it to every stage. It
is a count, not a time: the controller can only be evaluated on a cell
boundary, so an integer number of model steps is all the model can express,
and a period in seconds would only be a number rounded to it. The delay
line counts controller samples (81 on RCS1, not 1296); the gain and the
integral time keep being derived from the delay in CAVITY steps, so the
shipped tuning is numerically unchanged. Full-ramp RCS1 moves in the fifth
digit: deepest sag 8.46 % unchanged, average 7.56 -> 7.57 %, rigid phase
-0.892 -> -0.894 deg, bunch length and emittance unchanged.

**Measured** (RCS1, 5 turns, outer sweep): from 1.3 GHz down to 5 MHz the
loop stays stable and the run barely moves — deepest sag 8.049 % -> 8.172 %,
injection dipole 0.843 -> 0.873 deg, bunch length and emittance unchanged
to four digits. The discrete spectral radius FALLS with slower sampling
(0.99968 -> 0.93746): the delay dominates, and it is the delay measured in
samples that shrinks. What the decimation really costs is the hold's
half-sample lag, 6 ns against a 1 us round trip at 81 MHz.

### 2.26 Per-station beam phase loop (2026-09-12)

> **Superseded in part:** the loop attaches to the feedback (§2.31) and is
> clocked by it (§2.28); the station clock is `phi_rf_loop` alone (§2.40);
> `_absorb_phase_loop_step` was replaced by per-cell step rotations (§2.28).
> The outer prototype named under (d) no longer exists.

The §3.3 ruling covers only the GLOBAL once-per-turn loops; the per-station
loop it left open (scope narrowed the same day) is now in BLonD.

- **Station knob.** `RFStationBaseClass.phi_rf_loop` (default `0.0`),
  third term of `phi_rf = phi_rf_design + delta_phi_rf + phi_rf_loop`.
  A phase STEP of the RF reference, not the frequency slip that
  `delta_phi_rf` accumulates — the distinction the feedback acts on.
- **Element** (as first shipped; superseded by §2.27 the same day).
  `blond/physics/feedbacks/station_phase_loop.py`:
  `StationPhaseLoop(BeamPhysicsRelevant)`, placed in front of a station
  in ONE beam's traversal order. Per passage it measures
  `omega_rf_design * mean(dt)` against `reference_phase`, appends to a
  `StationPhaseLoopRecord` (turns, errors, corrections; one record shared
  by all elements acting on one beam) and writes
  `phi_rf_loop = -gain * error(delay_stations passages ago)`. Probes,
  other beams and empty beams are ignored. `wrap_phase` folds into
  `(-pi, pi]`.
- **What the cavity feedback does with the offset** — two things, both
  bit-exact no-ops while it does not change:
  1. the *station clock* `delta_phi_rf + phi_rf_loop` replaces
     `delta_phi_rf` in `_update_frame_rotations` (generator composition,
     PI-error rotation; the backfill cells compose with the offset in
     force BEFORE the passage, `_phi_rf_loop_seen`). So the
     design-anchored generator field walks off the actual RF by MINUS
     the step, as under the slip, and an attached controller removes it.
  2. `_absorb_phase_loop_step`, a new `_track` phase between the backfill
     replay and the forward span: counter-rotates the carried
     beam-sourced envelope by `exp(-i step)` on the state the forward
     span starts from (last backfill centre, or the value carried across
     the boundary) and on its composed sum. Reason: the
     demodulation/readout chain keeps deposits fixed RELATIVE TO THE RF
     WAVE — right for a slip (the tuner makes the cavity follow), wrong
     for a step (the beam-induced field does not jump).
- **Why a step actuator damps.** An RF phase offset is a thin lens on the
  energy coordinate, so the loop needs an error about a quarter
  synchrotron period old; on RCS1 (cell advance 0.49 rad) the previous
  station's measurement is close enough and a POSITIVE gain damps. Sign,
  gain for a damping time and which delay damps are the outer
  `phase_loop_analysis.DipoleLoop` model's (1.25 `Q_s`/turn: once per
  turn is aliased and a period late).
- **Not done / open.** (a) The sensor is the beam's own `mean(dt)`, not
  the cavity feedback's demodulated beam current that §3.3 names as the
  intended one — a later swap behind the same element. (b) Two beams:
  each beam gets its own elements and record; nothing exploits the
  synchrotron-frame symmetry the maintainer stated (2026-09-12). (c)
  `reference_phase` is the caller's (the launch phase); no
  auto-reference. (d) The outer example's prototype
  `phase_loop.PerStationPhaseLoop` still writes `phi_rf_design` and has
  not been switched to this element.
- **Collateral fix.** `test_rf_center_grid.py` carried a stray
  `from core.beam.beams import Beam` (committed in `0659e3623`) that
  aborted collection of the WHOLE feedback suite; removed.
  `TestPIErrorFrame` (`test_generator_current_controller.py`) builds a
  station-less feedback and patches `delta_phi_rf`; it now patches the
  new `phi_rf_loop` accessor the same way.

**Tests.** `tests/unittests/physics/feedbacks/test_station_phase_loop.py`
(11). Full tracking: `TestPhaseStepKeepsTheBeamInducedFieldInPlace`
(undriven 63 GeV cavity, step 0.3 rad: absolute readout phase continuous
within 0.03 rad of the unstepped run), `TestPhaseStepWalksTheGeneratorFieldOff`
(`phase_correction == -phi_rf_loop`, 1e-9), `TestStationPhaseLoopOnTheRing`
(2 sections, 4 GeV constant, 12 turns, 2° launch error, gain 0.5, delay 1:
error scatter 2.4° → 0.08°; no loop 2.6° → 1.7°; mirrored gain, delay 2: 2.8° →
6.8°; zero gain bit-neutral on the pins). Docs: overview *Classes at a
glance* + *Interplay with the RF station* (`phi_rf_loop` knob) +
*Validation*; test RST entries.

### 2.27 Phase loop attached to the station, beam-blind (2026-09-12)

> **Superseded in part:** the loop attaches to the feedback, not the station
> (§2.31), its latency is `n_delay` controller samples, not `delay_s` (§2.28),
> and it measures the centroid inside the profile window (§2.40).

Maintainer request: a real loop cannot know which bunch just passed, so
the per-beam ring element of §2.26 became a station attachment like the
cavity feedback.

- **Attachment.** `RFStationBaseClass.phase_loop` (default `None`),
  set by `StationPhaseLoop(station=...)` on construction (one per
  station, a second raises). `RFStationBaseClass._track` runs it right
  after the probe refusal and the base track, BEFORE the cavity feedbacks
  and the kick, so the feedback absorbs the step on the same passage.
  Bit-neutral without a loop (the attribute is `None`).
- **Beam-blind.** No `beam` argument, no identity filter, no
  `turn_fraction`, not a ring element any more (plain class with
  `track(beam)`). Every passing bunch (probes and empty bunches
  excepted) is measured and appended to the STATION's own record, stamped
  with `beam.reference.time`.
- **Latency in seconds.** `delay_s` replaces `delay_stations`: the
  correction is `-gain` times the newest record entry at least `delay_s`
  old (`StationPhaseLoopRecord.newest_at_or_before`, scanned from the
  newest so out-of-order stamps are safe), `0` the passage itself,
  nothing old enough writes `0`. With two bunches a latency of one cell
  lands on the other bunch's passage at the lag-1 stations and on the
  previous turn's own passage elsewhere — the example's linear model
  (`DipoleLoop.kick_lags`) reproduces that arithmetic. Latencies equal to
  a passage spacing are ambiguous at float equality; choose them off the
  grid.
- **Record fields** renamed `turns -> times` [s].
- **Physics, tracked on the 2-section 4 GeV fixture** (gain 0.5): zero
  latency 2.4 -> 0.19 deg, half a turn 2.3 -> 0.07, a full turn 2.6 ->
  0.29, without loop 2.6 -> 1.7, mirrored 2.8 -> 6.9. On the outer RCS1
  (ramped, 4 turns, 2 deg launch error, gain 0.19): zero latency 2.25 ->
  0.94 deg RMS, ~~any latency >= 1 cell anti-damps (2.6 -> 3.4)~~. At
  constant energy the outer model with the station-record latency rule
  gets signs and orderings; numbers in the outer README limitation 11.
  **The latency claim is SUPERSEDED by §2.28**: it described the
  event-driven loop, whose write waited for the next passage. Clocked on
  the controller sample the same latencies damp (1 cell 2.27 -> 0.75,
  2 cells 2.32 -> 0.37, 4 cells 2.43 -> 0.34). The rest of this bullet
  still stands. Per-ring gain optima: §2.29, not this section.
- **Sensor unchanged**: the passing bunch's `mean(dt)`; the cavity
  feedback's demodulated beam current stays the intended next step.

**Tests.** `test_station_phase_loop.py` rewritten (10: attachment,
latency arithmetic, beam-blindness, probes/empties, wrap, negative
latency, time ordering). Full tracking: harness attaches the loop
(`phase_loop={"gain", "delay_s"}`), `TestStationPhaseLoopOnTheRing`
re-pinned + `test_a_latency_of_a_turn_still_damps`. Docs: overview
module entry, test RST entries.

### 2.28 Per-cell station clock; phase loop clocked by the feedback (2026-09-12)

> **Superseded in part:** the constructor takes `feedback=`, not `station=`
> (§2.31), and `_cell_kick_frame_rotations` is gone (§2.41).

Maintainer request: the phase loop must run on the cavity loop's clock.
Two changes, the first bit-neutral on its own.

- **Per-cell station clock (step A).** `_update_frame_rotations` now
  builds, for the WHOLE passage grid (backfill cells then forward span),
  four per-cell arrays: `_cell_generator_frame_rotations`,
  `_cell_kick_frame_rotations`, `_cell_pi_error_frame_rotations` (the
  PI-error rotation was a per-passage scalar) and
  `_cell_beam_step_rotations` (`exp(-i step)` where the phase-loop offset
  steps between a cell and the one before, the first cell stepping from
  `_phi_rf_loop_seen`; exactly `1+0j` elsewhere). The offsets come from
  `_phase_loop_offsets_of_grid`. `envelope_pi_scan` takes
  `pi_error_frame_rotation` per cell and a new `beam_step_rotation` array
  (applied to the carried beam component before the cell's advance, only
  when != 1, so the no-step path is bit-identical); the reference
  recursion and `_state_before_forward_span` do the same;
  `_update_generator_current` reads `_pi_error_frame_rotation_of_cell`.
  `_absorb_phase_loop_step` is gone: a station-written `phi_rf_loop`
  without a clocked loop is a step at the first forward cell, i.e. the
  same physics as before. Pins: 759 passed unchanged.
- **Clocked loop (step B).** `StationPhaseLoop(station=, reference_phase=,
  gain=, n_delay=)` with `n_delay` in CONTROLLER SAMPLES. The feedback
  runs it (`_clock_phase_loop`, before `_update_frame_rotations`): it
  records the passage's centroid phase with `measure(phase, time=,
  cell=, applied=)` (cell = the bunch's own coarse cell, located from
  its centroid in the profile window), samples the loop's output over
  ALL cells of the grid on the controller clock (`_cells_tracked`, a
  running cell counter whose residue is `_controller_update_phase`),
  holds it between samples, and writes the offset at the bunch's cell
  into the station's `phi_rf_loop` for this passage's kick. Forward
  cells whose offset differs from the bunch cell's get their own
  generator and PI-error rotations (the scalars stay for the bunch cell,
  bit-identical). Two traps found on the way: holding the forward span
  discarded every write at the lag-1 stations, where the previous
  bunch's window runs up to the next passage with no backfill cell in
  between; and filling the forward cells' rotations from the scalar
  half-applied a step inside a window (beam rotated, generator not), so
  the PI only started at the next backfill — both halved the RCS2/RCS4
  damping. The station's `_track` no longer calls the loop; a
  station without a feedback never runs it. Record fields: `times`,
  `cells`, `errors`, `corrections` (the offset the passage was kicked
  with).
- **What changed physically.** The reference now steps at the sample
  where a measurement becomes `n_delay` samples old, wherever that falls
  between passages, and the PI starts removing the walk-off from that
  sample; a latency shorter than a passage spacing has a graded effect
  and no float-equality ambiguity. Zero latency means the first sample
  after the passage.

**Tests.** `test_station_phase_loop.py` rewritten (11: attachment,
sample/hold arithmetic, latency in samples, beam-blindness, ordering).
Harness `phase_loop={"gain", "n_delay"}`; `TestStationPhaseLoopOnTheRing`
(latency in cells x `harmonic // 2` samples) passes unchanged in its
assertions. Feedback + cavities + simulation suites green (760 passed).

### 2.29 Gain optima re-measured; outer hand-over phase (2026-09-14)

No BLonD code change. Two maintainer questions answered, both of which
invalidate numbers this file and the outer docs had carried since before
§2.28.

- **The pre-rewrite gain scan is only half valid.** Every per-ring gain
  in circulation came from the event-driven, per-beam loop. Re-measured
  with the clocked beam-blind loop (outer `run_example`, 12 turns, 2 deg
  symmetric launch, 5 000 macroparticles, `--llrf idealised`, envelope
  rate per turn of the per-station centroid trace):

  | ring | old claim | measured | best rate/turn |
  | --- | --- | --- | --- |
  | RCS1 | 0.15–0.19 | 0.1–0.2 | 0.14 |
  | RCS2 | monotone to 0.45 | 0.3 | 0.33 |
  | RCS3 | wants > 0.45 | 0.5–0.6 | 0.15 |
  | RCS4 | monotone to 0.45 | 0.3 | 0.33 |

  Two claims are now WRONG. Every ring **loses** damping above its
  optimum, so "monotone to 0.45" was an artefact of the old loop. And
  **the RCS1 ceiling is the transient, not the rate**: the peak RMS
  dipole over the ramp is 2.2 deg at gain 0.2 but 8.7 at 0.4, 24 at 0.6
  and 135 at 0.8, while the END state still looks damped up to 0.6 — a
  scan that reads only the final amplitude will recommend 0.5 there. Use
  0.2 on RCS1 for that reason and 0.3 elsewhere; 0.2 is the one value
  safe on all four.
- **Why the optima moved down: the beam-blind loop is twice as fast.**
  Each station now measures and writes on BOTH passages per turn instead
  of one per beam, so the same gain acts twice as hard. The intended
  effect of §2.28 also shows: 0 and 1 us of latency now agree to the
  third digit on all four rings (they did not before).
- **Where the outer model fits.** Its low-gain slope is right to ~5 %
  (RCS2 0.209 vs 0.211 modelled at gain 0.2, RCS4 0.156 vs 0.167); above
  each ring's optimum it keeps rising where tracking falls, so it must
  not be used to pick a gain above the optimum it reports.
- **Why RCS1's tune is the outlier** (maintainer question; `Q_s` = 1.25
  per turn drives the whole per-station design, §3.3). It is `V/E`, not
  `V`: RCS1 has the second LOWEST absolute voltage of the four. Factors
  of `Q_s^2 ~ h alpha V |cos phi_s| / E` against RCS1 — RCS2 `V/E`
  0.127x, `alpha` 0.86x, `h` 1.00x, `|cos|` 1.06x; RCS3 0.048x / 0.31x /
  1.79x / 0.80x; RCS4 0.110x / 0.20x / 5.85x / 0.53x. `V/E` dominates
  (0.428 on RCS1 against 0.047 on RCS4), `alpha` reinforces it, the
  synchronous phase helps RCS1 (it sits further from the zero crossing,
  so more voltage is left for focusing) and only `h` pushes back. Root
  cause is muon decay: RCS1 must take 63 -> 314 GeV in 17 turns, 23 % of
  the beam energy per turn against at most 4 % anywhere else, which
  forces 27 GV of RF at only 63 GeV.
- **Outer repo: the chain hand-over threw the extraction phase away.**
  `inject_beams_from` re-centred `dt` on the new machine's synchronous
  point unconditionally, so every stage started on-phase whatever phase
  the bunch left the previous one at, and a stage's phase loop never saw
  a real injection error. New `ChainConfig.carry_over_bunch_phase_offset`
  (default `False`) carries it as a PHASE, not a time: the centroid error
  against the previous machine's synchronous point in that machine's RF
  radians, divided by the new machine's `omega_rf`, on top of
  `injection_offsets_t_rf`. Carrying raw `dt` would be wrong because each
  machine reduces its harmonic to a multiple of `2 n_sections`, so the RF
  periods differ per machine AND per layout (at 16 sections RCS1 and RCS2
  land on the same harmonic and differ only at 1e-6; RCS2 -> RCS3 nearly
  doubles `h`). Recorded as `Handover.carried_phase_rad` and listed among
  the fields that invalidate fitted transfer offsets. Off by default:
  `MATCHED_LOADING_PASSAGES` and the fitted offsets were calibrated
  without it. An RCS1 -> RCS2 smoke run carries -0.161 deg.

**Tests.** No BLonD test change. Outer
`cr_impedance_studies/test_rcs_chain.py` +2
(`test_carry_over_bunch_phase_offset_injects_at_the_extraction_phase`,
`..._is_an_opt_in_chain_knob`): 21 passed + the documented
optimised-offsets failure; `test_rcs_phase_loop.py` 37 passed unchanged.
Outer pre-commit clean on `run_chain.py`, the example README, the chain
tests and the outer `CLAUDE.md`. Docs: outer README knob rows for
`--carry-over-bunch-phase-offset` and the re-measured gains, outer
`CLAUDE.md` phase-loop and hand-over bullets.

### 2.30 A loop needs a feedback: attachment guard (2026-09-14)

> **Superseded:** the guard and its test were removed in §2.31; the loop now
> attaches to the feedback.

**Not my change.** A maintainer added a guard to `StationPhaseLoop.__init__`
in the working tree; found because it turned the feedback suite red.

- **What it does.** `if not station.any_feedback_not_none: raise
  ValueError(...)`. Correct in intent and consistent with what this module
  always documented: the loop is clocked by the station's cavity feedback
  (§2.28), so a loop on a feedback-less station is constructed and then
  silently never runs. Better an error than a no-op. `any_feedback_not_none`
  is a real property (`cavities.py`), so it works as written.
- **What it broke.** 8 of the 11 tests in `test_station_phase_loop.py`,
  which build a loop on a bare `SingleHarmonicRFStation` on purpose, to pin
  the sample-and-hold arithmetic, the latency counting in controller samples
  and the beam-blindness WITHOUT standing up a cavity feedback. Those are
  the only tests that pin that arithmetic cell by cell; the full-tracking
  tests cannot.
- **Resolved on maintainer instruction** ("keep the guard, fix the line
  length and the tests; the fix should be a dummy or mock attached to the
  cavity, then the test can stand as-is"):
  - the message wrapped to 79 cols (it was one 111-char line), wording kept;
  - the `Raises` section now documents the third reason;
  - the test helper gained `_station_with_feedback`, which puts a
    `unittest.mock.Mock()` in `cavity_feedback_list` — the established
    double in this tree (`test_station_readout_edge_cases.py` does the
    same). **All 11 tests stand unchanged**;
  - `test_a_station_without_a_feedback_is_refused` added, so the guard is
    pinned rather than only enforced (12 tests now).
- **Also fixed, mine from §2.28:** three dangling doc references in
  `cavity_feedback.py` — `:meth:`_absorb_phase_loop_step`` (deleted in
  §2.28) and two mentions each of `_backfill_generator_frame_rotations` /
  `_backfill_kick_frame_rotations` (renamed to `_cell_*` in §2.28). Also one
  80-col line in the `station_phase_loop` module docstring.

**Verification.** `physics/feedbacks` + `physics/test_cavities.py` +
`core/simulation/test_simulation.py`: **761 passed / 12 skipped / 347
subtests** (760 before, +1 for the new guard test). `physics/feedbacks`
alone: 643 passed / 8 skipped / 339 subtests. Outer
`test_rcs_phase_loop.py` + `test_rcs_chain.py`: 59 passed — the guard does
NOT affect the outer example, which attaches its loops after the feedbacks
exist. Pre-commit clean on all three files except `check copyright`
(bare-`python` 9009, §0); the venv copyright check exits 0.

**FLAKE, logged so the next person does not chase it.**
`test_rcs_chain.py::test_chain_records_the_full_turn_when_asked` failed once
in a combined `test_rcs_phase_loop.py + test_rcs_chain.py` run and then
passed on an identical re-run of the same pair and in isolation. Nothing in
this section can reach it (the guard is deterministic and that test uses no
phase loop). Unreproduced so far; treat a single failure there as a flake
until it repeats, and if it does, suspect order-dependent global state
rather than the chain code.

### 2.31 Loop attached to the feedback; Timing class renamed (2026-09-14)

Maintainer request, after a design review of the phase-loop coupling.

- **Attachment inverted.** `StationPhaseLoop(feedback=...)` replaces
  `station=...`. The loop sets `feedback.phase_loop`, and
  `RFStationBaseClass.phase_loop` **is gone** — nothing reaches back from a
  station to a loop any more. `_clock_phase_loop` reads `self.phase_loop`
  instead of `getattr(self._parent_rf_station, "phase_loop", None)`.
  `loop.station` survives as a derived property (the feedback's parent) and
  `loop.feedback` is new. `LocalFeedback` gained a public read-only
  `parent_rf_station` property, which is what the derivation reads instead
  of the private field.
- **Why.** The feedback is both the loop's clock and its actuator, so the
  dependency was loop -> station and feedback -> station -> loop for a
  relationship that is really feedback -> loop. **The §2.30 guard is
  therefore deleted**: a loop on a station without a feedback is now
  unrepresentable rather than refused, because there is nothing to attach
  it to. An error class was removed instead of being handled. The
  "already carries a loop" guard stays, moved to the feedback.
- **`IQCavityFeedbackTimingClass` -> `IQCavityFeedbackCoarseGrid`.**
  "TimingClass" named nothing; what distinguishes it from
  `IQCavityFeedbackBase` is that it integrates the envelope on the coarse
  grid. 287 occurrences over 47 files, both repos and the docs, including
  `DiagnosticIQCavityFeedbackTimingClass` in `blond/testing/` and two
  tests that assert the mixin self-annotation **as a string** (they rename
  with it). Not exported from any `__init__`, so no alias was needed on
  this unmerged branch.
- **The mixins are documented as what they are.** `RFCenterGridMixin` and
  `GeneratorRegulationMixin` now say in their class docstrings that they
  are NOT reusable mixins: every method annotates `self` as the concrete
  class (21 and 7 methods respectively) and reaches into its state, so
  they are file-level partitions of one 3600-line class, kept apart for
  readability. The self-annotation is pinned by a test, so the coupling is
  deliberate rather than accidental.
- **Deliberately NOT done** (reviewed, rejected as churn for an
  abstraction nobody asked for): splitting the class five ways into grid
  geometry / station adapter / envelope solver / regulation / reference
  modulation. The grid-geometry boundary is the only genuinely clean one;
  the others are blurred by the accumulated-phase arrays that the solver
  and the regulation both read. Left as a note here rather than a change.

**Verification.** Full `tests/unittests`: **1834 passed / 89 skipped / 392
subtests / 0 failed**. Feedbacks + cavities + simulation: 762 passed / 12
skipped / 347 subtests (up 1 from §2.30: the guard test became
`test_the_station_is_the_feedbacks_own`, and a second pins that the station
no longer carries the attribute). Outer `cr_impedance_studies` (minus the
convergence module): **150 passed**. Pre-commit clean on all 47 changed
files except `check copyright` (bare-`python` 9009, §0); the venv check
exits 0. TDD: the 11 arithmetic tests were moved to the new API first and
observed RED (11 failed / 2 passed) before the implementation.

**Note for whoever reads §2.30 next:** its guard no longer exists. The
problem it solved is now structural.

### 2.32 P generator loop; control laws taken out of the cavity kernel (2026-09-21)

Maintainer request: a proportional generator loop, fully separate from the
PI one, with its own tuning and stability laws. Mid-task: "the PI law should
not be coupled into the cavity model."

- **The kernel was the PI.** `envelope_pi_scan` fused the cavity recursion
  with the PI law, the no-controller path ran through it with a
  `controller_active=False` flag, and `_circuit_track_cells_kernel`
  unpacked the scan's return as exactly the PI's three state values -- so
  the "any controller may supply a compiled scan" promise of the §2.12
  abstraction was false for a second compiled law.
- **Now three layers.** `envelope_kernel.py` is the cavity only:
  `propagate_envelope_cell` (one cell, both source-split components, the
  composition) and `envelope_open_loop_scan` (no controller). New
  `control_law_kernels.py`: the law-independent measurement
  (`regulation_error`, `delay_line_push`), one function per law
  (`pi_law_step`, `p_law_step`), and one closed-loop scan per law
  (`envelope_pi_scan`, `envelope_p_scan`). The feedback passes a
  controller's state in and its scan's result back without unpacking it.
  `controller_active` and `inactive_controller_scan_state` are gone.
- **The loop skeleton is written twice** (drive selection, sample clock,
  hold): numba cannot take the law as an argument and still cache the
  scan. The cavity physics is single-sourced, and
  `test_both_laws_reduce_to_the_open_loop_cavity_at_zero_gain` pins that
  both scans propagate it exactly.
- **Byte identity preserved.** Every pre-existing kernel-vs-reference test
  passed unchanged after the split (62 in the kernel/controller/
  feed-forward modules), so the PI computes exactly what it did.
- **`GeneratorCurrentPController`**: not a PI subclass, no integral, no
  anti-windup, own delay line (same circular-buffer convention),
  `ValueError` on a negative delay (the PI still `assert`s), own scan.
- **Found, not fixed:** `TestEnvelopeKernelBitIdentity.
  test_saturating_segment_is_not_deferred_to_python` claims both sides
  spell the clamp magnitude as `hypot` through a `complex_magnitude`
  helper. No such helper exists anywhere in the tree; both still use
  `np.abs`, which is why the saturated cases still need `SATURATED_RTOL`.

**Tests.** New `test_generator_current_p_controller.py` (17 tests,
8 subtests); `test_envelope_kernel.py` +2 classes
(`TestProportionalControllerKernel`, `TestCavityModelCarriesNoControlLaw`);
`test_beam_loading_feedforward.py` moved to the new scan API. RED observed
first (all three modules failing at import). Full `tests/unittests`:
**1873 passed / 89 skipped / 426 subtests / 0 failed** (1834 / 89 / 392
before). Feedbacks + cavities + simulation + observables + testing: 876 /
15 / 394. Pre-commit clean on every touched file except `check copyright`
(bare-`python` 9009, §0); the venv check exits 0.

**Outer repo, same change.** `RunConfig.llrf_controller` (`--llrf-controller
pi|p`, default `pi`); `llrf_tuning` derives the P gain on the pure-P
boundary `critical_stability_product(inf, n_delay)` (1.5611 at 81 samples,
15 % more gain than the PI at the same margin) and refuses an explicit
integral time; `LlrfTuning` carries `controller` and `static_loop_gain`
(`|K_p Z|`, 108 on RCS1). `loop_analysis` split the same way:
`SampledCavityModel` (propagator, static impedance, pole counting) under
`CavityLoop` (PI) and the new `ProportionalCavityLoop` (P), whose
static-error law `(V_set - Z I) / (1 + K_p Z)` matches a beam-free tracked
BLonD run to 2.8e-11 relative. A `CavityLoop` with `gain_integral=0` is NOT
a P model: its polynomial keeps the integrator's `(z - 1)` and reports a
spurious pole on the unit circle.

### 2.33 Feedforward is received, not learned: whole-run tables (2026-09-21)

**Why.** A feedforward is a programme computed *before* the cell it acts
on; a loop that learns one is feedback on another axis. The feedback held
such a loop (`beam_loading_feedforward`: record each passage's
beam-sourced ripple, install it as next passage's reference), and only a
reference-side entry point, a one-passage `setpoint_feedforward_coarse_grid`
that the learner re-installed every passage. A shot-to-shot learner or a
model inversion needs neither: it needs a **drive-side** entry and a table
that covers the **whole run**.

**What.**

- New `feedforward_table.FeedforwardTable(values, cells_per_entry,
  first_cell=0)`: complex, piecewise constant, indexed on the feedback's
  free-running cell clock (`_cells_tracked`, the same clock `GainSchedule`
  is read on). Exact zero outside the table -- a feedforward that outlives
  its prediction must stop acting, unlike a gain, which coasts.
- `IQCavityFeedbackCoarseGrid.setpoint_feedforward` [V] replaces
  `setpoint_feedforward_coarse_grid`; `generator_current_feedforward` [A]
  is new. Both constructor arguments and plain attributes, `None` by
  default and bit-neutral.
- The drive term enters both compiled scans as a per-cell array handed to
  the law **as that sample's bias** (`generator_current_bias + ff[cell]`),
  so every law clamps the sum -- and the PI's anti-windup sees it --
  without the law functions knowing the term exists. The Python twins take
  `update_generator_current(..., generator_current_feedforward=0j)` and sum
  in the same order, so kernel and reference stay byte-identical. The
  feedback passes the keyword only when a drive table is attached, so a
  custom law written without it keeps working.
- Both tables are read on controller samples only (the command is formed
  there and held), so one entry per `controller_update_interval` cells
  loses nothing; a finer table carries entries nothing reads.
- `_grid_first_cell` (the clock when index 0 of the standing grid was
  tracked) + `_cell_clock_of()` tie a grid index to the clock; a passage's
  spans are tracked in order from index 0, so one number places the whole
  grid.
- **The read side, public** (added the same day for the outer repo's
  learner, which must not reach into private state): `cell_clock`,
  `coarse_grid_first_cell`, `regulation_error_coarse_grid(
  include_feedforward=True)` -- on a controller sample exactly the error
  the law was handed (pinned against a recording controller), with
  `False` the error against the *setpoint* -- and
  `error_frame_rotation_coarse_grid()`, which carries a kick-frame
  quantity (the reference table) into the actuator frame (everything
  else).
- A drive table without a controller raises `ValueError`: nothing else
  writes the generator grid. Feedforward *without* feedback is a zero-gain
  `GeneratorCurrentPController`, which commands `clamp(I_0 + I_ff)`.
- **Removed:** `beam_loading_feedforward` (argument and attribute),
  `_beam_loading_history`, `_learn_` / `_install_beam_loading_feedforward`,
  `setpoint_feedforward_coarse_grid`, `_kernel_setpoint_feedforward`.
  `test_beam_loading_feedforward.py` stays: it never tested the learner,
  only the reference-side term of the kernel.

**Verified.** RED first (`ModuleNotFoundError`, then the kernel signature).
`tests/unittests/physics/feedbacks`: 705 passed, 8 skipped. New
`test_feedforward_table.py` (23 tests): zero table bit-neutral in both
laws; a uniform drive table is exactly a raised law bias; clamp and
anti-windup act on the sum; entries between samples never reach the
generator; kernel == reference path with both tables, both laws; tables
follow the cell clock across span boundaries that fall off the controller
clock. In a real 3-turn RCS1 run the cell clock came out identical for a
different seed and 0.8 of the intensity (78 473 cells at station 0), which
is what lets an entry mean the same cell from shot to shot -- measured on
that one configuration, not proven in general.

**Flagged, not fixed.** Splitting one segment into several
`_circuit_track_cells` spans is *not* equivalent to tracking it whole: the
step into a span's first cell is taken as a segment-boundary step
(`_rf_centers[start] + preceding residual`). Real spans start on segment
boundaries, so nothing is wrong in a run, but a test that compares a split
against a whole grid will fail for that reason and not for the one it is
looking for.

### 2.34 The phase loop carries a phase programme (2026-09-21)

**Why.** The cavity tables of §2.33 fix the voltage the bunch meets; the
outer repo measured that this does not move RCS1's dipole oscillation. The
programme that can is an RF *phase* offset per passage, and the loop is
already the thing that writes `phi_rf_loop` cell by cell on the feedback's
clock -- so it is the receiving end, exactly as the feedback is for §2.33.

**What.** `StationPhaseLoop(offset_programme=FeedforwardTable | None)`,
also a settable property. Inside `offsets_for_n_coarse_cells` the output of
a controller sample is `-gain * error + programme.value_at(cell).real`,
held to the next sample like the loop's own. `None` is bit-neutral. A
table with an imaginary part raises `ValueError` (a phase is real; halving
it silently would be worse). **With `gain=0` the loop records and the
programme alone acts**: a phase feedforward with the measurement its
author needs (`record.cells / errors / corrections`) thrown in -- which is
how the outer learner uses it. Nothing here computes a programme.

**Verified.** RED first (`TypeError` on the keyword). Six new tests in
`test_station_phase_loop.py` (`TestOffsetProgramme`): off by default,
alone it is the output sample by sample, read on samples and held from a
span that starts off the clock, adds to the loop's own output, attachable
later, imaginary part refused. `tests/unittests/physics/feedbacks`: 711
passed, 8 skipped. In tracking (outer repo) the offset in force at every
kick equals the programme entry to 1e-12, and record-only loops leave the
beam bit-identical to no loops.

### 2.35 Fine-grid seed follows the clocked steps up to the bunch cell (2026-09-27)

> **Superseded in part:** `gap` below no longer exists (§2.40, §2.41); the
> beam current is demodulated at `-phi_rf`.

**What.** `_state_before_forward_span` counter-rotated the seed's carried
beam-sourced envelope by the phase-loop step INTO the first forward cell
only (`_beam_step_rotation_of_cell(forward_start)`), while the fine solve
runs in the frame of the bunch's own cell -- the generator component is
composed with the bunch cell's scalar `_generator_frame_rotation`, the beam
current is demodulated at `-(phi_rf + gap)` with the bunch cell's
`phi_rf_loop` -- and is not source-split, so it applies no further
beam-step rotations. A clocked step (the loop's own output, a `GainSchedule`
step or an `offset_programme` entry) landing at a controller sample strictly
after the first forward cell and at or before the bunch cell therefore left
the carried beam field in the pre-step frame while `phi_rf` carried the
post-step offset: the kick the bunch received moved by
`|V_beam|/|V| * step * cos(theta)` in phase and `|V_beam|/|V| * step *
sin(theta)` in amplitude AT THE WRITE, with no generator current involved --
a frame bookkeeping error, not physics (the coarse grid at the same cell was
right all along). Now `_clock_phase_loop` records the cell whose frame the
readout runs in (`_readout_frame_cell`: the bunch cell with a loop, the first
forward cell without), and `_beam_step_rotation_into_readout_frame(
forward_start)` hands the seed the product of the per-cell beam-step
rotations from the first forward cell up to and including it. It returns
exactly the previous single factor whenever the readout cell IS the first
forward cell (no loop, or a window narrower than a coarse cell), so every
shipped run is bit-identical.

**Reach.** Unreachable in the outer repo's default runs: the profile window
is 8.5 sigma_dt each side = 0.68 / 0.49 / 0.39 / 0.31 coarse cells on
RCS1-RCS4, so the bunch always sits in the first forward cell (bunch offset
0 on all 192 station-0 passages of a 6-turn RCS1 run at gain 0.2).
Reachable with the legacy explicit window (`RunConfig.n_rf_periods_window`
> 1 with the bunch a cell or more in) and in any other use with a wide
profile window and a clocked loop. Measured there before the fix (RCS1,
idealised LLRF, window 20 RF periods, `cut_left` 2 t_rf, bunch 10 cells in,
a 0.5 / 2.0 deg programme step 7 cells after the first forward cell and 3
before the bunch cell): kick phase -0.0255 / -0.106 deg and amplitude
-8.9e-4 / -3.5e-3 at the write (predicted -0.0261 deg / -8.7e-4 from
`|V_beam|/|V| = 0.112` at +117.7 deg from V), the coarse lab-frame phase at
the same cell unchanged to 1e-15. After: +9.3e-14 deg / -8.1e-15, the same
as a control step in the backfill of the same passage.

**Tests.** RED first: `TestClockedPhaseStepInsideTheWindowKeepsTheFieldInPlace`
in `test_pi_feedback_full_tracking.py` -- the undriven cavity of
`TestPhaseStepKeepsTheBeamInducedFieldInPlace` (no bias, no initial voltage,
no controller: the readout is the beam-induced field alone), one section at
constant energy, a window of 3.25 RF periods with the bunch two periods in
so its cell is one after the first forward cell, and a gain-0 loop carrying
a `FeedforwardTable` programme that steps 0.3 rad at exactly that cell on
turn 2. The charge-weighted kick phase `phi_rf + phase_correction` of the
step turn moved 0.239 rad against the unstepped run (1e-9 gate) while the
coarse lab-frame phase at the bunch cell held: 1 failed, 2 passed (the
non-vacuity test pins the geometry, the coarse control passes before and
after); after the fix 3 passed. The harness gained `profile_window_rad`,
`bunch_shift_t_rf`, a `phase_loop["offset_programme"]` entry and
`rec["grid_first_cell"]`, all default-neutral.

**Left as is.** A station WITHOUT a cavity feedback kicks with `phi_rf`
including `phi_rf_loop` and has no readout to cancel it
(`cavities.py` `_track_no_interp`), so a hand-set offset there would still
shift the design kick at the write; `StationPhaseLoop` cannot attach to such
a station and nothing writes `phi_rf_loop` by hand. The fine grid's
generator current keeps the bunch cell's scalar rotation over the whole
window, which is exact in that frame on every window cell (the generator
component is design-anchored), so a step landing AFTER the bunch cell
inside the window needs nothing.

### 2.36 The phase loop has an integral term (2026-09-28)

**Why.** The loop's `-gain * error` damps the synchrotron oscillation
because its kick lands about a quarter period late -- and the same sign is
positive feedback on a *static* error: a static RF phase offset moves the
bunch's fixed point by minus itself, so the loop holds the bunch
`1 / (1 - gain)` times as far off its reference. The outer repo measured
the drag in tracking on RCS4 (+1.0 deg walk under the chain loops) and
RCS3 (gain 0.5: -0.42 deg with no loop, -1.19 deg with it, 2 deg launch,
1.1x klystron budget), and its rigid-bunch model showed that an integral
of the DC error removes it.

**What.** `StationPhaseLoop(integral_gain=0.0, integral_gain_schedule=None)`.
Each `measure()` appends the running sum -- the previous entry plus the
passage's error times the integral gain at its cell
(`integral_gain_at(cell)`, a `GainSchedule` read like `gain_schedule`) --
to the new `StationPhaseLoopRecord.integrals`; `integral` is the newest.
On a controller sample the output is
`-gain * error(entry) + integrals[entry]` for the same entry the
proportional term uses, so the integral obeys the latency and a backfill
span reconstructs it like everything else. **Opposite sign to the
proportional term, per measured passage rather than per second**: both
bunches count alike however uneven the gaps between them at a station
(1.25 / 18.7 us at RCS1's station 0), and a slow integral averages the
oscillation away. `0` (the default) is bit-neutral: nothing is added. A
record shared by several loops sums over all of them, i.e. pools their
integral. Beam-blind and per station like the rest of the loop; the
rigid-bunch model's integrator (outer repo) instead pools the stations and
integrates the fitted DC of each bunch -- same rate, other filter.

**The outer repo sets it as a time constant in synchrotron periods**
(`RunConfig.phase_loop_integral_periods`): a schedule per ramp segment of
`(Q_s / 2) / periods` per measurement, `Q_s` the local unfolded tune,
because the bunch follows a phase step only within about a period and a
time constant in turns is safe on one ring and runs away on another.

**Verified.** RED first (`TypeError` on the keyword, `AttributeError` on
`integrals`). Eight new tests in `test_station_phase_loop.py`
(`TestIntegral`): off by default, each passage adds its error times the
gain, opposite sign to the proportional term, obeys the latency, a
schedule read at the passage, one sum per record entry, and a closed-loop
toy on a bunch that follows the RF (`error = e0 - phi_rf_loop`): the
proportional term alone settles at `e0 / (1 - gain)`, with the integral at
`0`. `test_station_phase_loop.py`, `test_pi_feedback_full_tracking.py`,
`test_feedforward_table.py`: 114 passed. In tracking (outer repo, RCS3/4,
gain 0.5, 2 deg, 1.1x) four periods take -1.188 to +0.056 deg with the
residual 0.008 -> 0.005 deg, against the rigid model's -1.164 -> +0.057;
two periods cost some damping in tracking (0.030) that the model does not
show (0.004).

### 2.37 Directional anti-windup for the PI, opt-in (2026-09-28)

**Why.** The klystron clamp limits the magnitude of the command and leaves
its phase free, but the conditional anti-windup freezes the whole complex
integral on every clamped sample -- the tangential part the actuator can
still follow included. On RCS1 the drive is on the rail ~99 % of the
time, so the PI runs as P plus a frozen offset. The outer repo's
rigid-bunch model had shown that keeping the tangential integral removes
the anti-damping of a weak loop; maintainer request: make it available
here, since it helps RCS1 and harms only in specific cases.

**What.** `GeneratorCurrentPIController(..., anti_windup="conditional")`,
choices in the module constant `ANTI_WINDUP_SCHEMES`, whose order is the
integer code the compiled scan takes (`control_law_kernels.
DIRECTIONAL_ANTI_WINDUP = 1`). Read-only after construction, like
`n_delay`. On a clamped sample `"directional"` keeps the increment
`e_d dt` except its outward part: with `u` the command's unit vector and
`r = Re(e_d dt u*)` it drops `r u` when `K_i r > 0` -- judged by the
integral term's effect, so a negative `K_i` reads the direction right --
and keeps the increment whole otherwise. Unclamped it is the conditional
law bit for bit. `pi_law_step` takes the code; `envelope_pi_scan` has a
trailing `anti_windup=0`, so positional callers are unchanged;
`envelope_scan_state` appends the code after `max_output`. The default is
the freeze: every existing run is bit-identical. The P law has no
integrator and is untouched.

**Verified.** RED first (`TypeError` on the keyword). Seven new tests in
`test_generator_current_controller.py` (`TestDirectionalAntiWindup`):
the default, an unknown scheme refused, a tangential increment kept, an
inward one kept whole, an outward one dropped, outward judged by the sign
of `K_i`, and bit identity with the freeze below the limit. Two in
`test_envelope_kernel.py`: kernel against the Python path to
`SATURATED_RTOL` with the clamp firing (the one-ULP difference of the
clamp's `abs` now also reaches the integral, through the direction the
increment is projected on), and the same case telling the two schemes
apart, so the code demonstrably reaches the kernel. `tests/unittests/
physics/feedbacks` + `test_observables.py`, random order: 810 passed /
8 skipped. Pre-commit clean on every touched file except `check
copyright` (bare `python`, §0; `WinError 3` here, on untouched files
too).

**Tracked in the outer repo** (1.1x klystron, 16 sections, 20 000
macroparticles, no phase loop, 0 deg launch, residual dipole, tracked /
rigid model): RCS1 margin 2 freeze 0.596 / 0.468, margin 8 freeze
1.631 / 1.351, **margin 8 directional 0.264 / 0.189**; RCS2 hurt at either
margin (0.041 -> 0.096 at margin 2); RCS3 a little better (0.048 ->
0.035); RCS4 neutral. A per-ring choice, not a default (outer audit
§8.2). Outer repo, same change: `RunConfig.llrf_anti_windup`
(`--llrf-anti-windup`), refused with the P law, keyed into learnt
feedforward programmes only when not the default; along the chain
`ChainConfig.llrf_anti_windup` and `ChainConfig.llrf_stability_margin`,
per machine.

### 2.38 Klystron bandwidth as a pole in the controllers, opt-in (2026-10-01)

**Why.** The command was applied to the cavity as a zero-order hold on the
controller clock, i.e. by an infinitely fast klystron. On the rail (RCS1-4
at 1.1x, ~99 % of samples) the circular clamp turns the P term's answer to
every bunch passage into a pure phase step of the drive, 41-47 deg on
average and up to 128 deg in ONE 12.35 ns controller sample, exactly
`n_delay` after the bunch, with either anti-windup -- several times what a
klystron with a 1 dB bandwidth of 5 MHz can slew (11 deg per sample at the
band edge). Maintainer question: does the bandwidth matter in the closed
loop?

**What.** `GeneratorCurrentPIController(..., klystron_time_constant=0.0)`
and the same on `GeneratorCurrentPController`; read-only, `0` is no pole.
`klystron_time_constant_from_bandwidth(bandwidth, attenuation_db=1.0)`
converts a quoted full bandwidth about the carrier (one real pole losing
`attenuation_db` at half of it: 5 MHz at 1 dB -> 32.4 ns). The pole sits
AFTER the clamp, so the output stays inside the limit circle and the
anti-windup still acts on the command; the law does not see the klystron
except through the cavity voltage. On every coarse cell -- between
controller samples too -- the output relaxes towards the held command,
`u + (y - u) exp(-dt / tau)` (`control_law_kernels.klystron_cell`, Python
twin `generator_current_controller.klystron_relax`), and drives the next
cell, so the grid carries the klystron's output: the fine grid
interpolates it and `generator_power` reads it. Holding the output over a
cell rather than averaging the exponential lags by half a cell (one RF
period against tau of tens). The held command is law state: both scans
take `klystron_time_constant, klystron_command` as trailing arguments
(defaults `0.0, 0j`, positional callers unchanged) and return the command
last; `envelope_scan_state` appends both, `absorb_envelope_scan_state`
takes the command back (PI 4-tuple, P 3-tuple). The reference path
(`cavity_response`) steps it through `controller.klystron_output`; the base
class has no pole (`klystron_time_constant` property 0.0), so a custom law
is untouched. With tau 0 every arithmetic path is the old one: bit-neutral.

**Verified.** RED first (`ImportError` on the converter). Twelve tests in
`test_klystron_pole.py`: the converter loses exactly the stated dB at the
band edge, 32.39 ns at 5 MHz, refuses a non-positive bandwidth; both laws
default to no pole, refuse a negative one, round-trip the held command
through the scan state; with zero gains the grid is the single-pole step
response cell by cell (both laws, both paths, interval 1 and 4) and the
cavity is the open-loop cavity driven by that grid; kernel against
reference to 1e-12 for PI (free, clamped, both anti-windups) and P (free,
clamped); the held command carries across spans (a scan that forgot it
differs); the output never leaves the clamp; tau 0 is bit-identical to no
argument. Three existing tests updated for the new state layout
(`test_generator_current_p_controller.py` x2,
`test_generator_current_controller.py`) and one for the PI scan's
4-tuple (`test_feedforward_table.py`). `tests/unittests/physics/feedbacks`
serially: 767 passed / 8 skipped. Under `-n 8` three
`test_generator_power_conservation.py` tests report `DumpError: can't
serialize numpy.complex128` -- xdist cannot ship their complex `subTest`
parameters; they pass serially and do not touch the pole. Pre-commit
clean on every touched file except `check copyright` (§0, `WinError 3`,
on untouched files too; the script itself passes under the venv's
interpreter).

**Tracked in the outer repo** (`RunConfig.klystron_bandwidth`,
`--klystron-bandwidth` in MHz, keyed into learnt programmes only when
set; study `feedback_studies/klystron_bandwidth.py`; 1.1x klystron,
default section counts, 20 000 macroparticles, full
ramps, no phase loop, same seed with and without). **5 MHz (1 dB) does
not matter**: on every ring and for conditional margin 2, directional
margin 2 and directional margin 8, the voltage error the bunches meet
moves by +0.1 to +0.4 % of itself, the residual dipole by 0.0 to +1.0 %,
the dipole oscillation by -0.2 to +1.0 %, the centroid by <= 0.01 deg
(RCS1) / 0.0025 deg (RCS2) per turn; what changes is the drive: the
per-passage jump falls from 41-47 deg (max 128) to 12-14 deg per sample
(max 45), spread over ~100 ns. RCS1 bandwidth scan, residual dipole
against no pole (directional margin 2; conditional and margin 8 alike):
10 / 5 / 2 / 1 / 0.5 / 0.25 / 0.1 MHz -> +0.3 / +0.6 / +1.4 / +2.8 /
+5.6 / +13 / +39 % -- it starts to matter once tau is a sizeable part of
the 1 us loop delay. With RCS1's phase-loop gain tables (the chain's
tracked table, the integrator study's and the per-station study's
optima, +-2 deg launches) nothing changes: the station loop's own
reference steps are <= 0.9 deg a passage (chain table) to 2.6 deg
(integral tables) against the beam's 46 deg drive jumps, they add <= 8 %
more drive steps faster than a 5 MHz klystron slews, and 5 MHz moves the
centroid <= 0.007 deg per turn, the loop's correction <= 0.003 deg and
the dipole <= 1.4 %; the rough integral tables are the most sensitive to
a slower klystron (+32-38 % at 0.25 MHz from -2 deg, +17 % without a
loop). Near the stability boundary (RCS1 unclamped,
`llrf="idealised"`): margin 1.02 stays bounded without the pole and runs
away with 5 MHz (277 % error in the last turn), 1.04 stays bounded --
the 2-4 % of gain margin that 32 ns of extra delay predicts
(`critical_stability_product` at 84 against 81 samples: 4 %), against
the factor 2 the shipped tuning keeps. **Caveats.** The pole is linear:
a large phase step on the rail cuts the chord of the limit circle
(|I| down to 0.45 I_max for ~30 ns at 5 MHz), which a saturated tube
would partly compress; no AM/PM conversion. The outer `ShotMetrics.
railed_fraction` counts `|I| >= limit (1 - tol)` and reads ~0 with a pole,
whose output only approaches the limit exponentially.

### 2.39 Commits without an entry of their own, September 2026

- `33a3268c9` (2026-09-14): `GainSchedule` in `station_phase_loop.py`, a
  piecewise-constant gain table read on the feedback's cell clock.
- `4232886bc` (2026-09-14): `cavities.py` renamed to `rf_station.py`, and its
  test module to `test_rf_station.py`.
- `9ff9de6cd`, `1a0d1e74c` (2026-09-25): the per-cell rotations are compiled
  (`envelope_inputs_kernel.unit_phasors`). A segment has two steps, into its
  first cell and one bulk step (`_segment_steps`), so the propagator is
  evaluated twice per segment (`_segment_step_multipliers`). A feedback
  declares `histograms_own_profile`, which exempts its profile from the
  two-beam placement check.
- `01d9305ff` (2026-09-25): `mucol_feedback_history.rst`.

### 2.40 Review fixes and the removal of the frequency offset (2026-12-21/22)

Commits `e4185cf8c` … `f9f77d4ee`; findings, tests and measurements are in the
outer review, §10–§16. What changed in the feedback:

- **`delta_omega_rf` is refused** and all code that tracked it is gone: the
  kick-clock slip gap, the feedback's `delta_omega_rf` / `delta_phi_rf`
  properties, the station's setter guard, and the offset tests. What was the
  carrier slip gap became `_forward_accumulated_phase`, the accumulated phase
  alone (superseded: removed too, §2.41). A same-day attempt to support the
  offset with one resonance was measured and dropped.
- A change of `phi_rf_design` between passages counter-rotates the carried
  beam-sourced component, like a phase-loop step.
- The phase loop measures the centroid of the particles **inside the profile
  window**, as a pickup would, and the bunch cell is the forward cell the
  demodulation bins that centroid into (`_forward_binning`, shared by both).
- A measurement never acts at its own cell, also with `n_delay = 0`. Loops
  sharing a record read only their own feedback's entries by cell; the
  integral is still pooled.
- Every fine bin's charge goes to the coarse cell its own time maps to. This
  moved three trajectory pins by at most 3.4e-4.
- Station: a local wakefield no longer switches the exact kick to the
  interpolated one; the window check runs on passages 1, 2, 4, 8, ….
- `BiGaussian` matches with the direction-signed charge (a counter-rotating
  µ⁻ was placed half an RF period off).

### 2.41 One cavity resonance (2026-12-22)

**What.** The beam-driven part used to ring at the design RF of the station's
last passage, frozen until the next one, the generator-driven part at the
design RF of every segment. Decided 2026-12-22: one resonance, at the
per-segment design RF plus `delta_omega_cavity_resonance`. Removed with the
second history: the accumulated (registration) phase on the segments and the
feedback, the functions that computed and carried it, and the kick-frame
rotation with its kernel argument, which had become exactly one.
`_write_station_readout` takes no phase; `_frame_rotations_of_cell(s)` is now
`_generator_frame_rotation_of_cell` / `_generator_frame_rotations_of_cells`.

`MultiPassResonatorSolver(retune_to_rf=True)` moved to the same history, in
phase and damping: `_walk_design_rf` rebuilds the segments since the last
passage from the ring's elements and the energy programme. Before, both
models froze the frequency, so their agreement could not show the error.

**Evidence.**

| check | before | after |
|---|---|---|
| generator energy balance per passage, 2 and 4 sections on a ramp | 0.10–0.21 J of 9.9 J missing | closes to 2.5e-5 J |
| beam-induced voltage against a lab-frame sum over all deposits | about 2 % | 4e-6 |

Size of the old error on the shipped rings with 32 sections, over the ramp:

| ring | share of the generator energy |
|---|---|
| RCS1 | 1.2 % (phase up to 0.107 rad; beam-induced voltage off by 1.4 % median, 3.9 % worst) |
| RCS2 | 0.07 % |
| RCS3, RCS4 | below 0.01 % |

The effect on emittance growth is far below the seed spread on all four.

**Tests.** `TestGeneratorEnergyBalanceOnAMultiSectionRamp`,
`TestBeamVoltageMatchesLabFrameSum`,
`TestRetunedResonanceFollowsEverySection` (`test_solvers.py`),
`TestNoPhaseBetweenBeamAndGeneratorHistories`.

## 3. Open items / flagged

### 3.1 Counter-rotating / two-beam

- **CR-3 equal-time patch path** (deferred by user, 2026-07-08 — "guard
  suffices"; revisit only if a layout needs a station at a meeting azimuth).
  It would deposit both coincident beam currents into the same forward segment
  and re-advance the envelope from a snapshot. **Kick-ordering fork:**
  - *(b1) symmetric one-passage-delayed corrections* — both beams' kicks lag
    by one passage. Preserves the µ⁺/µ⁻ symmetry exactly; was the review
    agent's recommendation.
  - *(b2) pooled kick* via the `PooledInterpolationKick` pattern — exact, but
    it breaks `element.track` atomicity.
  - *(b3) asymmetric lag* — cheapest, but the first-tracked beam misses the
    other's fresh deposit, about 4.7 % of `V_design` per passage.

  Estimated 250–400 lines in `cavity_feedback.py`, medium risk; the
  single-beam path stays bit-identical if gated on a second passage at the
  frontier.
- **Per-beam live profiles.** Two beams sharing a live profile overwrite each
  other's histogram. `_check_two_beam_profile_placement`
  (`conterrotating_beams.py`) replays the exact interleave and rejects a
  layout in which a consumer would read the other beam's line density; no
  simple placement rule is sufficient, not even *(profile, consumer,
  profile)*. Frozen profiles and feedbacks with `histograms_own_profile = True`
  (the mucol feedback) are exempt. The check treats a `WakeField` with
  `track_profile=True` as a pure reader, so it is conservative there. The
  long-term fix is one profile instance per beam.
- **Untested:** the phase loop with two counter-rotating beams in a tracked
  ring.

### 3.1b Physics and numerics

- **Limitation of the one-resonance model:** an element that changes the
  energy along its length (`DriftSubstepped`) counts as one segment at the
  frequency it ends on, in the feedback's backfill walk and in
  `MultiPassResonatorSolver` alike. The design page ("One cavity
  resonance") and the solver docstring say so.
- **Accepted, no action:** a grid with `n_rf_periods_per_coarse_grid = 0.5`
  can bin the charge half an RF period late, about 1e-6 of the beam-induced
  voltage.
- **Untested:** a feedback on only some harmonics of a station under a ramp;
  pre-fill with `injection_voltage`, the klystron pole and the feedforward
  tables inside a full run; anything on CUDA or MPI at the current tip.

### 3.2 Housekeeping

- **Full Sphinx build with `-W`**: not run since the December edits, and it
  blocks the pipeline. A role on an underscore-leading member never resolves;
  use ``literal`` markup.
- **The mucol suite on CI's GPU runners**: at `f9f77d4ee` it never runs there
  (it is marked `backend_mutation`, which those jobs exclude), so neither does
  `test_backend_equivalence_numba_vs_cuda.py`. An uncommitted `.gitlab-ci.yml`
  change adds a session for it; not yet seen running.
- Observation tests write `last_*.npy` / `last_*.json` into the working
  directory. They are git-ignored; a temporary directory per test is still the
  better fix.
- **Record a deletion only after a grep.** `_phase_offset_frwrd` was noted
  here as deleted three weeks before it was.
  `TestVestigialPhaseOffsetsStayDeleted` now pins the absence, and is the only
  place the name still occurs.

### 3.3 Decided (do not reopen without the maintainer)

- **No RF-frequency offset** in the feedback (2026-12-22), see §0. Phase
  regulation goes through the per-station `phi_rf_loop`.
- **Global beam feedbacks do not couple to the cavity feedback** (2026-08-12):
  `BeamFeedbackBase` and its LHC/PS/PSB/SPS subclasses. The
  `NotImplementedError` of `cavity_sum_phase` is the permanent contract; its
  message says "not supported" and names `StationPhaseLoop`. The ruling does
  not cover a **per-station** loop (2026-09-12): on RCS1 a once-per-turn loop
  is aliased (`Q_s` = 1.25 per turn) and more than a period late, so
  `StationPhaseLoop` samples and acts at the station.
- **`harmonic_index`** (2026-08-12): attaching a feedback SETS it from the
  slot (`_set_feedback_harmonic_index_from_slot`); a fractional value is
  rejected at both entry points (`_coerce_harmonic_index` in `rf_station.py`);
  `np.integer` is accepted.
- **Explicit `voltage_setpoint`** must be real and positive, else
  `ValueError`; rotate the station phase instead.
- **The mixins stay mixins** (2026-08-31). `RFCenterGridMixin` and
  `GeneratorRegulationMixin` are file-level partitions of one class, not
  reusable parts: they read and mutate host state throughout. Every method
  annotates `self` as `IQCavityFeedbackCoarseGrid`, pinned by
  `TestMixinsDeclareTheirHost`. An RF-parameter view mixin was skipped per
  user.
- **Coincident passages in `MultiPassResonatorSolver`** (2026-08-31): with
  `allow_delta_t_zero=True` the first-tracked beam sees half the wake it
  should and the second one and a half times as much. No fix, because the case
  has to be chosen explicitly; the docstring, a construction warning and a
  one-shot runtime warning say the result is wrong.
- **Fixed-frequency precision of `MultiPassResonatorSolver`** (2026-08-31) is
  set by the reference clock, not the solver. `DriftSimple` advances it with
  one `beta` over the whole arc; use `DriftSubstepped`. For the fundamental
  mode use `retune_to_rf=True` instead. `retune_to_rf` and `delta_f` [Hz] are
  independent, neither is inferred from the other. Trap:
  `retune_to_rf=None` is silently `False`. A first source holding several
  resonances is refused when retuning, so fixed modes go into further sources.
- **One cavity resonance** (2026-12-22, §2.41): both envelope parts and the
  retuned `MultiPassResonatorSolver` follow the design RF of every ring
  segment plus the detuning. This replaces the 2026-09-01 decision on which
  carrier the accumulated phase refers to. Lesson kept from that one: check a
  phase on a curved ramp, because a wrong reference can look right on a
  linear one. `test_multiturn_secular_drift_long_horizon` still guards the
  long-term drift between feedback and solver (slope < 0.005 pp/turn,
  endpoint < 0.05 %).
- **MultiPole raises on a missing `R_CR`**, like MultiPass. The guard was
  added on this feature branch in `2235e519c` (2026-07-10) and is on `blonder`
  since blond/BLonD!779; mechanism in
  `CONTEXT_counter_rotating_rcr_guard.md`.
- **RF phase slip: elapsed time, not the design period** (2026-12-23).
  `blonder` adds `2 pi h delta_omega / omega_rf_design` per turn
  (`ff7e30be2`), this branch integrates `delta_omega_rf` over the reference
  time that passed. Both give `blonder`'s PSB reference (13654.946559005346)
  and agree with one station. With several stations on a ramp the design-period
  form drifts from the exact phase: -3.4e-4 rad after 200 turns with 4
  stations at 0.57 -> 0.60 GeV/c, -5.0e-3 rad with 16; the elapsed-time form
  stays at 1e-15.
- **Elements refer weakly to what owns them** (from `blonder`,
  `blond/core/offenders.py`): `_ring`, `_simulation`, `_beam_feedback` and
  `_parent_wakefield` raise `ReferenceError` once the owner is freed. A test
  that builds such a stand-in keeps it alive with `hold_strongly`.

---

## 4. Module layout

`blond/physics/feedbacks/`:

| module | holds |
|---|---|
| `cavity_feedback.py` | `IQCavityFeedbackBase` and `IQCavityFeedbackCoarseGrid(IQCavityFeedbackBase, RFCenterGridMixin, GeneratorRegulationMixin)`. `_track` names the phases of one passage in order: `_refuse_rf_frequency_offset`, `_guard_simultaneous_passage`, `_rebuild_per_turn_grid`, `_clock_phase_loop`, `_update_frame_rotations`, `_replay_backfill_span`, `_track_forward_span`, `_write_station_readout`. `circuit_track` advances the coarse cells (`_circuit_track_cells`, compiled or Python) and, with beam, solves the fine grid (`_resolve_fine_grid_voltage`, seeded from `_state_before_forward_span`). `calculate_rf_beam_current_partial` demodulates. The `phase_loop` attribute holds at most one `StationPhaseLoop` |
| `rf_center_grid.py` | `RFCenterGridMixin`: the forward and backfill reference walks, segment generation and residuals. Its module docstring is the canonical statement of backfill vs reverse (§1.3) |
| `rf_center_segment.py` | `RFCenterSegment`, `PerTurnGridSpan` |
| `cavity_solvers.py` | fine-grid solvers `cavity_response_sparse_matrix` and `cavity_response_sparse_matrix_second_order`; `propagate_beam_free_voltage`; `pretrack_fill_voltage`; the exact coarse step (`coarse_step_exponent`, `exponential_voltage_multiplier`, `exponential_drive_weight`) |
| `envelope_kernel.py` | the compiled cavity alone: `propagate_envelope_cell`, `envelope_open_loop_scan`. No control law |
| `control_law_kernels.py` | the compiled laws: `regulation_error`, `delay_line_push`, `klystron_cell`, `pi_law_step`, `p_law_step`, and the closed-loop scans `envelope_pi_scan`, `envelope_p_scan` |
| `envelope_inputs_kernel.py` | `unit_phasors`, the compiled per-cell frame rotations |
| `generator_current_controller.py` | `GeneratorCurrentController` (ABC with the opt-in compiled-scan hooks), `GeneratorCurrentPIController`, `GeneratorCurrentPController`, `current_limit_from_power`, `klystron_time_constant_from_bandwidth`, `clamp_magnitude`, `ANTI_WINDUP_SCHEMES` |
| `generator_regulation.py` | `GeneratorRegulationMixin`: `pi_setpoint`, `generator_power`, `reflected_current`, `reflected_power`, `_update_generator_current` |
| `feedforward_table.py` | `FeedforwardTable`, used for `setpoint_feedforward`, `generator_current_feedforward` and the phase loop's `offset_programme`; the programmes are computed outside BLonD |
| `station_phase_loop.py` | `StationPhaseLoop(feedback=...)`, `StationPhaseLoopRecord`, `GainSchedule`, `wrap_phase`. **The loop attaches to the cavity feedback, not to the station**: the feedback clocks it and writes its output into the station's `phi_rf_loop` |
| `beam_current.py` | `rf_beam_current`, `low_pass_filter` |
| `beam_feedback.py` | `BeamFeedbackBase`, the global once-per-turn loops (§3.3) |
| `accelerators/{lhc,ps,psb,sps}/beam_feedback.py` | its machine-specific subclasses |
| `base.py` | `FeedbackBaseClass`, `LocalFeedback` (single- and multi-harmonic stations only), `GlobalFeedback` |
| `iq.py` | `cartesian_to_polar`, `polar_to_cartesian` |

Outside the package: `blond/physics/rf_station.py` (the stations,
`attach_cavity_feedback`, `phi_rf_loop`) and
`blond/testing/cavity_feedback.py`
(`DiagnosticIQCavityFeedbackCoarseGrid`, §2.21).

**Tests** (inventory: the test RST):

- `tests/unittests/physics/feedbacks/` — shared machinery, the phase loop, the
  beam feedback base, `test_envelope_inputs_kernel.py` and
  `test_fine_grid_initialization.py`.
- `tests/unittests/physics/feedbacks/accelerators/mucol/` — 23 test modules
  and the harness (`mucol_cav_fdbk.py`, `ramped_ring.py`, `support.py`,
  `stubs.py`, `plotting.py`, `conftest.py`).
- `tests/unittests/physics/feedbacks/accelerators/{lhc,ps,psb,sps}/` — one
  `test_beam_feedback.py` each.
- Elsewhere: `tests/unittests/testing/test_cavity_feedback.py` (diagnostic
  variant), `tests/unittests/physics/test_rf_station.py`,
  `tests/unittests/physics/test_profiles.py` (span guard),
  `tests/unittests/physics/impedances/test_solvers.py` (counter-rotating
  matrix, retuned resonance on a ramp),
  `TestTwoBeamProfilePlacementCheck` in
  `tests/unittests/core/simulation/test_simulation.py`.

---

## 5. Verification status

Runs of 2026-12-23 on the merge of `origin/blonder` (`7ed3ca8d2`), on a machine
without CuPy, `xsuite` and `marimo`:

| scope | result |
|---|---|
| `tests/unittests`, `-m "not mpi"` | 2203 passed, 93 skipped, 1 xfailed; 29 failed, all `interfaces/xsuite`, the same ones as on plain `blonder` here |
| `tests/integration`, `-m "not mpi"` | 50 passed, 37 skipped, 1 xfailed; 25 failed and 14 errors, all for the missing `xsuite` (24) or `marimo` (15) |
| outer `tests/` | 977 passed, 10 failed, 2 skipped; eight are environment and calibration failures, two are limits that depend on the particle sample (below) |
| Sphinx build with `-W` | one warning besides unreachable links, `ScheduledValueType_co`, which plain `blonder` gives too |
| CUDA, MPI | not run |

Tracking is unchanged by the merge: from identical beams, the per-station means
of RCS1 (16 turns), RCS2 (6) and RCS3 (4) are bit-identical and the widths
agree to 2e-12. A beam from `SemiEmpiricMatcher` differs: `blonder` interpolates
the potential well more finely, which moves the bunch length and energy spread
by up to 0.25 % and reshuffles the particles. The two outer tests cross their
limits for that reason.

Counts of earlier states are in the §2 entries.

---

## 6. Commit status

As of 2026-12-23: `0c9cb2a7c` is pushed. The merge of `origin/blonder`
(`7ed3ca8d2`) is on top of it, **local only**. What is left, with the
merge-request plan, is in the outer open-work document.

**For anyone bisecting:** `15315271` holds the first, defective version of the
design-gain ledger (§2.14) and `064305e3` the fixed one. In
`15315271..ed2cddbe`, `phi_s` and the symbolic Hamiltonian are wrong in
layouts with a reframing element.
