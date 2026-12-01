# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

import marimo

__generated_with = "0.25.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Student Tutorial: Longitudinal Beam Dynamics with BLonD

    This tutorial is for students who have seen an introduction to accelerator
    physics, but have not used BLonD before. It explains how BLonD works step by
    step, and at every step it **changes one choice and shows what happens**.
    Each step ends with a check of the simulation against a formula, because
    the most important habit in simulation work is to verify before you trust.

    > **Installing BLonD 3:** `pip install blond` installs **BLonD 2**, whose API
    > is different. Start from the
    > [BLonD 3 Simulation Template](https://gitlab.cern.ch/blond/blond3-simulation-template),
    > or see the [README](https://gitlab.cern.ch/blond/BLonD/-/tree/blonder#installation).

    What you will learn:

    1. How BLonD describes particles and one turn of the machine
    2. Synchrotron oscillations, and how they depend on the RF voltage
    3. What the RF phase does, and what changes at transition
    4. The RF bucket and its separatrix
    5. A whole bunch: matching and filamentation
    6. Good practices for your own simulations

    We use the LHC at injection as the example machine throughout.
    """)
    return


@app.cell
def _():
    from copy import deepcopy

    import numpy as np
    from matplotlib import pyplot as plt

    from blond import (
        Beam,
        BeamObservationOncePerTurn,
        BeamStatisticsOncePerTurn,
        ConstantMagneticCycle,
        DriftSimple,
        Ring,
        Simulation,
        SingleHarmonicRFStation,
        copy_to_cpu,
        momentum_compaction_factor,
        proton,
        setup_backend,
    )
    from blond.testing import pytest_active

    pytest_is_active = pytest_active()
    if not pytest_is_active:  # pragma: no cover
        setup_backend("auto")  # the fastest backend available on this machine
    return (
        Beam,
        BeamObservationOncePerTurn,
        BeamStatisticsOncePerTurn,
        ConstantMagneticCycle,
        DriftSimple,
        Ring,
        Simulation,
        SingleHarmonicRFStation,
        copy_to_cpu,
        deepcopy,
        momentum_compaction_factor,
        np,
        plt,
        proton,
        pytest_is_active,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 1: Particles, the reference, and one turn

    ### How BLonD describes a particle

    BLonD does not track the absolute arrival time and energy of each
    particle. It tracks a **reference**: an imaginary particle whose energy
    follows the energy programme of the machine. Each macroparticle is then
    described by two numbers relative to that reference:

    - `dt`: how much later than the reference it arrives, in seconds
    - `dE`: how much more energy it has than the reference, in eV

    The reference is a coordinate origin, not necessarily a particle that sits
    still in the RF bucket. We will see in Step 3 where the stable point
    actually is.

    ### How BLonD describes one turn

    One turn of the machine is a list of **elements**, executed in order.
    The two elements every simulation needs are:

    - an **RF station**, which changes the energy of each particle depending
      on when it arrives (the *kick*), and
    - a **drift**, the rest of the ring, where a particle with more or less
      energy than the reference arrives later or earlier.

    The `Ring` holds this ordered list of elements. A **magnetic cycle**
    defines the reference energy on every turn. From it, BLonD derives the
    reference velocity, the revolution time, and the RF frequency (via the
    harmonic number). The `Simulation` links all of these together.

    Here are the machine parameters, in SI units and eV:
    """)
    return


@app.cell
def _():
    CIRCUMFERENCE = 26658.883  # [m]
    HARMONIC = 35640  # RF periods per revolution
    TRANSITION_GAMMA = 55.759505
    RF_VOLTAGE = 6e6  # [V]
    TOTAL_ENERGY = 450e9  # [eV]
    return CIRCUMFERENCE, HARMONIC, RF_VOLTAGE, TOTAL_ENERGY, TRANSITION_GAMMA


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Now we create the elements, put them into the ring in the order they are
    executed, and assemble the simulation:
    """)
    return


@app.cell
def _(
    CIRCUMFERENCE,
    ConstantMagneticCycle,
    DriftSimple,
    HARMONIC,
    RF_VOLTAGE,
    Ring,
    Simulation,
    SingleHarmonicRFStation,
    TOTAL_ENERGY,
    TRANSITION_GAMMA,
    momentum_compaction_factor,
    proton,
):
    ring = Ring(circumference=CIRCUMFERENCE)
    rf_station = SingleHarmonicRFStation(
        harmonic=HARMONIC,
        voltage=RF_VOLTAGE,
        phi_rf=0.0,  # sets the design RF phase `phi_rf_design`, see Step 3
    )
    drift = DriftSimple(
        orbit_length=CIRCUMFERENCE,
        momentum_compaction_factor=momentum_compaction_factor(
            transition_gamma=TRANSITION_GAMMA
        ),
    )
    ring.add_elements((rf_station, drift))  # executed in this order

    magnetic_cycle = ConstantMagneticCycle(
        reference_particle=proton,
        value=TOTAL_ENERGY,
        in_unit="total energy",  # the default would be momentum!
    )
    simulation = Simulation(ring=ring, magnetic_cycle=magnetic_cycle)
    simulation.print_one_turn_execution_order()
    return drift, magnetic_cycle, rf_station, simulation


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Next, a beam with a single test particle. We place it by hand at
    `dt = 0.3 ns`, `dE = 50 MeV`, and track it for exactly one turn:
    """)
    return


@app.cell
def _(
    Beam,
    copy_to_cpu,
    magnetic_cycle,
    np,
    proton,
    simulation,
):
    dt_before = 0.3e-9  # [s]
    dE_before = 50e6  # [eV]

    test_beam = Beam(intensity=1, particle_type=proton)
    test_beam.setup_beam(
        dt=np.array([dt_before]),
        dE=np.array([dE_before]),
        # the reference starts with the energy of the magnetic cycle
        reference_total_energy=magnetic_cycle.get_total_energy_init(),
    )
    simulation.run_simulation(
        beams=(test_beam,), n_turns=1, show_progressbar=False
    )
    dt_after_one_turn = float(copy_to_cpu(test_beam.read_partial_dt())[0])
    dE_after_one_turn = float(copy_to_cpu(test_beam.read_partial_dE())[0])
    return (
        dE_after_one_turn,
        dE_before,
        dt_after_one_turn,
        dt_before,
        test_beam,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Check: the kick and the drift

    The RF station gives each particle the energy kick

    $$\Delta E_\mathrm{kick} = q V \sin(\omega_\mathrm{rf}\, dt + \phi_\mathrm{rf}) -
    \Delta E_\mathrm{ref},$$

    where $q$ is the charge in units of $e$ (so $qV$ is in eV), and
    $\Delta E_\mathrm{ref}$ is the energy the reference gains on this turn
    (zero here, as the energy is constant). The drift then changes the
    arrival time by

    $$\Delta t_\mathrm{drift} = T\, \frac{\eta}{\beta^2 E}\, dE,$$

    where $T$ is the time the reference needs for the drift, $\eta$ is the
    phase slip factor, and $\beta$ and $E$ belong to the reference. Because
    the RF station comes first in the ring, the drift uses the energy *after*
    the kick. Let us compute both by hand:
    """)
    return


@app.cell
def _(
    dE_before,
    drift,
    dt_before,
    np,
    proton,
    rf_station,
    test_beam,
):
    reference = test_beam.reference
    eta = drift.eta_0(gamma=reference.gamma)
    drift_time = drift.orbit_length / reference.velocity

    dE_kick_formula = dE_before + proton.charge * rf_station.voltage * np.sin(
        rf_station.omega_rf * dt_before + rf_station.phi_rf
    )
    dt_drift_formula = (
        dt_before
        + drift_time
        * eta
        / (reference.beta**2 * reference.total_energy)
        * dE_kick_formula
    )
    return dE_kick_formula, dt_drift_formula, eta


@app.cell(hide_code=True)
def _(
    dE_after_one_turn,
    dE_kick_formula,
    dt_after_one_turn,
    dt_drift_formula,
    eta,
    mo,
    rf_station,
):
    # "3.173e-04" would render as a product with a variable e in LaTeX
    _eta_mantissa, _eta_exponent = f"{eta:.3e}".split("e")
    mo.md(f"""
    | | BLonD | formula |
    |---|---|---|
    | `dE` after one turn [MeV] | {dE_after_one_turn / 1e6:.6f} | {dE_kick_formula / 1e6:.6f} |
    | `dt` after one turn [ns] | {dt_after_one_turn * 1e9:.6f} | {dt_drift_formula * 1e9:.6f} |

    With $\\eta = {_eta_mantissa} \\times 10^{{{int(_eta_exponent)}}}$ and
    $f_\\mathrm{{rf}} = \\omega_\\mathrm{{rf}} / 2\\pi =
    {rf_station.omega_rf / 2 / 3.141592653589793 / 1e6:.3f}$ MHz.
    That is all BLonD does on every turn: kick, drift, repeat.
    Everything else in this tutorial follows from these two equations.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 2: Synchrotron oscillations

    Repeating kick and drift makes a particle oscillate around a stable point
    in `dt` and `dE`: the **synchrotron oscillation**. The number of
    oscillations per turn is the **synchrotron tune** $Q_s$. For small
    amplitudes in a single-harmonic RF system,

    $$Q_s = \sqrt{\frac{h\, q V\, |\eta \cos\phi_s|}{2\pi \beta^2 E}},$$

    where $\phi_s$ is the RF phase that the synchronous particle (the one at
    the stable point) sees at the RF station.

    To try different settings, we wrap the setup from Step 1 in a function.
    Each call builds a **new** `Simulation`. A simulation is meant to be run
    once; for a different setting, build a new one.
    """)
    return


@app.cell
def _(
    Beam,
    BeamObservationOncePerTurn,
    CIRCUMFERENCE,
    ConstantMagneticCycle,
    DriftSimple,
    HARMONIC,
    RF_VOLTAGE,
    Ring,
    Simulation,
    SingleHarmonicRFStation,
    TOTAL_ENERGY,
    TRANSITION_GAMMA,
    momentum_compaction_factor,
    np,
    proton,
):
    def build_simulation(
        voltage=RF_VOLTAGE, phi_rf_design=0.0, total_energy=TOTAL_ENERGY
    ):
        """
        Build the LHC simulation of Step 1 with the given settings.

        Parameters
        ----------
        voltage
            RF voltage, in [V].
        phi_rf_design
            Design RF phase at ``dt = 0``, in [rad].
        total_energy
            Constant total energy of the reference, in [eV].

        Returns
        -------
        simulation
            A new, not yet run simulation.
        rf_station
            The RF station of the simulation.
        magnetic_cycle
            The magnetic cycle of the simulation.
        """
        _ring = Ring(circumference=CIRCUMFERENCE)
        _rf_station = SingleHarmonicRFStation(
            harmonic=HARMONIC, voltage=voltage, phi_rf=phi_rf_design
        )
        _drift = DriftSimple(
            orbit_length=CIRCUMFERENCE,
            momentum_compaction_factor=momentum_compaction_factor(
                transition_gamma=TRANSITION_GAMMA
            ),
        )
        _ring.add_elements((_rf_station, _drift))
        _magnetic_cycle = ConstantMagneticCycle(
            reference_particle=proton,
            value=total_energy,
            in_unit="total energy",
        )
        _simulation = Simulation(ring=_ring, magnetic_cycle=_magnetic_cycle)
        return _simulation, _rf_station, _magnetic_cycle

    def make_test_beam(magnetic_cycle, dt, dE):
        """
        Create a beam of test particles at the given coordinates.

        Parameters
        ----------
        magnetic_cycle
            Magnetic cycle that sets the initial reference energy.
        dt
            Arrival times relative to the reference, in [s].
        dE
            Energies relative to the reference, in [eV].

        Returns
        -------
        beam
            A beam with one macroparticle per entry of `dt` and `dE`.
        """
        _beam = Beam(intensity=1, particle_type=proton)
        _beam.setup_beam(
            dt=np.asarray(dt, dtype=float),
            dE=np.asarray(dE, dtype=float),
            reference_total_energy=magnetic_cycle.get_total_energy_init(),
        )
        return _beam

    def track(simulation, beam, n_turns):
        """
        Track a beam and record `dt` and `dE` of every particle every turn.

        Parameters
        ----------
        simulation
            A new, not yet run simulation.
        beam
            The beam to track.
        n_turns
            Number of turns to track.

        Returns
        -------
        dts
            Arrival times of shape ``(n_turns, n_particles)``, in [s].
        dEs
            Energies of shape ``(n_turns, n_particles)``, in [eV].
        """
        _observation = BeamObservationOncePerTurn(each_turn_i=1, warn=False)
        simulation.run_simulation(
            beams=(beam,),
            n_turns=n_turns,
            observe=(_observation,),
            show_progressbar=False,
        )
        return _observation.dts, _observation.dEs

    def stable_dt(rf_station, beam, t_rf):
        """
        Arrival time of the stable point, where the RF phase is phi_s.

        Parameters
        ----------
        rf_station
            The single-harmonic RF station.
        beam
            A beam whose reference defines the energy and transition side.
        t_rf
            RF period, in [s].

        Returns
        -------
        dt_s
            Arrival time of the stable point within one RF period, in [s].
        """
        _phi_s = rf_station.calc_phi_s_main_harmonic(beam)
        return ((_phi_s - rf_station.phi_rf) / rf_station.omega_rf) % t_rf

    def measure_tune(dt_history):
        """
        Synchrotron tune from the zero crossings of an oscillation.

        Parameters
        ----------
        dt_history
            Arrival time of one particle on every turn, in [s].

        Returns
        -------
        tune
            Number of oscillations per turn.
        """
        _deviation = dt_history - dt_history.mean()
        _sign_changes = np.nonzero(np.diff(np.signbit(_deviation)))[0]
        _n_half_periods = len(_sign_changes) - 1
        _n_turns = _sign_changes[-1] - _sign_changes[0]
        return _n_half_periods / 2 / _n_turns

    return build_simulation, make_test_beam, measure_tune, stable_dt, track


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We start three particles slightly, moderately and far away from the
    stable point and follow them for 4000 turns. The RF period
    $T_\mathrm{rf} = 2\pi/\omega_\mathrm{rf}$ is the natural unit of `dt`:
    """)
    return


@app.cell
def _(
    build_simulation,
    make_test_beam,
    measure_tune,
    np,
    stable_dt,
    track,
):
    sim_q_s, rf_q_s, cycle_q_s = build_simulation()
    t_rf = 2 * np.pi / rf_q_s.omega_rf
    beam_q_s = make_test_beam(cycle_q_s, dt=[0.0], dE=[0.0])
    dt_s = stable_dt(rf_q_s, beam_q_s, t_rf)

    amplitudes = np.array([0.01, 0.15, 0.3]) * t_rf  # dt offsets
    beam_q_s = make_test_beam(cycle_q_s, dt=dt_s + amplitudes, dE=np.zeros(3))
    Q_s_analytic = rf_q_s.calc_synchrotron_tune_main_harmonic(beam_q_s)
    dts_q_s, dEs_q_s = track(sim_q_s, beam_q_s, n_turns=4000)

    Q_s_measured = measure_tune(dts_q_s[:, 0])
    Q_s_large_amplitude = measure_tune(dts_q_s[:, 2])
    return (
        Q_s_analytic,
        Q_s_large_amplitude,
        Q_s_measured,
        amplitudes,
        dEs_q_s,
        dt_s,
        dts_q_s,
        t_rf,
    )


@app.cell
def _(amplitudes, dEs_q_s, dt_s, dts_q_s, plt, t_rf):
    _fig, (_ax_time, _ax_phase) = plt.subplots(1, 2, figsize=(11, 4))
    for _i, _amplitude in enumerate(amplitudes):
        _label = f"start at dt_s + {_amplitude / t_rf:.2f} T_rf"
        _ax_time.plot((dts_q_s[:, _i] - dt_s) / t_rf, label=_label)
        _ax_phase.plot(dts_q_s[:, _i] * 1e9, dEs_q_s[:, _i] / 1e6)
    _ax_time.set_xlim(0, 1000)
    _ax_time.set_xlabel("Turn")
    _ax_time.set_ylabel("dt - dt_s [T_rf]")
    _ax_time.legend()
    _ax_phase.set_xlabel("dt [ns]")
    _ax_phase.set_ylabel("dE [MeV]")
    _ax_phase.set_title("Longitudinal phase space")
    plt.tight_layout()
    plt.gca()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Change it and see:** what happens with twice the voltage? The formula
    says $Q_s \propto \sqrt{V}$:
    """)
    return


@app.cell
def _(
    Q_s_measured,
    RF_VOLTAGE,
    build_simulation,
    make_test_beam,
    measure_tune,
    stable_dt,
    t_rf,
    track,
):
    _simulation, _rf_station, _cycle = build_simulation(voltage=2 * RF_VOLTAGE)
    _dt_s = stable_dt(_rf_station, make_test_beam(_cycle, [0.0], [0.0]), t_rf)
    _beam = make_test_beam(_cycle, dt=[_dt_s + 0.01 * t_rf], dE=[0.0])
    _dts, _ = track(_simulation, _beam, n_turns=4000)
    Q_s_double_voltage = measure_tune(_dts[:, 0])
    Q_s_ratio_double_voltage = Q_s_double_voltage / Q_s_measured
    return Q_s_double_voltage, Q_s_ratio_double_voltage


@app.cell(hide_code=True)
def _(
    Q_s_analytic,
    Q_s_double_voltage,
    Q_s_large_amplitude,
    Q_s_measured,
    Q_s_ratio_double_voltage,
    mo,
):
    mo.md(f"""
    ### Check: the synchrotron tune

    | | Q_s |
    |---|---|
    | formula, small amplitude | {Q_s_analytic:.5f} |
    | BLonD, small amplitude | {Q_s_measured:.5f} |
    | BLonD, large amplitude (0.3 T_rf) | {Q_s_large_amplitude:.5f} |
    | BLonD, twice the voltage | {Q_s_double_voltage:.5f} (ratio {Q_s_ratio_double_voltage:.4f}, √2 = 1.4142) |

    The formula holds for small amplitudes only. Particles with a larger
    amplitude oscillate more slowly, because the RF voltage is a sine and not
    a straight line. This amplitude dependence will matter in Step 5.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 3: What the RF phase does, and what changes at transition

    ### Three phases that are easy to mix up

    - `phi_rf_design` is the RF phase **you choose**. It is the phase of the
      RF wave at `dt = 0`, the arrival time of the reference. The constructor
      argument `phi_rf=` of `SingleHarmonicRFStation` sets this value.
    - `phi_rf` is the phase the RF station **actually uses**:
      `phi_rf_design` plus any correction from a feedback. Without feedbacks,
      as in this tutorial, both are equal.
    - $\phi_s$, the **synchronous phase**, is the RF phase at which a
      particle with `dE = 0` gains exactly the energy the reference gains.
      You do not set it: BLonD computes it from the energy the RF must
      provide each turn and from which side of transition the beam is on.
      $\phi_s$ is a **single-harmonic** concept, as the next section
      explains.

    ### Fixed points: where the RF matches the magnets

    The magnetic cycle fixes the reference energy on every turn, so the
    magnets set an energy gain per turn $\Delta E_\mathrm{ref}$. A particle
    with `dE = 0` keeps `dE = 0` only if the RF gives it exactly this
    energy. It then also keeps its `dt`, because the drift only shifts
    particles with `dE ≠ 0`. Such a point in phase space is a
    **fixed point**:

    $$q V(dt_\mathrm{fp}) = \Delta E_\mathrm{ref},
    \qquad dE_\mathrm{fp} = 0,$$

    where $V(dt)$ is the **total** RF voltage, the sum over all harmonics.
    To find all fixed points, draw $qV(dt)$ over one RF period together with
    the horizontal line $\Delta E_\mathrm{ref}$; every intersection is one.
    If the line lies above the maximum of $qV$, there is no fixed point: the
    RF cannot keep up with the magnets and no particle is accelerated.

    Whether a fixed point is **stable** depends on the slope of the voltage
    there. Close to the fixed point, the kick and the drift from Step 1
    become

    $$\Delta(dE) \approx q V'(dt_\mathrm{fp})\,(dt - dt_\mathrm{fp}),
    \qquad
    \Delta(dt) = T\, \frac{\eta}{\beta^2 E}\, dE.$$

    A particle that arrives late must lose energy above transition
    ($\eta > 0$) to arrive earlier on the next turns, and gain energy below
    transition ($\eta < 0$). So a fixed point is stable if
    $\eta\, V'(dt_\mathrm{fp}) < 0$, and unstable otherwise. Particles
    oscillate around the stable fixed points; the separatrices that bound
    the buckets run through the unstable ones.

    With one harmonic, $qV = qV_0 \sin(\omega_\mathrm{rf}\, dt +
    \phi_\mathrm{rf})$ crosses the line twice per RF period: one stable and
    one unstable fixed point. The stable one is at the synchronous phase,
    $\sin\phi_s = \Delta E_\mathrm{ref} / (qV_0)$, on the falling slope
    above transition and on the rising slope below. With more harmonics,
    there can be **several** stable fixed points per period, and none of
    them needs to be at $\phi_s$. Let us draw an illustrative energy gain
    of 1 MeV per turn for one harmonic, and for the same harmonic plus a
    second harmonic ($2h$) of equal voltage:
    """)
    return


@app.cell
def _(RF_VOLTAGE, eta, np, plt, proton, rf_station):
    def find_fixed_points(dt, energy_kick, energy_gain_per_turn, eta):
        """
        Arrival times where the RF gives the reference's energy gain.

        Parameters
        ----------
        dt
            Increasing arrival times, in [s].
        energy_kick
            RF energy kick q V(dt) at these arrival times, in [eV].
        energy_gain_per_turn
            Energy the reference gains per turn, set by the magnets,
            in [eV].
        eta
            Phase slip factor; its sign decides which fixed points are
            stable.

        Returns
        -------
        stable
            Arrival times of the stable fixed points, in [s].
        unstable
            Arrival times of the unstable fixed points, in [s].
        """
        _net_kick = energy_kick - energy_gain_per_turn
        _left = np.nonzero(np.sign(_net_kick[:-1]) != np.sign(_net_kick[1:]))[
            0
        ]
        _right = _left + 1
        _slope = (_net_kick[_right] - _net_kick[_left]) / (
            dt[_right] - dt[_left]
        )
        _dt_crossing = dt[_left] - _net_kick[_left] / _slope
        _is_stable = eta * _slope < 0
        return _dt_crossing[_is_stable], _dt_crossing[~_is_stable]

    energy_gain_per_turn = 1e6  # [eV], illustrative
    _omega_rf = rf_station.omega_rf
    dt_one_rf_period = np.linspace(0, 2 * np.pi / _omega_rf, 2001)
    energy_kick_single_harmonic = (
        proton.charge
        * RF_VOLTAGE
        * np.sin(_omega_rf * dt_one_rf_period + rf_station.phi_rf)
    )
    energy_kick_double_harmonic = energy_kick_single_harmonic + (
        proton.charge
        * RF_VOLTAGE
        * np.sin(2 * _omega_rf * dt_one_rf_period + np.pi)
    )
    fixed_points_single_harmonic = find_fixed_points(
        dt_one_rf_period,
        energy_kick_single_harmonic,
        energy_gain_per_turn,
        eta,
    )
    fixed_points_double_harmonic = find_fixed_points(
        dt_one_rf_period,
        energy_kick_double_harmonic,
        energy_gain_per_turn,
        eta,
    )

    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for _ax, _title, _energy_kick, (_stable, _unstable) in (
        (
            _axes[0],
            "one harmonic",
            energy_kick_single_harmonic,
            fixed_points_single_harmonic,
        ),
        (
            _axes[1],
            "two harmonics ($h$ and $2h$)",
            energy_kick_double_harmonic,
            fixed_points_double_harmonic,
        ),
    ):
        _ax.plot(dt_one_rf_period * 1e9, _energy_kick / 1e6, label="$qV(dt)$")
        _ax.axhline(
            energy_gain_per_turn / 1e6,
            color="gray",
            linestyle="--",
            label=r"$\Delta E_\mathrm{ref}$ from the magnets",
        )
        _ax.plot(
            _stable * 1e9,
            np.full(len(_stable), energy_gain_per_turn / 1e6),
            "o",
            color="tab:green",
            label="stable fixed point",
        )
        _ax.plot(
            _unstable * 1e9,
            np.full(len(_unstable), energy_gain_per_turn / 1e6),
            "x",
            color="tab:red",
            markersize=9,
            markeredgewidth=2,
            label="unstable fixed point",
        )
        _ax.set_title(f"{_title}, above transition")
        _ax.set_xlabel("dt [ns]")
    _axes[0].set_ylabel("energy kick per turn [MeV]")
    _axes[1].legend(loc="lower left", fontsize="small")
    plt.tight_layout()
    plt.gca()
    return (
        dt_one_rf_period,
        energy_gain_per_turn,
        energy_kick_double_harmonic,
        find_fixed_points,
        fixed_points_double_harmonic,
        fixed_points_single_harmonic,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The second harmonic turns one bucket per RF period into two, each with
    its own stable fixed point. A single number $\phi_s$ cannot describe
    this. The same happens during RF manipulations such as bunch splitting,
    where the voltages of several harmonics change over many turns: fixed
    points appear and disappear in pairs, one stable and one unstable, when
    the line touches a maximum or minimum of $qV$. So for more than one
    harmonic, speak of the **stable fixed points**, not of $\phi_s$.
    (`calc_phi_s_main_harmonic` exists, but it only uses the main harmonic
    and ignores the others.)

    ### Where the bucket sits

    For the single-harmonic station of this tutorial, the stable fixed point
    is where the RF phase equals $\phi_s$:

    $$\omega_\mathrm{rf}\, dt_s + \phi_\mathrm{rf} = \phi_s
    \quad\Rightarrow\quad
    dt_s = \frac{\phi_s - \phi_\mathrm{rf}}{\omega_\mathrm{rf}}.$$

    So changing `phi_rf_design` does not change the physics of the bucket: it
    **moves** the bucket in `dt`. Let us check by measuring where a
    small-amplitude particle oscillates around:
    """)
    return


@app.cell
def _(build_simulation, make_test_beam, np, stable_dt, t_rf, track):
    def measure_bucket_centre(simulation, rf_station, magnetic_cycle):
        """
        Expected stable point, and the measured centre of oscillation.

        Parameters
        ----------
        simulation
            A new, not yet run simulation.
        rf_station
            The RF station of `simulation`.
        magnetic_cycle
            The magnetic cycle of `simulation`.

        Returns
        -------
        measured
            Mean arrival time of a small-amplitude particle, in [s].
        expected
            Arrival time of the stable point from phi_s, in [s].
        """
        _beam = make_test_beam(magnetic_cycle, [0.0], [0.0])
        _expected = stable_dt(rf_station, _beam, t_rf)
        _beam = make_test_beam(
            magnetic_cycle, [_expected + 0.01 * t_rf], [0.0]
        )
        _dts, _ = track(simulation, _beam, n_turns=2000)
        return float(_dts[:, 0].mean()), float(_expected)

    bucket_centres = []
    phi_rf_designs = (0.0, np.pi / 2, -np.pi / 2)
    for _phi_rf_design in phi_rf_designs:
        _simulation, _rf_station, _cycle = build_simulation(
            phi_rf_design=_phi_rf_design
        )
        bucket_centres.append(
            measure_bucket_centre(_simulation, _rf_station, _cycle)
        )
    return bucket_centres, measure_bucket_centre, phi_rf_designs


@app.cell(hide_code=True)
def _(bucket_centres, mo, phi_rf_designs, t_rf):
    _rows = "\n".join(
        f"| {_phi:+.3f} | {_expected / t_rf:.3f} | {_measured / t_rf:.3f} |"
        for _phi, (_measured, _expected) in zip(phi_rf_designs, bucket_centres)
    )
    mo.md(f"""
    | `phi_rf_design` [rad] | expected $dt_s$ [T_rf] | measured centre [T_rf] |
    |---|---|---|
    {_rows}

    The reference at `dt = 0` is therefore usually **not** the synchronous
    particle: where the bucket sits depends on your choice of `phi_rf_design`.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Transition

    The phase slip factor $\eta = 1/\gamma_t^2 - 1/\gamma^2$ changes sign at
    the transition energy $\gamma = \gamma_t$. Below transition ($\eta < 0$),
    a particle with more energy goes around faster and arrives earlier; above
    transition ($\eta > 0$), it arrives later, because its longer orbit
    outweighs its higher speed. The stability condition
    $\eta\, V'(dt_\mathrm{fp}) < 0$ from above therefore flips: **at
    transition, the stable and unstable fixed points exchange roles.** The
    intersections in the figure stay where they are, but every green dot
    becomes a red cross and vice versa. A beam that crosses transition must
    have its RF phase moved quickly (a *phase jump*) onto the opposite slope,
    or it ends up sitting at unstable fixed points. For a single harmonic
    without acceleration, the stable fixed point is at $\phi_s = 0$ below
    transition and at $\phi_s = \pi$ above it.

    **Change it and see:** the LHC at a total energy of 40 GeV
    ($\gamma \approx 43 < \gamma_t \approx 56$) is below transition.
    With `phi_rf_design = 0`, the bucket would then be centred at `dt = 0`.
    This is why simulations below transition often use
    `phi_rf_design = π`, which keeps the bucket in the middle of the RF
    period:
    """)
    return


@app.cell
def _(
    bucket_centres,
    build_simulation,
    make_test_beam,
    measure_bucket_centre,
    np,
):
    _simulation, _rf_station, _cycle = build_simulation(total_energy=450e9)
    phi_s_above_transition = float(
        _rf_station.calc_phi_s_main_harmonic(
            make_test_beam(_cycle, [0.0], [0.0])
        )
    )

    _simulation, _rf_station, _cycle = build_simulation(
        phi_rf_design=np.pi, total_energy=40e9
    )
    phi_s_below_transition = float(
        _rf_station.calc_phi_s_main_harmonic(
            make_test_beam(_cycle, [0.0], [0.0])
        )
    )
    bucket_centre_below_transition = measure_bucket_centre(
        _simulation, _rf_station, _cycle
    )
    bucket_centres.append(bucket_centre_below_transition)
    return (
        bucket_centre_below_transition,
        phi_s_above_transition,
        phi_s_below_transition,
    )


@app.cell(hide_code=True)
def _(
    bucket_centre_below_transition,
    mo,
    phi_s_above_transition,
    phi_s_below_transition,
    t_rf,
):
    _measured, _expected = bucket_centre_below_transition
    mo.md(f"""
    | | $\\phi_s$ [rad] | `phi_rf_design` [rad] | bucket centre [T_rf] |
    |---|---|---|---|
    | 450 GeV, above transition | {phi_s_above_transition:.3f} | 0 | 0.500 (see above) |
    | 40 GeV, below transition | {phi_s_below_transition:.3f} | π | {_measured / t_rf:.3f} (expected {_expected / t_rf:.3f}) |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 4: The RF bucket

    Only particles close enough to the stable point oscillate around it. The
    boundary of this stable region is the **separatrix**, and the region
    inside is the **RF bucket**. Without acceleration, the bucket's half
    height in energy is

    $$\Delta E_\mathrm{max} = \sqrt{\frac{2\, q V\, \beta^2 E}{\pi h |\eta|}}.$$

    We start test particles at the stable point with increasing energy
    offsets: some inside the bucket, one just outside. BLonD can draw the
    separatrix for us with `Simulation.plot_separatrix`:
    """)
    return


@app.cell
def _(
    HARMONIC,
    RF_VOLTAGE,
    build_simulation,
    eta,
    make_test_beam,
    np,
    proton,
    stable_dt,
    t_rf,
    track,
):
    sim_bucket, rf_bucket, cycle_bucket = build_simulation()
    beam_bucket = make_test_beam(cycle_bucket, [0.0], [0.0])
    _reference = beam_bucket.reference
    bucket_half_height = np.sqrt(
        2
        * proton.charge
        * RF_VOLTAGE
        * _reference.beta**2
        * _reference.total_energy
        / (np.pi * HARMONIC * abs(eta))
    )
    dt_s_bucket = stable_dt(rf_bucket, beam_bucket, t_rf)

    bucket_fractions = np.array([0.2, 0.5, 0.8, 0.95, 1.05])
    beam_bucket = make_test_beam(
        cycle_bucket,
        dt=np.full(len(bucket_fractions), dt_s_bucket),
        dE=bucket_fractions * bucket_half_height,
    )
    dts_bucket, dEs_bucket = track(sim_bucket, beam_bucket, n_turns=2000)

    _dt_ranges = dts_bucket.max(axis=0) - dts_bucket.min(axis=0)
    inside_bucket_stays = bool(np.all(_dt_ranges[:-1] < t_rf))
    outside_bucket_escapes = bool(_dt_ranges[-1] > t_rf)
    return (
        beam_bucket,
        bucket_fractions,
        bucket_half_height,
        dEs_bucket,
        dts_bucket,
        inside_bucket_stays,
        outside_bucket_escapes,
        sim_bucket,
    )


@app.cell
def _(
    beam_bucket,
    bucket_fractions,
    bucket_half_height,
    dEs_bucket,
    dts_bucket,
    np,
    plt,
    sim_bucket,
    t_rf,
):
    plt.figure(figsize=(8, 4.5))
    for _i, _fraction in enumerate(bucket_fractions):
        plt.plot(
            dts_bucket[:, _i] * 1e9,
            dEs_bucket[:, _i] / 1e6,
            ".",
            markersize=1,
            label=f"start at {_fraction:.2f} x bucket half height",
        )
    _separatrix_dt = np.linspace(-0.5 * t_rf, 1.5 * t_rf, 1000)
    _lines = sim_bucket.plot_separatrix(
        beam=beam_bucket, dt=_separatrix_dt, color="k"
    )
    for _line in _lines:  # plot_separatrix draws in [s] and [eV]
        _line.set_xdata(np.asarray(_line.get_xdata()) * 1e9)
        _line.set_ydata(np.asarray(_line.get_ydata()) / 1e6)
    plt.axhline(bucket_half_height / 1e6, color="gray", linestyle="--")
    plt.xlim(-0.5 * t_rf * 1e9, 1.5 * t_rf * 1e9)
    plt.ylim(-1.3 * bucket_half_height / 1e6, 1.3 * bucket_half_height / 1e6)
    plt.xlabel("dt [ns]")
    plt.ylabel("dE [MeV]")
    plt.legend(loc="lower right", fontsize="small", markerscale=10)
    plt.gca()
    return


@app.cell(hide_code=True)
def _(bucket_half_height, inside_bucket_stays, mo, outside_bucket_escapes):
    mo.md(f"""
    ### Check: the bucket height

    The formula gives a bucket half height of
    {bucket_half_height / 1e6:.1f} MeV (dashed line).

    - Particles started inside stay within one RF period: **{inside_bucket_stays}**
    - The particle started at 1.05 times the half height escapes and drifts
      along `dt` from bucket to bucket: **{outside_bucket_escapes}**

    Particles outside the bucket are not lost immediately in BLonD; they
    simply drift away in `dt`. In a real machine they would eventually hit
    the aperture.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 5: A whole bunch, matching and filamentation

    A real bunch has many particles with different amplitudes. Because of the
    amplitude dependence of $Q_s$ from Step 2, they do not oscillate in step.

    ### Matching a bunch to the bucket

    A bunch is **matched** when its shape stays the same while the particles
    rotate in phase space. For a small bunch at the stable point, the two
    equations from Steps 1 and 2 tell us how: a particle oscillating with
    `dt` amplitude $a$ changes its `dt` by $T \eta\, dE / (\beta^2 E)$ per
    turn and completes $Q_s$ oscillations per turn, so its `dE` amplitude is
    $a \cdot 2\pi Q_s \beta^2 E / (T |\eta|)$. A Gaussian bunch is therefore
    matched when

    $$\sigma_{E} = \sigma_{t}\, \frac{2\pi Q_s\, \beta^2 E}{T\, |\eta|}.$$

    `Beam.simple_gaussian` creates a beam with Gaussian `dt` and `dE`
    distributions of the given widths and offsets. We centre it on the stable
    point $dt_s$ from Step 2.

    **Change it and see:** besides the matched bunch, we create

    - a bunch **shifted by 0.3 ns**, so it no longer sits at the centre of the
      bucket. The whole bunch oscillates, the particles drift out of phase,
      and the bunch smears out over a larger area. This is **filamentation**,
      and it increases the emittance (the phase-space area the bunch
      occupies) permanently.
    - a bunch that is **twice as long**. Its Gaussian tails reach beyond the
      separatrix.

    `BeamStatisticsOncePerTurn` records the bunch position and length on
    every turn:
    """)
    return


@app.cell
def _(
    Beam,
    BeamStatisticsOncePerTurn,
    Q_s_analytic,
    build_simulation,
    copy_to_cpu,
    deepcopy,
    drift,
    dt_s,
    eta,
    np,
    proton,
    pytest_is_active,
    t_rf,
    test_beam,
):
    n_macroparticles = 20_000 if pytest_is_active else 200_000
    n_turns_bunch = 3000

    _reference = test_beam.reference
    _drift_time = drift.orbit_length / _reference.velocity

    def matched_energy_spread(sigma_dt):
        """
        Energy spread of a small Gaussian bunch matched to the bucket.

        Parameters
        ----------
        sigma_dt
            RMS bunch length, in [s].

        Returns
        -------
        sigma_dE
            Matched rms energy spread, in [eV].
        """
        return (
            sigma_dt
            * 2
            * np.pi
            * Q_s_analytic
            * _reference.beta**2
            * _reference.total_energy
            / (_drift_time * abs(eta))
        )

    def run_bunch(sigma_dt, dt_offset):
        """
        Track a matched Gaussian bunch, shifted in `dt` by `dt_offset`.

        Parameters
        ----------
        sigma_dt
            RMS bunch length, in [s].
        dt_offset
            Shift of the bunch away from the stable point, in [s].

        Returns
        -------
        beam_before
            Copy of the beam before tracking.
        beam_after
            The beam after tracking.
        statistics
            Bunch position and length on every turn.
        emittance_growth
            RMS emittance after tracking divided by the one before.
        n_escaped
            Number of macroparticles that left the bucket.
        """
        _simulation, _, _cycle = build_simulation()
        _beam = Beam.simple_gaussian(
            n_macroparticles=n_macroparticles,
            intensity=1e11,
            particle_type=proton,
            dt_scale=sigma_dt,
            dE_scale=matched_energy_spread(sigma_dt),
            dt_offset=dt_s + dt_offset,
            seed=1,  # reproducible random numbers
            reference_total_energy=_cycle.get_total_energy_init(),
        )
        _beam_before = deepcopy(_beam)
        _statistics = BeamStatisticsOncePerTurn(each_turn_i=1)
        _simulation.run_simulation(
            beams=(_beam,),
            n_turns=n_turns_bunch,
            observe=(_statistics,),
            show_progressbar=False,
        )
        _emittance_growth = float(
            _beam.rms_emittance / _beam_before.rms_emittance
        )
        # particles more than half an RF period away left the bucket
        _distance = np.abs(copy_to_cpu(_beam.read_partial_dt()) - dt_s)
        _n_escaped = int(np.sum(_distance > t_rf / 2))
        return _beam_before, _beam, _statistics, _emittance_growth, _n_escaped

    (
        _,
        _,
        statistics_centred,
        emittance_growth_centred_bunch,
        _n_escaped_centred,
    ) = run_bunch(sigma_dt=0.1e-9, dt_offset=0.0)
    (
        beam_offset_before,
        beam_offset_after,
        statistics_offset,
        emittance_growth_offset_bunch,
        _n_escaped_offset,
    ) = run_bunch(sigma_dt=0.1e-9, dt_offset=0.3e-9)
    (
        _,
        _,
        statistics_long,
        emittance_growth_long_bunch,
        _n_escaped_long,
    ) = run_bunch(sigma_dt=0.2e-9, dt_offset=0.0)

    n_escaped = {
        "centred": _n_escaped_centred,
        "offset": _n_escaped_offset,
        "long": _n_escaped_long,
    }
    return (
        beam_offset_after,
        beam_offset_before,
        emittance_growth_centred_bunch,
        emittance_growth_long_bunch,
        emittance_growth_offset_bunch,
        n_escaped,
        n_macroparticles,
        n_turns_bunch,
        statistics_centred,
        statistics_long,
        statistics_offset,
    )


@app.cell
def _(
    beam_offset_after,
    beam_offset_before,
    plt,
    statistics_centred,
    statistics_long,
    statistics_offset,
):
    _fig, _axes = plt.subplots(2, 2, figsize=(11, 7))
    _axes[0, 0].plot(
        statistics_centred.bunch_position * 1e9, label="matched, centred"
    )
    _axes[0, 0].plot(
        statistics_offset.bunch_position * 1e9, label="shifted by 0.3 ns"
    )
    _axes[0, 0].set_ylabel("bunch position [ns]")
    _axes[0, 0].plot(
        statistics_long.bunch_position * 1e9, label="twice as long"
    )
    _axes[0, 1].plot(statistics_centred.bunch_length * 1e9)
    _axes[0, 1].plot(statistics_offset.bunch_length * 1e9)
    _axes[0, 1].plot(statistics_long.bunch_length * 1e9)
    _axes[0, 1].set_ylabel("rms bunch length [ns]")
    for _ax in _axes[0]:
        _ax.set_xlabel("Turn")
    _axes[0, 0].legend()

    plt.sca(_axes[1, 0])
    beam_offset_before.plot_hist2d(bins=128)
    _axes[1, 0].set_title("shifted bunch, before")
    plt.sca(_axes[1, 1])
    beam_offset_after.plot_hist2d(bins=128)
    _axes[1, 1].set_title("shifted bunch, after filamentation")
    plt.tight_layout()
    plt.gca()
    return


@app.cell(hide_code=True)
def _(
    emittance_growth_centred_bunch,
    emittance_growth_long_bunch,
    emittance_growth_offset_bunch,
    mo,
    n_escaped,
    n_macroparticles,
    n_turns_bunch,
):
    mo.md(f"""
    ### Check: the emittance after {n_turns_bunch} turns

    | | rms emittance after / before | particles out of the bucket |
    |---|---|---|
    | matched, centred, σ_t = 0.1 ns | {emittance_growth_centred_bunch:.3f} | {n_escaped["centred"]} |
    | shifted by 0.3 ns | {emittance_growth_offset_bunch:.3f} | {n_escaped["offset"]} |
    | matched, centred, σ_t = 0.2 ns | {emittance_growth_long_bunch:.3f} | {n_escaped["long"]} of {n_macroparticles} |

    - The **matched** bunch keeps its emittance.
    - The **shifted** bunch's oscillation dies away in the bunch position, but
      not because the particles stopped moving: they lost their common phase,
      and the bunch now fills a larger area of the bucket. In a real machine,
      this is why injection errors cost beam quality.
    - The **long** bunch is matched too, but a tiny fraction of its particles
      started outside the separatrix. They drift away without limit (Step 4)
      and alone inflate the rms bunch length and emittance. **rms quantities
      are dominated by outliers**: before you interpret them, check that the
      bunch fits into the bucket and count the particles that left it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 6: Good practices for your own simulations

    - **Start from the
      [BLonD 3 Simulation Template](https://gitlab.cern.ch/blond/blond3-simulation-template).**
      It sets up the installation, a study layout with tests, and (at CERN)
      running on LXPlus/HTCondor.
    - **Use SI units and eV everywhere**: volts, seconds, metres, radians,
      eV and eV/c. Say which quantity you mean when BLonD offers a choice:
      `ConstantMagneticCycle(value=450e9)` means a *momentum* of
      450 GeV/c unless you pass `in_unit="total energy"`.
    - **Verify before you trust.** Every step of this tutorial compared the
      simulation with a formula. Do the same when you add something new:
      start from a case you can check, then add one effect at a time.
    - **Check your initial conditions.** Plot the beam before you run, with
      the separatrix (Step 4), and check that it sits where you expect.
    - **Build a new `Simulation` for every run** (Step 2), instead of
      calling `run_simulation` twice on the same one.
    - **Fix random seeds** (`seed=` in `Beam.simple_gaussian`), so a result
      can be reproduced.
    - **Count what leaves the bucket** before you trust rms values (Step 5).
    - **Check convergence.** Results must not change when you increase
      `n_macroparticles` or the number of profile bins. If they do, the
      result is numerical noise.
    - **Choose a backend.** `setup_backend("auto")` (as at the top of this
      notebook) picks the fastest one available. The pure-Python backend is
      the readable reference, but slow for many particles.
    - **Mind the GPU.** On a GPU backend, beam arrays live on the device.
      Use `copy_to_cpu(...)` before handing them to NumPy or matplotlib.
    - **Use speaking names** like `rf_voltage` or `n_macroparticles` instead
      of `v` or `n`, and keep parameters at the top of the script.

    ## Where to go next

    - The [Getting Started](https://blond-code.docs.cern.ch/) guide tours the
      rest of the API: energy ramps, wakefields, beam profiles and all
      observations.
    - `blond/examples/scripts/` has an `EX_*` script for most use cases,
      starting with the smallest complete one,
      `EX_01_Minimum_working_example.py`.
    - The repository ships the `blond-assistant` skill in `.agents/skills/`,
      which helps AI coding assistants write and debug BLonD simulations.
    """)
    return


if __name__ == "__main__":
    app.run()
