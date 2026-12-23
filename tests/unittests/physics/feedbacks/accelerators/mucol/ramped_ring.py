"""
A ramped muon ring with cavity feedbacks, and its independent design clock.

Shared by the tests that check the cavity feedback on a multi-section ramp
against physics computed outside it: the energy balance of the generator and
the lab-frame sum of the beam-induced voltage.

The ring is ``n_sections`` times half drift / station / half drift, so a
beam meets a station every ``1 / n_sections`` of a turn and two
counter-rotating beams meet stations at the same times. :class:`DesignClock`
computes, from the energy programme alone, when each of these visits happens
and which design RF frequency holds until the next one.
"""

import contextlib
import io
from dataclasses import dataclass, field

import numpy as np
from scipy.constants import elementary_charge
from scipy.constants import speed_of_light as c0

from blond import (
    Beam,
    DriftSimple,
    Ring,
    Simulation,
    SingleHarmonicRFStation,
    StaticProfile,
    mu_minus,
    mu_plus,
)
from blond.cycles.magnetic_cycle import MagneticCyclePerTurnAllRFStations
from blond.generals.cupy_.no_cupy_import import copy_to_cpu
from blond.physics.feedbacks.cavity_feedback import (
    IQCavityFeedbackCoarseGrid,
)

CIRCUMFERENCE = 5990.0
# Whole RF periods per half segment, for two and for four sections.
HARMONIC = 25896
ENERGY_START = 63.0e9
ENERGY_GAIN_PER_TURN = 14.76e9
VOLTAGE_PER_TURN = 20.0e9
VOLTAGE_PER_CAVITY = 30.0e6
R_OVER_Q = 518.0
Q_L = 1.29e6
INTENSITY = 2.7e12
N_MACROPARTICLES = 20_000
N_BINS = 256


class DesignClock:
    """
    Station visits and design RF of the ramp, from the energy programme.

    Visit ``j`` is the ``j``-th station a beam meets, whichever way it
    turns. The energy after it holds over the next ring segment, one
    ``n_sections``-th of the circumference.

    Parameters
    ----------
    n_sections
        RF stations in the ring.
    n_turns
        Turns of the programme.
    curvature
        Relative growth of the energy gain per turn; ``0`` is a linear
        ramp.
    """

    def __init__(self, n_sections: int, n_turns: int, curvature: float):
        turns = np.arange(n_sections * n_turns + 1) / n_sections
        # energy[0] is the injection energy, energy[j + 1] follows visit j.
        self.energy = ENERGY_START + ENERGY_GAIN_PER_TURN * (
            turns + 0.5 * curvature * turns**2
        )
        gamma = self.energy / mu_plus.mass
        velocity = np.sqrt(1.0 - 1.0 / gamma**2) * c0
        self.n_sections = n_sections
        omega = 2.0 * np.pi * HARMONIC * velocity / CIRCUMFERENCE
        duration = CIRCUMFERENCE / n_sections / velocity
        self.t_rf_start = 2.0 * np.pi / omega[0]
        # The segment that follows visit j.
        self.omega = omega[1:]
        self.duration = duration[1:]
        # Half a segment at injection energy, then whole ones.
        self.visit_time = 0.5 * duration[0] + np.concatenate(
            ([0.0], np.cumsum(self.duration[:-1]))
        )
        # Design RF phase, sum_k omega_k T_k over the whole segments.
        self.visit_phase = np.concatenate(
            ([0.0], np.cumsum(self.omega[:-1] * self.duration[:-1]))
        )

    def visit_at(self, time: float) -> int:
        """
        Visit that happens at a reference time.

        Parameters
        ----------
        time
            Reference time [s] of a passage through a station.

        Returns
        -------
        visit
            The visit nearest to it.
        """
        return int(np.argmin(np.abs(self.visit_time - time)))


@dataclass
class Passage:
    """One passage of one beam through one station."""

    time: float
    visit: int
    hist_x: np.ndarray
    charge: np.ndarray
    applied_voltage: np.ndarray
    n_backfill: int
    antenna_voltage: np.ndarray
    generator_current: np.ndarray
    generator_rotation: np.ndarray
    step_durations: np.ndarray


@dataclass
class RampedRing:
    """The simulation, its feedbacks and the passages it recorded."""

    simulation: Simulation
    beams: tuple
    feedbacks: list
    clock: DesignClock
    n_cavities: float
    passages: list = field(default_factory=list)


def _step_durations(feedback, tail_before: float) -> np.ndarray:
    """
    Duration of the step that ends at each coarse centre [s].

    Parameters
    ----------
    feedback
        Feedback holding the grid of the passage.
    tail_before
        Time between the last centre of the previous passage and its end.

    Returns
    -------
    steps
        One duration per centre of the grid.
    """
    steps = []
    for segment in feedback._segments:
        steps.append(np.diff(segment.centers, prepend=-tail_before))
        tail_before = segment.residual
    return np.concatenate(steps)


def _record_passages(feedback, station, clock) -> list:
    """
    Append a :class:`Passage` to the returned list at every passage.

    Parameters
    ----------
    feedback
        Feedback to record.
    station
        The station it drives.
    clock
        Design clock of the ring.

    Returns
    -------
    passages
        Filled while the simulation runs.
    """
    passages = []
    tail = [0.0]
    track = feedback._track

    def recording_track(beam):
        track(beam)
        histogram = copy_to_cpu(feedback.profile.hist_y).astype(float)
        hist_x = copy_to_cpu(feedback.profile.hist_x)
        passages.append(
            Passage(
                time=float(beam.reference.time),
                visit=clock.visit_at(float(beam.reference.time)),
                hist_x=hist_x,
                charge=elementary_charge
                * INTENSITY
                / N_MACROPARTICLES
                * histogram,
                # The wave the station kicks with, at its reference charge.
                applied_voltage=float(station.voltage)
                * copy_to_cpu(feedback.relative_voltage_correction)
                * np.sin(
                    float(station.omega_rf) * hist_x
                    + float(station.phi_rf)
                    + copy_to_cpu(feedback.phase_correction)
                ),
                n_backfill=sum(
                    len(segment) for segment in feedback._segments[:-1]
                ),
                antenna_voltage=feedback.antenna_voltage_coarse_grid.copy(),
                generator_current=(
                    feedback.generator_current_coarse_grid.copy()
                ),
                generator_rotation=(
                    feedback._cell_generator_frame_rotations.copy()
                ),
                step_durations=_step_durations(feedback, tail[0]),
            )
        )
        tail[0] = feedback._segments[-1].residual

    feedback._track = recording_track
    return passages


def track_ramped_ring(
    n_sections: int,
    n_turns: int,
    two_beams: bool,
    curvature: float = 0.0,
    delta_omega: float = 0.0,
    driven: bool = True,
    controller_factory=None,
    **feedback_kwargs,
) -> RampedRing:
    """
    Track the ramped ring and record every passage of every station.

    Parameters
    ----------
    n_sections
        RF stations in the ring.
    n_turns
        Turns to track.
    two_beams
        Add a counter-rotating ``mu_minus`` beam.
    curvature
        Relative growth of the energy gain per turn.
    delta_omega
        Cavity resonance offset [rad/s] from the design RF.
    driven
        Start on the design voltage and drive it with the matched
        generator current. Without it the cavities hold the beam-induced
        voltage alone.
    controller_factory
        Builds one generator-current controller per station from the
        matched generator current; ``None`` leaves the current constant.
    **feedback_kwargs
        Further arguments of the cavity feedback.

    Returns
    -------
    ring
        The tracked ring; ``passages`` holds one list per station.
    """
    clock = DesignClock(n_sections, n_turns, curvature)
    cycle = MagneticCyclePerTurnAllRFStations(
        reference_particle=mu_plus,
        value_init=ENERGY_START,
        values_after_rf_station_per_turn=clock.energy[1:]
        .reshape(n_turns, n_sections)
        .T,
        in_unit="total energy",
    )
    t_rf = clock.t_rf_start
    synchronous_phase = np.pi - np.arcsin(
        ENERGY_GAIN_PER_TURN / VOLTAGE_PER_TURN
    )
    bunch_centre = (1.0 + synchronous_phase / (2.0 * np.pi)) * t_rf
    beams = []
    for counter_rotating in (False, True)[: 2 if two_beams else 1]:
        beam = Beam(
            intensity=INTENSITY,
            particle_type=mu_minus if counter_rotating else mu_plus,
            is_counter_rotating=counter_rotating,
        )
        beam.reference.total_energy = ENERGY_START
        rng = np.random.default_rng(1)
        beam.setup_beam(
            dt=rng.normal(bunch_centre, 0.04 * t_rf, N_MACROPARTICLES),
            dE=rng.normal(0.0, 1e-5 * ENERGY_START, N_MACROPARTICLES),
        )
        beams.append(beam)

    n_cavities = VOLTAGE_PER_TURN / n_sections / VOLTAGE_PER_CAVITY
    matched_current = (
        VOLTAGE_PER_CAVITY / (2.0 * R_OVER_Q * Q_L) if driven else 0.0
    )
    ring = Ring(circumference=CIRCUMFERENCE, check_section_indices=False)
    elements, feedbacks, stations = [], [], []
    for section in range(n_sections):
        profile = StaticProfile.from_rad(
            0.75 * 2.0 * np.pi,
            2.25 * 2.0 * np.pi,
            N_BINS,
            t_rf,
            section_index=section,
        )
        feedback = IQCavityFeedbackCoarseGrid(
            profile=profile,
            R_over_Q=R_OVER_Q,
            Q_L=Q_L,
            generator_current_bias=complex(matched_current),
            n_cavities=n_cavities,
            initial_voltage=VOLTAGE_PER_CAVITY if driven else 0.0,
            delta_omega_cavity_resonance=delta_omega,
            second_order_fine_grid_solver_enable=True,
            controller=(
                None
                if controller_factory is None
                else controller_factory(complex(matched_current))
            ),
            **feedback_kwargs,
        )
        station = SingleHarmonicRFStation(
            voltage=VOLTAGE_PER_TURN / n_sections,
            phi_rf=0.0,
            harmonic=HARMONIC,
            cavity_feedback=feedback,
            section_index=section,
        )
        half_drift = {
            "orbit_length": CIRCUMFERENCE / n_sections / 2.0,
            "momentum_compaction_factor": 1e-5,
            "section_index": section,
        }
        elements += [
            DriftSimple(**half_drift),
            profile,
            station,
            profile,
            DriftSimple(**half_drift),
        ]
        feedbacks.append(feedback)
        stations.append(station)
    ring.add_elements(elements, reorder=False)
    tracked = RampedRing(
        simulation=Simulation(ring=ring, magnetic_cycle=cycle),
        beams=tuple(beams),
        feedbacks=feedbacks,
        clock=clock,
        n_cavities=n_cavities,
        passages=[
            _record_passages(feedback, station, clock)
            for feedback, station in zip(feedbacks, stations, strict=True)
        ],
    )
    with contextlib.redirect_stdout(io.StringIO()):
        tracked.simulation.run_simulation(
            tracked.beams, n_turns=n_turns, show_progressbar=False
        )
    return tracked


def lab_frame_beam_voltage(
    passages: list,
    clock: DesignClock,
    n_cavities: float,
    delta_omega: float,
) -> list:
    """
    Beam-induced voltage of one station, summed over all its deposits.

    Every deposit rings at the design RF of the ring segment the beam is
    in, plus the constant ``delta_omega``, so between two passages its
    phase advances by ``sum_k omega_k T_k`` over the segments in between.

    Parameters
    ----------
    passages
        Passages of the station, in time order.
    clock
        Design clock of the ring.
    n_cavities
        Cavities of the station.
    delta_omega
        Cavity resonance offset [rad/s] from the design RF.

    Returns
    -------
    voltages
        One array per passage, on its ``hist_x`` [V].
    """
    voltages = []
    for index, observed in enumerate(passages):
        omega_observed = clock.omega[observed.visit]
        voltage = np.zeros(len(observed.hist_x))
        for deposit in passages[: index + 1]:
            omega_deposit = clock.omega[deposit.visit]
            between = (
                clock.visit_phase[observed.visit]
                - clock.visit_phase[deposit.visit]
            )
            phase = (between + omega_observed * observed.hist_x)[
                :, None
            ] - omega_deposit * deposit.hist_x[None, :]
            elapsed = (
                clock.visit_time[observed.visit]
                - clock.visit_time[deposit.visit]
                + observed.hist_x[:, None]
                - deposit.hist_x[None, :]
            )
            kernel = np.exp(-phase / (2.0 * Q_L)) * np.cos(
                phase + delta_omega * elapsed
            )
            if deposit is observed:
                # Causal, and half of a bin's own charge acts on itself.
                kernel = np.where(elapsed > 0.0, kernel, 0.0)
                np.fill_diagonal(kernel, 0.5)
            voltage -= (
                n_cavities
                * R_OVER_Q
                * omega_deposit
                * (kernel @ deposit.charge)
            )
        voltages.append(voltage)
    return voltages
