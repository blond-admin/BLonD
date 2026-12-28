# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""
Multi-turn wake of a resonance that follows the design RF.

Notes
-----
Authors:
Leonard Thiele
"""

from __future__ import annotations

import warnings
from collections import deque
from copy import copy, deepcopy
from typing import TYPE_CHECKING

import numpy as np

from blond.core.backends.backend import backend
from blond.core.base import AltersReference
from blond.physics.impedances.solvers import MultiPassResonatorSolver
from blond.physics.rf_station import RFStationBaseClass

if TYPE_CHECKING:  # pragma: no cover
    from cupy.typing import NDArray as CupyArray
    from numpy.typing import NDArray as NumpyArray

    from blond.core.beam.base import BeamBaseClass
    from blond.core.reference_clock.reference_clock import (
        ReferenceCoordinates,
    )
    from blond.core.ring.ring import Ring
    from blond.core.simulation.simulation import Simulation
    from blond.physics.impedances.base import WakeField
    from blond.physics.impedances.sources import Resonators


def _wake_quadrature(
    source: Resonators,
    time: NumpyArray | CupyArray,
    is_counter_rotating: bool,
) -> NumpyArray | CupyArray:
    """
    Quadrature (90 degree shifted) partner of a single resonance's wake.

    The envelope of :meth:`Resonators.get_wake` (or, for a witness of the
    other direction, :meth:`Resonators.get_wake_counter_rotation`) with the
    oscillation replaced by ``sin(omega_bar t) + (alpha / omega_bar)
    cos(omega_bar t)``. It rotates the wake by a constant phase ``phi``::

        wake * cos(phi) - quadrature * sin(phi)

    Parameters
    ----------
    source
        Resonators holding one resonance.
    time
        Times at which the quadrature is calculated, in [s].
    is_counter_rotating
        Whether the witness moves against the source of the wake.

    Returns
    -------
    wake_quadrature
        Quadrature wake potential, in [V].
    """
    alpha, omega_bar = source._alpha[0], source._omega_bar[0]
    shunt_impedance = (
        # the witness-direction sign of `get_wake_counter_rotation`
        -source._shunt_impedances_counter_witness[0]
        if is_counter_rotating
        else source._shunt_impedances[0]
    )
    return (
        source.heaviside_eps_at_0(time)
        * (shunt_impedance * alpha * backend.exp(-alpha * time))
        * (
            backend.sin(omega_bar * time)
            + alpha / omega_bar * backend.cos(omega_bar * time)
        )
    )


class DetunedResonanceSolver(MultiPassResonatorSolver):
    """
    Multi-turn wake of a resonance that follows the design RF.

    The accelerating fundamental mode of a cavity is tuned along with the
    RF. This solver re-centres the first resonance of the parent wakefield
    on the design frequency of its parent RF station at every passage,
    plus the static detuning ``delta_f``, and gives the wakes of the
    earlier passages the phase and damping accumulated in between. A
    fixed-frequency (higher-order) mode belongs in the parent class,
    :class:`~blond.physics.impedances.solvers.MultiPassResonatorSolver`.

    Parameters
    ----------
    decay_fraction_threshold
        Until which fraction of the decay will the profile
        still be considered for multi-pass wake calculation.
    allow_delta_t_zero
        Debugging flag to allow two beams to calculate the induced
        voltage at the same time, i.e. to deposit at the same reference
        time (``delta_t = 0``). Coincident passages of two
        counter-rotating beams then get **wrong** kicks, not merely
        order-dependent ones: the first-tracked beam misses the other's
        simultaneous cross-wake entirely, and the second takes the full
        ``W(0)`` of the first where the beam-loading theorem gives
        ``W(0)/2``. For two equal coincident charges the kicks come out
        as ``0.5`` and ``1.5`` times the correct value -- the sum
        survives, the split does not -- so the two beams differ
        spuriously and swapping the track order swaps which one is
        under-kicked. Symmetrising it is a deliberate non-goal; a
        coincident deposit therefore emits a second, runtime
        ``UserWarning`` saying the result is wrong (once per solver).
        The flag suits single-beam use, or serves as a
        numerical-tolerance escape for equal arrival times, but it is not
        a meeting-azimuth two-beam model; see the *Counter-rotating
        beams* warning in ``docs/feedbacks/mucol_cavity_feedback.rst``.
        Constructing with ``True`` emits a ``UserWarning``.
        Default is False.
    delta_f
        Static offset of the resonance from the design RF, in [Hz].
        Default is ``0.0``, no offset.

    Attributes
    ----------
    delta_f
        Static offset of the resonance from the design RF, in [Hz].

    Notes
    -----
    **Resonance history.** One cavity has one resonance, at
    ``omega_k = omega_rf_design(beta_k) + 2 pi delta_f`` in ring section
    ``k``, where ``beta_k`` is the design velocity there. Between two
    passages of the parent station the design energy steps at every RF
    station in between, so the phase the resonator accumulates is
    ``Phi = sum_k omega_k T_k`` over the sections, ``T_k`` being their
    duration. The wake of a stored deposit is evaluated at the frequency
    ``omega`` of the current passage and rotated by the rest,
    ``delta_phi = Phi - omega sum_k T_k``. The sections are rebuilt at
    every passage by walking a copy of the reference of the beam that
    deposited last through the ring, in the direction of that beam, up to
    the arrival of the current one (``_walk_design_rf``): the same
    elements and energy programme the cavity feedback rebuilds its coarse
    grid from. An element that changes the energy along its length
    (:class:`~blond.physics.drifts.DriftSubstepped`) counts as one
    section at the frequency it ends on.

    The damping ``exp(-omega t / 2 Q)`` follows the same history, by the
    factor ``exp(-delta_phi / 2 Q)``. With a single RF station the design
    RF only changes at the passages, and the frequency of the last passage
    holds for the whole interval.

    **Multiple resonances.** Only the first source follows the RF, and only
    its carried wake is rotated; further sources keep their constructed
    frequencies, so a retuned fundamental and fixed-frequency modes in
    separate sources superpose exactly. The first source must therefore
    hold the retuned resonance alone: initialization raises ``ValueError``
    if it holds several, since their wakes cannot be evaluated apart.
    """

    # Elements of the ring, found from the ring itself already.
    skip_find_instances_attributes = ["_elements_ahead"]

    def __init__(
        self,
        decay_fraction_threshold: float = 0.001,
        allow_delta_t_zero: bool = False,
        delta_f: float = 0.0,
    ):
        super().__init__(
            decay_fraction_threshold=decay_fraction_threshold,
            allow_delta_t_zero=allow_delta_t_zero,
        )
        self.delta_f: float = float(delta_f)

        # ``_phase_clock`` integrates ``omega dt`` over the ring sections.
        # Its value and the reference time at the deposit are kept per
        # stored profile, parallel to ``_past_profiles``.
        self._phase_clock: float = 0.0
        self._past_deposits: deque[tuple[float, float]] = deque()
        # Angular frequency of the last passage, None before the first one.
        self._active_omega: float | None = None

        # What rebuilds the design RF between two passages, see
        # ``_walk_design_rf``. The ring is read at late init.
        self._circumference: float | None = None
        self._n_rf_stations_in_ring: int = 0
        self._n_ring_sections: int = 0
        # Per direction of rotation (index `is_counter_rotating`), the
        # elements in the order the beam meets them behind this solver,
        # each with whether it lies behind the start of the next turn.
        self._elements_ahead: tuple[
            tuple[tuple[AltersReference, bool], ...], ...
        ] = ((), ())
        self._last_reference: ReferenceCoordinates | None = None
        self._last_turn: int | None = None
        self._last_is_counter_rotating: bool = False

        # Warned once: a station at the beams' meeting azimuth is
        # coincident on every turn.
        self._coincident_deposit_warned = False
        if allow_delta_t_zero:
            warnings.warn(
                "allow_delta_t_zero=True permits coincident (delta_t = 0)"
                " passages, and two coincident counter-rotating beams then"
                " receive order-dependent kicks that are simply wrong: each"
                " beam is kicked inside its own track call, so the"
                " first-tracked beam misses the other's simultaneous"
                " cross-wake -- it sees W(0)/2 where the second-tracked"
                " beam sees W(0) -- and swapping the track order swaps"
                " which beam is under-kicked by the whole mutual term."
                " The flag is meant for single-beam use, or as a"
                " numerical-tolerance escape for equal arrival times; it"
                " is not a meeting-azimuth two-beam model, and a deposit"
                " that really is coincident warns again at that point."
                " See the 'Counter-rotating beams' warning in"
                " docs/feedbacks/mucol_cavity_feedback.rst.",
                UserWarning,
                stacklevel=2,
            )

    def on_wakefield_init_simulation(
        self, simulation: Simulation, parent_wakefield: WakeField
    ) -> None:
        """
        Lateinit method when WakeField is late-initialized.

        Parameters
        ----------
        simulation
            `Simulation` context manager.
        parent_wakefield
            Wakefield that this solver affiliated to.

        Raises
        ------
        ValueError
            If the first source holds several resonances.
        """
        super().on_wakefield_init_simulation(
            simulation=simulation, parent_wakefield=parent_wakefield
        )
        n_modes = len(parent_wakefield.sources[0]._center_frequencies)
        if n_modes > 1:
            raise ValueError(
                f"DetunedResonanceSolver got {n_modes} resonance "
                "frequencies in the first source: only one of them can "
                "follow the RF, and its carried wake can only be rotated "
                "if it is evaluated apart from the other modes. Put the "
                "retuned resonance alone in the first Resonators source "
                "and the fixed-frequency modes in further sources (or in "
                "a separate MultiPassResonatorSolver)."
            )
        self._circumference = simulation.ring.circumference
        self._map_elements_ahead(ring=simulation.ring)

    def _map_elements_ahead(self, ring: Ring) -> None:
        """
        List the reference-altering elements behind this solver.

        Parameters
        ----------
        ring
            Ring holding the parent wakefield, either as an element or as
            the local wakefield of its RF station.

        Raises
        ------
        ValueError
            If a ring with several RF stations holds neither the parent
            wakefield nor its RF station.
        """
        elements = tuple(ring.elements.elements)
        self._n_rf_stations_in_ring = sum(
            isinstance(element, RFStationBaseClass) for element in elements
        )
        if self._n_rf_stations_in_ring <= 1:
            return
        self._n_ring_sections = len(ring.section_lengths)

        wakefield = self._parent_wakefield
        # A local wakefield acts before its station changes the energy, so
        # the station itself is the first element ahead of it.
        for host in (wakefield, wakefield._parent_rf_station):
            host_index = next(
                (i for i, element in enumerate(elements) if element is host),
                None,
            )
            if host_index is not None:
                break
        else:
            raise ValueError(
                "DetunedResonanceSolver needs the wakefield or its "
                "parent RF station to be an element of the ring, to follow the "
                "design RF from one passage to the next."
            )

        def elements_ahead(ordered, index):
            return tuple(
                (element, is_next_turn)
                for part, is_next_turn in (
                    (ordered[index:], False),
                    (ordered[:index], True),
                )
                for element in part
                if isinstance(element, AltersReference)
            )

        self._elements_ahead = (
            elements_ahead(elements, host_index),
            elements_ahead(elements[::-1], len(elements) - 1 - host_index),
        )

    def _design_center_frequency(self, beta: float) -> float:
        """
        Resonance frequency at a given design velocity.

        Parameters
        ----------
        beta
            Reference velocity as a fraction of the speed of light.

        Returns
        -------
        center_frequency
            Design RF of the parent station plus ``delta_f``, in [Hz].
        """
        return (
            self._parent_wakefield._parent_rf_station.calc_omega_rf_design(
                beam_beta=beta,
                ring_circumference=self._circumference,
            )
            / (2 * np.pi)
            + self.delta_f
        )

    def _walk_design_rf(
        self, current_time: float
    ) -> list[tuple[float, float]]:
        """
        Rebuild the resonance between the last passage and now.

        A copy of the reference of the beam that passed last is tracked
        through the elements behind this solver, in the direction of that
        beam. The energy after an RF station is read from the energy
        programme rather than by tracking the station, which would change
        the state of an element this solver does not own.

        Parameters
        ----------
        current_time
            Reference time of the current passage, in [s]. The last
            segment ends here, also when a beam of the other direction
            arrives inside a section.

        Returns
        -------
        segments
            Angular resonance frequency [rad/s] and duration [s] of every
            segment, in time order.

        Raises
        ------
        RuntimeError
            If a whole turn does not advance the reference time.
        """
        reference = copy(self._last_reference)
        is_counter_rotating = self._last_is_counter_rotating
        turn = self._last_turn
        # The walked time and the one of the beam are sums of the same
        # terms; two beams may order them differently.
        tolerance = 1e-12 * abs(current_time)
        segments: list[tuple[float, float]] = []
        while True:
            turn_start_time = reference.time
            for element, is_next_turn in self._elements_ahead[
                is_counter_rotating
            ]:
                if isinstance(element, RFStationBaseClass):
                    if element._magnetic_cycle is not None:
                        section = element.section_index
                        reference.total_energy = (
                            element._magnetic_cycle.get_target_total_energy(
                                turn_i=turn + is_next_turn,
                                section_i=(
                                    self._n_ring_sections - section - 1
                                    if is_counter_rotating
                                    else section
                                ),
                                reference_time=reference.time,
                                particle_type=reference.particle_type,
                            )
                        )
                    continue
                start_time = reference.time
                element.track_reference(reference)
                is_last = reference.time >= current_time - tolerance
                end_time = current_time if is_last else reference.time
                if end_time > start_time:
                    omega = (
                        2
                        * np.pi
                        * float(self._design_center_frequency(reference.beta))
                    )
                    segments.append((omega, end_time - start_time))
                if is_last:
                    return segments
            if reference.time <= turn_start_time:
                raise RuntimeError(
                    "The elements of the ring do not advance the reference "
                    "time, so the design RF between two passages cannot be "
                    "rebuilt."
                )
            turn += 1

    def _phase_since_last_passage(self, current_time: float) -> float:
        """
        Phase the retuned resonance accumulated since the last passage.

        Parameters
        ----------
        current_time
            Reference time of the current passage, in [s].

        Returns
        -------
        phase
            ``sum_k omega_k T_k`` over the ring sections in between, in
            [rad].
        """
        interval = current_time - self._last_reference_time
        if self._n_rf_stations_in_ring > 1 and interval > 0:
            segments = self._walk_design_rf(current_time)
            if any(omega != self._active_omega for omega, _ in segments):
                return sum(omega * duration for omega, duration in segments)
        return self._active_omega * interval

    def _retune(self, beam: BeamBaseClass) -> None:
        """
        Centre the resonance on the design RF of the current passage.

        Parameters
        ----------
        beam
            Beam that passes the solver.
        """
        station = self._parent_wakefield._parent_rf_station
        if self._n_rf_stations_in_ring > 1:
            # where the next passage starts to rebuild the design RF
            self._last_reference = copy(beam.reference)
            self._last_is_counter_rotating = bool(beam.is_counter_rotating)
            self._last_turn = station._turn_counter.value
        dummy_reference = deepcopy(beam.reference)
        station.track_reference(
            dummy_reference, is_counter_rotating=beam.is_counter_rotating
        )
        resonance = self._parent_wakefield.sources[0]
        resonance._center_frequencies[0] = self._design_center_frequency(
            dummy_reference.beta
        )
        self._active_omega = float(resonance._omega[0])

    def _update_potential_sources(self, beam: BeamBaseClass) -> None:
        """
        Advance the phase clock and retune before the wakes are updated.

        Parameters
        ----------
        beam
            Beam class to interact with this element.
        """
        current_time = beam.reference.time
        self._warn_if_coincident(current_time)
        if self._active_omega is not None:
            self._phase_clock += self._phase_since_last_passage(current_time)
        self._retune(beam)
        super()._update_potential_sources(beam)

    def _update_past_profile_wake_functions(self, zero_pinning: bool = False):
        """
        Update the wake functions and rotate those of earlier passages.

        A stored wake is evaluated at the current frequency; it is rotated
        by the phase the resonance accumulated beyond that,
        ``delta_phi = sum_k omega_k T_k - omega_now sum_k T_k``.

        Parameters
        ----------
        zero_pinning
            See the parent class.
        """
        super()._update_past_profile_wake_functions(zero_pinning)

        # Follow the parent's list: the current deposit in front, the fully
        # decayed ones dropped at the end.
        current_time = self._last_reference_time
        self._past_deposits.appendleft((self._phase_clock, current_time))
        while len(self._past_deposits) > len(self._past_profiles):
            self._past_deposits.pop()

        sources = self._parent_wakefield.sources
        resonance = sources[0]
        directions = self._past_profiles_counter_rotation_flag
        for prof_ind, (phase, time) in enumerate(self._past_deposits):
            delta_phi = (self._phase_clock - phase) - self._active_omega * (
                current_time - time
            )
            if delta_phi == 0.0:
                continue
            is_counter_rotating = directions[prof_ind] ^ directions[0]
            wake_time = self._wake_function_time[prof_ind]
            if len(sources) == 1:
                wake = self._wake_function_vals[prof_ind]
            elif is_counter_rotating:
                wake = resonance.get_wake_counter_rotation(wake_time)
            else:
                wake = resonance.get_wake(wake_time)
            rotated = wake * np.cos(delta_phi) - _wake_quadrature(
                resonance, wake_time, is_counter_rotating
            ) * np.sin(delta_phi)
            # the damping follows the same frequencies
            rotated *= np.exp(
                -delta_phi / (2 * float(resonance._quality_factors[0]))
            )
            self._wake_function_vals[prof_ind] += rotated - wake

    def _warn_if_coincident(self, current_time: float) -> None:
        """
        Warn, once, that two deposits at the same time are kicked wrongly.

        The passage already kicked at this time never saw this profile, and
        this passage reads that earlier deposit as an ordinary past one,
        with its full ``W(0)`` where the beam-loading theorem gives
        ``W(0) / 2``.

        Parameters
        ----------
        current_time
            Reference time of the current passage, in [s].
        """
        if (
            self._allow_delta_t_zero
            and current_time <= self._last_reference_time
            and len(self._past_profiles) != 0
            and not self._coincident_deposit_warned
        ):
            self._coincident_deposit_warned = True
            warnings.warn(
                "Coincident (delta_t <= 0) deposit at reference time"
                f" {float(current_time)} s: the induced voltage computed"
                " from here on is wrong, not merely order-dependent. The"
                " passage already kicked at this time never saw this"
                " profile, and this passage takes the full W(0) of that"
                " earlier deposit where the beam-loading theorem gives"
                " W(0) / 2 -- for two equal coincident beams the kicks"
                " come out as 0.5 and 1.5 times the correct value, so the"
                " beams differ spuriously and swapping the track order"
                " swaps which one is under-kicked. This is a known,"
                " unfixed limitation of allow_delta_t_zero=True, not a"
                " tolerance to tune: there is no correct model here."
                " Keep stations off the beams' meeting azimuths instead;"
                " see the 'Counter-rotating beams' warning in"
                " docs/feedbacks/mucol_cavity_feedback.rst. Warned once"
                " per solver.",
                UserWarning,
                stacklevel=2,
            )
