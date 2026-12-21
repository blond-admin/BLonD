# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""Collection of implementations to handle lumped RF stations in synchrotrons."""

from __future__ import annotations

import warnings
import weakref
from abc import ABC, abstractmethod
from copy import deepcopy
from typing import TYPE_CHECKING

import numpy as np
import sympy
from scipy.constants import speed_of_light as c0

from blond.acc_math.analytic.hamilton import (
    calc_phi_s_single_harmonic,
)
from blond.acc_math.analytic.synchrotron_radiation.synchrotron_radiation_maths import (
    calculate_energy_loss_per_turn,
)
from blond.core.backends.backend import backend
from blond.core.base import (
    AltersReference,
    BeamPhysicsRelevant,
    DynamicParameter,
    HasSymbolicHamiltonian,
    Schedulable,
)
from blond.core.beam.beams import ProbeBeam
from blond.core.ordering import requires
from blond.core.reference_clock.reference_clock import ReferenceCoordinates
from blond.experimental.physics.kick_pooling import (
    PooledInterpolationKick,
    SupportsPooledInterpolationKickMixIn,
)
from blond.physics.feedbacks.base import LocalFeedback
from blond.physics.profiles_sparse import EquidistantMultiProfile

if TYPE_CHECKING:  # pragma: no cover
    from typing import Any

    from cupy.typing import NDArray as CupyArray
    from numpy.typing import NDArray as NumpyArray

    from blond.core.beam.base import BeamBaseClass
    from blond.core.ring.ring import Ring
    from blond.core.simulation.simulation import Simulation
    from blond.cycles.magnetic_cycle import MagneticCycleBase
    from blond.physics.feedbacks.beam_feedback import (
        BeamFeedbackBase,
    )
    from blond.physics.impedances.base import WakeField

TWOPI_C0 = 2.0 * np.pi * c0


def _coerce_harmonic_index(harmonic_index: int | float) -> int:
    """
    Coerce a harmonic index to a plain ``int``, rejecting fractions.

    A harmonic index is a slot of ``cavity_feedback_list``, not a
    physical quantity: there is nothing meaningful to round ``1.5``
    to, so a fractional value is a hard error instead of the lenient
    ``int_from_float_with_warning`` idiom used for physical counts.
    Python ``int``, ``np.integer`` and integral ``float`` are accepted
    silently.

    Parameters
    ----------
    harmonic_index
        Candidate harmonic index.

    Returns
    -------
    harmonic_index
        The same value as a plain ``int``.

    Raises
    ------
    ValueError
        If ``harmonic_index`` is a float with a fractional part.
    TypeError
        If ``harmonic_index`` is not an ``int``, ``np.integer`` or
        ``float``.
    """
    if isinstance(harmonic_index, int):
        return harmonic_index
    if isinstance(harmonic_index, np.integer):
        # np.int64 indexes a list fine, but is not an `int`.
        return int(harmonic_index)
    if isinstance(harmonic_index, float | np.floating):
        if float(harmonic_index).is_integer():
            return int(harmonic_index)
        raise ValueError(
            f"harmonic_index={harmonic_index}: a harmonic index is a "
            "list slot (of cavity_feedback_list), not a physical "
            "quantity, so a fractional value cannot be rounded to a "
            "meaningful slot."
        )
    raise TypeError(f"{type(harmonic_index)=}")


class RFManipulationBaseClass(BeamPhysicsRelevant, Schedulable, ABC):
    """
    Base class to implement beam-rf any interactions in synchrotrons.

    This class is intended to come with barely any feature to host all
    beam-rf interactions, whereas `RFStationBaseClass` has already several
    class methods to group `SingleHarmonicRFStation`, and `MultiHarmonicRFStation`.

    Parameters
    ----------
    section_index
        Section index to group elements into sections.
    name
        User given name of the element.
    **kwargs
        Additional keyword arguments for method
        resolution order of inheriting elements.
    """

    def __init__(
        self,
        section_index: int,
        name: str | None = None,
        **kwargs: dict[str, Any],  # for MRO of fused elements
    ):
        super().__init__(
            section_index=section_index,
            name=name,
            **kwargs,  # for MRO of fused elements
        )
        self._ring: Ring | None = None
        self._magnetic_cycle: MagneticCycleBase | None = None
        self._turn_counter: DynamicParameter | None = None
        self._magnetic_cycle: MagneticCycleBase | None = None
        self._ring: Ring | None = None

    def on_init_simulation(self, simulation: Simulation, **kwargs) -> None:
        """
        Lateinit method when `simulation.__init__` is called.

        Parameters
        ----------
        simulation
            `Simulation` context manager.
        **kwargs
            Configure parameters collected by the MRO chain.
        """
        super().on_init_simulation(
            simulation,
            turn_counter=simulation.turn_counter,
            magnetic_cycle=simulation.magnetic_cycle,
            ring=simulation.ring,
            **kwargs,
        )

    def configure(
        self,
        *,
        turn_counter: DynamicParameter | None = None,
        magnetic_cycle: MagneticCycleBase | None = None,
        ring: Ring,
        **kwargs,
    ) -> None:
        """
        Store the runtime references needed during tracking.

        Parameters
        ----------
        turn_counter
            Live turn counter; accessed as ``turn_counter.value`` each track call.
        magnetic_cycle
            Energy program; provides ``get_target_total_energy``.
        ring
            Ring geometry; provides ``circumference`` and ``section_lengths``.
        **kwargs
            Passed to the next level in the MRO chain.
        """
        super().configure(**kwargs)
        self._turn_counter = turn_counter
        self._magnetic_cycle = magnetic_cycle
        self._ring = ring

    def track_reference(
        self,
        reference: ReferenceCoordinates,
        is_counter_rotating: bool = False,
    ) -> float:
        """
        Update the coordinates of the reference coordinate system.

        Parameters
        ----------
        reference
            The object that holds the reference time [s] and total energy [eV].
        is_counter_rotating
            Whether the beam is counter rotating or not.

        Returns
        -------
        reference_energy_change
            Change of reference energy [eV].
        """
        # No energy program (e.g. created via ``headless(magnetic_cycle=None)``,
        # or an external code such as xsuite owns the reference): the reference
        # is left untouched and no acceleration kick is applied.
        if self._magnetic_cycle is None:
            return 0.0

        target_total_energy = self._magnetic_cycle.get_target_total_energy(
            turn_i=(
                self._turn_counter.value
                if self._turn_counter is not None
                else None
            ),
            section_i=(
                self.section_index
                if not is_counter_rotating
                else len(self._ring.section_lengths) - self.section_index - 1
            ),
            reference_time=reference.time,
            particle_type=reference.particle_type,
        )
        reference_energy_change = target_total_energy - reference.total_energy
        reference.total_energy = target_total_energy
        # Deliberately does NOT touch `pending_rf_energy_gain`. This base
        # manipulation reports no phi_s and no Hamiltonian, so consuming the
        # ledger here would destroy a reframing element's design gain before
        # the next real RF station could report it -- measured as a barrier
        # bucket between a `DriftSubstepped` and a station driving the
        # station's design gain to zero. Unbounded growth is prevented by
        # the per-turn scoping in `add_pending_rf_energy_gain`, not here.
        return reference_energy_change

    def _track(self, beam: BeamBaseClass) -> None:
        """
        Main simulation routine to be called in the mainloop.

        Parameters
        ----------
        beam
            Beam class to interact with this element.
        """
        super()._track(beam=beam)
        if self.schedule_active:
            assert self._turn_counter is not None, (
                "Turn counter must be set with active scheduling."
            )
            self.apply_schedules(
                turn_i=self._turn_counter.value,
                reference_time=float(beam.reference.time),
            )


class RFStationBaseClass(RFManipulationBaseClass, AltersReference, ABC):
    """
    Base class to implement beam-rf interactions in synchrotrons.

    Parameters
    ----------
    n_rf
        Number of different rf waves for interaction.
    section_index
        Section index to group elements into sections.
    local_wakefield
        Optional wakefield to interact with beam.
    cavity_feedback
        For multi-harmonic cavities this needs to be a list with
        the same length as `n_rf`. Any number of elements in this list can be None.
        For a single-harmonic cavity either a list of length
        one or a LocalFeedback object can be provided.
        See :meth:`attach_cavity_feedback`.
    beam_feedback
        Optional beam feedback.
    name
        User given name of the element.
    delayed_kick
        The common interface to apply the kick later.
        `PooledInterpolationKick.track(...)` must be executed elsewhere.
    delayed_kick_time_axis
        The time axis along which to interpolate the kick.
        This impacts the accuracy and range of the RF kick.
        Must currently be uniformly spaced (e.g. the `hist_x` of a
        `StaticProfile`) -- `kick_interpolated`'s uniform-spacing
        guard raises `ValueError` on a gapped, multi-bucket-island
        array such as `EquidistantMultiProfile.hist_x`, since the
        sparse-profile metadata needed to resolve particles to their
        own bucket is not (yet) forwarded through this parameter.
    main_harmonic_idx
        Index of the main harmonic, used to attach a single
        `cavity_feedback` to it.
    **kwargs
        Additional keyword arguments for method
        resolution order of inheriting elements.
    """

    skip_find_instances_attributes = ["omega_rf_design"]

    def __init__(
        self,
        n_rf: int,
        section_index: int,
        local_wakefield: WakeField | None,
        cavity_feedback: LocalFeedback
        | list[LocalFeedback | None]
        | None = None,
        beam_feedback: BeamFeedbackBase | None = None,
        name: str | None = None,
        delayed_kick: PooledInterpolationKick | None = None,
        delayed_kick_time_axis: NumpyArray | CupyArray | None = None,
        main_harmonic_idx: int = 0,
        **kwargs: dict[str, Any],  # for MRO of fused elements
    ):
        assert n_rf > 0, f"{n_rf=}"

        super().__init__(
            section_index=section_index,
            name=name,
            **kwargs,  # for MRO of fused elements
        )

        self._register_schedulable_variables(
            "voltage",
            "phi_rf_design",
            "harmonic",
        )
        self._n_rf = n_rf

        self.cavity_feedback_list: list[LocalFeedback | None] = [
            None for _ in range(self._n_rf)
        ]

        if not isinstance(cavity_feedback, list | None):
            self.attach_cavity_feedback(
                cavity_feedback=cavity_feedback,
                harmonic_index=main_harmonic_idx,
            )
        elif cavity_feedback is not None:
            self.attach_cavity_feedback(cavity_feedback=cavity_feedback)

        self._beam_feedback: BeamFeedbackBase | None = (
            None  # set by  `attach_beam_feedback`
        )
        if beam_feedback is not None:
            self.attach_beam_feedback(beam_feedback)

        self._local_wakefield = local_wakefield
        #: One-shot flag for the differing-feedback-profiles warning.
        self._multi_feedback_grid_reported: bool = False
        #: Whether the interpolated kick has already reported particles
        #: outside its window; the report is once per station.
        self._interp_window_warning_issued: bool = False
        if local_wakefield is not None:
            self._local_wakefield._parent_rf_station = self

        self._magnetic_cycle: MagneticCycleBase | None = None
        self._ring: Ring | None = None

        # Number of RF stations in the ring, counted at run start. With more
        # than one station, the delta_omega_rf setter forbids changes (see
        # its docstring); None (before run start) leaves changes warn-only.
        self._n_rf_stations_in_ring: int | None = None
        #: Whether any RF station in the ring carries a cavity feedback.
        #: Set at run start; arms the ``delta_omega_rf`` guard together
        #: with the station count (see the setter).
        self._cavity_feedback_in_ring: bool = False

        self.omega_rf_design: NumpyArray | float | None = None
        """Design angular frequency relating to the harmonic numbers, in [rad/s]."""

        self.delta_omega_rf: NumpyArray | float | None = None
        """Correction term to omega_rf_design, used by feedbacks, in [rad/s]."""

        self.phi_rf_design: NumpyArray | float | None = None
        """Design angular phase, in [rad]."""

        self.delta_phi_rf: NumpyArray | float | None = None
        """Correction term for phi_rf_design, used by feedbacks, in [rad]."""

        self.phi_rf_loop: float = 0.0
        """Offset of the actual RF phase written by a per-station beam
        phase loop, in [rad] (see
        :class:`~blond.physics.feedbacks.station_phase_loop.StationPhaseLoop`).
        A phase STEP of the RF reference, unlike the frequency slip that
        ``delta_phi_rf`` accumulates: a cavity feedback on this station
        keeps the beam-induced field it carries in place when the offset
        changes, and lets its generator field walk off by the change.
        Written by that feedback, which owns the loop and clocks it; the
        station holds the offset and nothing more."""

        # `phase_correction_frequency_offset` is used to apply
        # the phase shift that was caused in
        # last turn to this turn before beam and
        # cavity feedbacks get updated.
        self.phase_correction_frequency_offset: NumpyArray | float | None = (
            None
        )

        # Reference time of the last beam passage, used to accumulate the
        # delta_omega_rf phase slip from the actually elapsed time (see
        # _update_delta_phi_rf_from_beam_feedback). None until first passage.
        self._last_reference_time_phase_slip: float | None = None

        # Whether any beam feedback (phase loop) exists in the simulation,
        # detected at run start. A beam feedback is the only supported
        # runtime writer of delta_omega_rf, so only then does the phase-slip
        # clock have to follow every passage while the offset is still zero.
        self._beam_feedback_in_simulation: bool = False

        # Whether delta_omega_rf was already nonzero when the run started.
        # Such an offset has acted for the revolution before the first
        # passage too, so the phase-slip clock is armed one revolution
        # before it (see _arm_phase_slip_clock_for_preset_offset).
        self._delta_omega_rf_preset: bool = False

        self.voltage: NumpyArray | float | None = None
        """Voltage/s, in [V]."""
        self.harmonic: NumpyArray | float | None = None
        """Harmonic number, relating the rf frequency/ies to the revolution frequency."""

        self._delayed_kick = delayed_kick
        if self._delayed_kick is not None and not self.any_feedback_not_none:
            assert delayed_kick_time_axis is not None
        self._delayed_kick_time_axis = delayed_kick_time_axis

        # Cached reference-energy change from the most recent _track call.
        # Drives the `acceleration_kick`: how much THIS element moved the
        # reference.
        self._last_reference_energy_change: float | None = None
        # Design energy gain the RF has to supply on this turn: this
        # station's own reference move PLUS whatever a reframing element
        # (DriftSubstepped, ReferenceEnergyChange) already took. The two
        # are equal in the classic DriftSimple + station layout, and only
        # this one describes the machine, so it is what phi_s, the
        # synchrotron tune and the symbolic Hamiltonian must use.
        self._last_design_energy_gain: float | None = None
        # Turn `_last_design_energy_gain` was computed for, so a phi_s
        # query AFTER this station has tracked can reuse it instead of
        # re-deriving zero from an already-moved reference.
        self._last_design_energy_gain_turn: int | None = None
        # ... and WHOSE reference it was computed for. Every beam in a
        # ring shares one station object, so a cache keyed by turn alone
        # would hand a counter-rotating beam the co-rotating beam's
        # design gain -- the two are at opposite azimuths and owe
        # different amounts. A weak reference so the station never keeps
        # a beam's reference clock alive.
        self._last_design_energy_gain_reference: (
            weakref.ReferenceType[ReferenceCoordinates] | None
        ) = None

    @property
    def design_energy_gain(self) -> float:
        """
        Design energy gain the RF supplies per turn, in [eV].

        Returns
        -------
        design_energy_gain
            Energy the RF must give the synchronous particle on the most
            recently tracked turn, in [eV]. ``0.0`` before the first
            :meth:`track_reference` and for a non-accelerating cycle.

        Notes
        -----
        This is NOT the same quantity as the ``acceleration_kick``, which is
        how much *this element* moved the reference and is the only thing the
        tracking kick may use. They coincide in the classic
        ``DriftSimple`` + station layout, but a reframing element -- a
        :class:`~blond.physics.drifts.DriftSubstepped` or a
        :class:`~blond.physics.energy_reference_kick.ReferenceEnergyChange`
        -- moves the reference itself, leaving the station with a reference
        move of exactly zero. Reading the reference move there would report a
        stationary bucket on a ramping machine: ``phi_s`` collapses to
        ``pi`` and the symbolic Hamiltonian loses its linear ``dt`` tilt.

        The reframing elements therefore accumulate what they took into
        ``reference.pending_rf_energy_gain``, and this property is the sum of
        that ledger and the station's own move. Use it for ``phi_s``, the
        synchrotron tune and the Hamiltonian; use
        ``_last_reference_energy_change`` for the kick.
        """
        return float(self._last_design_energy_gain or 0.0)

    @property
    def any_feedback_not_none(self) -> bool:
        """
        Check if there is a cavity feedback in the list of feedbacks, which is not None.

        Returns
        -------
        any_feedback_not_none
            If one array element is not None in self._cavity_feedback, return True.
        """
        return any(
            cavity_feedback is not None
            for cavity_feedback in self.cavity_feedback_list
        )

    @property
    def omega_rf(self) -> NumpyArray | float:
        """
        RF angular frequency.

        This might be altered by detuning/feedbacks.

        Returns
        -------
        omega_rf
            Angular rf frequency, potentially with feedback corrections.

        Notes
        -----
        `omega_rf` can not be set, use `omega_rf_design` instead
        """
        return self.omega_rf_design + self.delta_omega_rf

    @omega_rf.setter
    def omega_rf(self, _) -> None:
        raise AttributeError(
            "`omega_rf` can not be set, use `omega_rf_design` instead!"
        )

    @property
    def delta_omega_rf(self) -> NumpyArray | float | None:
        """
        RF angular-frequency offset from the design frequency [rad/s].

        Added on top of ``omega_rf_design`` to form ``omega_rf``. Downstream
        cavity feedbacks sample it once per turn and treat it as constant
        within a turn's tracking, so it is meant to be a (near-)static
        configuration. Changing it after initialisation emits a warning: a
        slow frequency loop updating it at most once per turn is fine, but a
        mid-turn change would make the coarse-grid sampling inconsistent.

        Returns
        -------
        delta_omega_rf
            Currently set delta_omega_rf [rad/s].
        """
        return self._delta_omega_rf

    @delta_omega_rf.setter
    def delta_omega_rf(self, value: NumpyArray | float | None) -> None:
        """
        Store the RF angular-frequency offset, guarding post-init changes.

        The first assignment (during ``__init__``, when no previous value
        exists) is silent, and re-assigning the current value is silent too. A
        change to a *different* value after initialisation is guarded:
        downstream cavity feedbacks sample ``delta_omega_rf`` once per turn
        and treat it as constant within a turn's tracking, so it is meant to
        be a (near-)static configuration.

        * In a **single-station** ring the change emits a ``UserWarning``: a
          slow frequency loop updating it at most once per turn (i.e. at the
          turn boundary, which coincides with the station boundary) is fine,
          but a mid-turn change would make the coarse-grid sampling
          inconsistent. The write itself is not blocked.
        * In a **multi-station** ring (known once ``on_run_simulation`` has
          counted the stations) AND at least one station in that ring
          carries a cavity feedback, the change raises a ``RuntimeError``:
          the cavity-feedback reference tracking spans the *other*
          stations' sections and reconstructs past segments with the
          current offset, so every change is effectively mid-turn for some
          feedback and cannot be applied consistently. With no cavity
          feedback in the ring there is no such reconstruction, the offset
          stays writable, and an ordinary phase or radial loop keeps
          working on a multi-station ring.

        Runtime writers should be beam feedbacks (``BeamFeedbackBase``),
        which are detected at run start to arm the phase-slip clock. Custom
        code switching the offset on from exactly zero mid-run without a beam
        feedback in the ring loses the first active revolution's phase slip
        (the elapsed time is only measured once the clock is armed).

        Parameters
        ----------
        value
            RF angular-frequency offset [rad/s]; a scalar for single-harmonic
            stations, or a per-harmonic array for multi-harmonic stations.
        """
        old = getattr(self, "_delta_omega_rf", None)
        if old is not None and np.any(value != old):
            n_stations = getattr(self, "_n_rf_stations_in_ring", None)
            # Both conditions are required. The obstacle is a CAVITY
            # FEEDBACK reconstructing the reference across the other
            # stations' sections, so with no cavity feedback in the ring
            # there is nothing a mid-run change could be inconsistent
            # with -- and a beam feedback (phase/radial loop) must stay
            # free to write the offset every turn, which is exactly what
            # BeamFeedbackBase does. Arming on the station count alone
            # made every multi-station ring with a phase loop unrunnable.
            if (
                n_stations is not None
                and n_stations > 1
                and getattr(self, "_cavity_feedback_in_ring", False)
            ):
                raise RuntimeError(
                    "delta_omega_rf can not be changed while the ring has "
                    "more than one RF station: the cavity-feedback reference "
                    "tracking spans the other stations' sections, so any "
                    "change during the run is effectively mid-turn and would "
                    "be applied inconsistently across segments. Configure "
                    "delta_omega_rf before run_simulation()."
                )
            warnings.warn(
                "delta_omega_rf changed after initialisation; the cavity "
                "feedback samples it once per turn and treats it as constant "
                "within a turn's tracking. Update it at most once per turn "
                "(e.g. from a slow frequency loop), never mid-turn.",
                stacklevel=2,
            )
        self._delta_omega_rf = value

    @property
    def phi_rf(self) -> NumpyArray | float:
        """
        RF angular phase.

        This might be altered by detuning/feedbacks.

        Returns
        -------
        phi_rf
            Angular rf phase, potentially with feedback corrections.

        Notes
        -----
        `phi_rf` can not be set, use `phi_rf_design` instead! The three
        terms are the design phase, the kick clock accumulated from
        ``delta_omega_rf`` and the per-station phase-loop offset
        ``phi_rf_loop``; the latter two are exactly ``0.0`` unless a
        feedback writes them, so the sum is then the design phase to the
        bit.
        """
        return self.phi_rf_design + self.delta_phi_rf + self.phi_rf_loop

    @phi_rf.setter
    def phi_rf(self, _) -> None:
        raise AttributeError(
            "`phi_rf` can not be set, use `phi_rf_design` instead!"
        )

    def on_init_simulation(self, simulation: Simulation, **kwargs) -> None:
        """
        Lateinit method when `simulation.__init__` is called.

        Parameters
        ----------
        simulation
            `Simulation` context manager.
        **kwargs
            Configure parameters collected by the MRO chain.
        """
        super().on_init_simulation(simulation=simulation, **kwargs)

        if (self.voltage is None) and "voltage" not in self.schedules:
            raise ValueError(
                f"You need to define `voltage` for '{self.name}' via "
                f"`.voltage=...` or `.schedule(attribute='voltage', value=...)`"
            )
        if (
            self.phi_rf_design is None
        ) and "phi_rf_design" not in self.schedules:
            raise ValueError(
                f"You need to define `phi_rf_design` for '{self.name}' via "
                f"`.phi_rf_design=...` or `.schedule(attribute='phi_rf_design', value=...)`"
            )
        if (self.harmonic is None) and "harmonic" not in self.schedules:
            raise ValueError(
                f"You need to define `harmonic` for '{self.name}' via "
                f"`.harmonic=...` or `.schedule(attribute='harmonic', value=...)`"
            )

    @requires(["BeamBaseClass"])
    def on_run_simulation(
        self,
        simulation: Simulation,
        beam: BeamBaseClass,
        n_turns: int,
        **kwargs: dict[str, Any],
    ) -> None:
        """
        Lateinit method when `simulation.run_simulation` is called.

        Parameters
        ----------
        simulation
            `Simulation` context manager.
        beam
            Simulation `Beam` object.
        n_turns
            Number of turns to simulate.
        **kwargs
            Simulation-extracted kwargs collected by the MRO chain.

        Raises
        ------
        TypeError
            If `beam` is a ``ProbeBeam`` and this station carries a cavity
            feedback; see ``_refuse_probe_beam_through_cavity_feedback``.
        """
        # First, so that a refused run leaves no run-start state behind.
        self._refuse_probe_beam_through_cavity_feedback(beam=beam)
        super().on_run_simulation(simulation, beam, n_turns, **kwargs)
        self._update_n_rf_stations_in_ring(simulation)
        self._update_beam_feedback_presence(simulation)
        self._delta_omega_rf_preset = bool(np.any(self.delta_omega_rf != 0))

    def _refuse_probe_beam_through_cavity_feedback(
        self, beam: BeamBaseClass
    ) -> None:
        """
        Refuse a probe beam if this station carries a cavity feedback.

        Parameters
        ----------
        beam
            Beam about to be run or tracked through this station.

        Raises
        ------
        TypeError
            If `beam` is a ``ProbeBeam`` and any slot of
            ``cavity_feedback_list`` holds a cavity feedback.

        Notes
        -----
        A cavity feedback computes the gap voltage from the beam it tracks,
        while a probe beam is a test particle set that loads nothing, so
        there is no voltage the probe could meaningfully be kicked with.
        Skipping the feedback for the probe is no way out: the kick would
        still be built from the feedback's corrections, either left behind
        by another beam's passage (silently wrong) or still ``None`` on a
        first passage.

        Checked in two places. At run start (``on_run_simulation``), so
        that ``run_simulation`` fails before any element has tracked the
        probe -- but that hook only sees the first beam of a run. And on
        every passage (``_track``), which also covers the second beam of a
        two-beam run, a direct ``track`` call and a ``mainloop`` driven
        without ``finalize``. Each is one type check per station passage,
        not per macroparticle.

        A station without a cavity feedback accepts a probe beam unchanged.
        A beam feedback (phase or radial loop) is not a cavity feedback and
        does not trigger this refusal.
        """
        if isinstance(beam, ProbeBeam) and self.any_feedback_not_none:
            raise TypeError(
                "A ProbeBeam cannot be tracked through a cavity feedback, "
                f"but RF station '{self.name}' (section "
                f"{self.section_index}) carries one. A cavity feedback "
                "computes the gap voltage from the beam it tracks, and a "
                "probe beam is a test particle set that loads nothing. "
                "Track probe beams (as Simulation.get_potential_well_empiric, "
                "Simulation.get_drift_term_empiric and SemiEmpiricMatcher do "
                "internally) on a ring whose RF stations are built without a "
                "cavity feedback, e.g. a feedback-free twin of the lattice."
            )

    def _update_beam_feedback_presence(self, simulation: Simulation) -> None:
        """
        Detect whether any beam feedback (phase loop) exists in the simulation.

        Called at run start. A beam feedback is the only supported runtime
        writer of ``delta_omega_rf``, so its presence decides whether the
        phase-slip clock has to follow every passage even while the offset is
        still zero (see the gate in ``_track``). Both wirings are detected:
        beam feedbacks placed as ring elements and beam feedbacks attached to
        any RF station.

        Parameters
        ----------
        simulation
            `Simulation` context manager providing the ring.
        """
        # Runtime import, mirroring attach_beam_feedback (avoids the cyclic
        # import of the experimental feedback module at class-definition time).
        from blond.physics.feedbacks.beam_feedback import (
            BeamFeedbackBase,
        )

        stations = simulation.ring.elements.get_elements(RFStationBaseClass)
        self._beam_feedback_in_simulation = bool(
            simulation.ring.elements.get_elements(BeamFeedbackBase)
        ) or any(station._beam_feedback is not None for station in stations)

    def _update_n_rf_stations_in_ring(self, simulation: Simulation) -> None:
        """
        Count the RF stations in the ring and arm the delta_omega_rf guard.

        Called at run start. The ``delta_omega_rf`` setter raises on a
        change only when the ring holds more than one RF station *and* at
        least one of them carries a cavity feedback (see its docstring):
        it is that feedback's reference tracking, spanning the other
        stations' sections, that a mid-run change would break. Both facts
        are collected here, in one walk of the ring.

        Parameters
        ----------
        simulation
            `Simulation` context manager providing the ring.
        """
        stations = simulation.ring.elements.get_elements(RFStationBaseClass)
        self._n_rf_stations_in_ring = len(stations)
        self._cavity_feedback_in_ring = any(
            station.any_feedback_not_none for station in stations
        )

    def configure_run(
        self,
        *,
        beam: BeamBaseClass,
        n_turns: int,
        **kwargs: dict[str, Any],
    ) -> None:
        """
        Update design RF frequencies and phases from the beam reference.

        Parameters
        ----------
        beam
            The beam being simulated; provides ``beam.reference``.
        n_turns
            Number of turns for this run.
        **kwargs
            Simulation-extracted values; passed to the next MRO level.
        """
        super().configure_run(beam=beam, n_turns=n_turns, **kwargs)
        self._update_reference_based_attributes(reference=beam.reference)

    @abstractmethod  # pragma: no cover
    def get_main_harmonic(self) -> float:
        """
        Return the harmonic number of the main harmonic.

        Returns
        -------
        main_harmonic
            Harmonic number of the main harmonic.
        """
        pass

    @abstractmethod  # pragma: no cover
    def get_main_harmonic_voltage(self) -> float:
        """
        Return the voltage of the main harmonic, in [V].

        Returns
        -------
        main_harmonic_voltage
            Voltage of the main harmonic, in [V].
        """
        pass

    @abstractmethod  # pragma: no cover
    def get_main_harmonic_phi_rf(self) -> float:
        """
        Return the phi_rf of the main harmonic, in [rad].

        Returns
        -------
        main_harmonic_phi_rf
            The phi_rf of the main harmonic, in [rad].
        """
        pass

    @abstractmethod  # pragma: no cover
    def calc_main_harmonic_omega_rf_design(
        self,
        beam_beta: float,
        ring_circumference: float,
    ) -> float:
        """
        Calculate the omega_rf of the main harmonic, in [rad/s].

        Parameters
        ----------
        beam_beta
            Relativistic beta of the beam.
        ring_circumference
            Ring circumference, in [m].

        Returns
        -------
        main_harmonic_omega_rf
            The omega_rf of the main harmonic, in [rad/s].
        """
        pass

    @abstractmethod  # pragma: no cover
    def get_main_harmonic_omega_rf(self) -> float:
        """
        Return the omega_rf of the main harmonic, in [rad/s].

        Returns
        -------
        main_harmonic_omega_rf
            The omega_rf of the main harmonic, in [rad/s].
        """
        pass

    @abstractmethod  # pragma: no cover
    def get_main_harmonic_omega_rf_design(self) -> float:
        """
        Return the omega_rf_design of the main harmonic, in [rad/s].

        Returns
        -------
        main_harmonic_omega_rf_design
            The omega_rf_design of the main harmonic, in [rad/s].
        """
        pass

    @abstractmethod  # pragma: no cover
    def get_main_harmonic_cavity_feedback(self) -> LocalFeedback:
        """
        Return the LocalFeedback acting on the main harmonic.

        Returns
        -------
        main_harmonic_cavity_feedback
            The cavity feedback of the main harmonic, if it exists.
        """
        pass

    def _get_gap_voltage_per_harmonic(
        self,
        ts: NumpyArray,
        harmonic_index: int | None = None,
        phase_offsets: NumpyArray | float = 0.0,
        voltage_correction_factors: NumpyArray | float = 1.0,
    ) -> NumpyArray:
        """
        Calculate voltage of RF station for current parameters.

        Parameters
        ----------
        ts
            Time array, in [s] to calculate voltage.
        harmonic_index
            Harmonic index to use, default is None, which will use the full array/float.
        phase_offsets
            Absolute Phase offset array, in [rad/s].
        voltage_correction_factors
            Relative voltage correction factors, in [1].

        Returns
        -------
        gap_voltage_per_harmonic
            RF station voltage in [V] at time `ts`.

        Notes
        -----
        This function is intended for small `ts` arrays
        and not executed in parallel.
        """
        if harmonic_index is None and not isinstance(self.phi_rf, float):
            raise ValueError(
                "If no `harmonic_index` is provided, `phi_rf` needs to be a float."
            )

        if not np.isscalar(ts):
            ts = backend.array(ts, copy=False)
        if not np.isscalar(phase_offsets):
            phase_offsets = backend.array(phase_offsets)
        if not np.isscalar(voltage_correction_factors):
            voltage_correction_factors = backend.array(
                voltage_correction_factors
            )

        phi_rf = (
            self.phi_rf[harmonic_index]
            if isinstance(self, MultiHarmonicRFStation)
            else self.phi_rf
        )
        omega_rf = (
            self.omega_rf[harmonic_index]
            if isinstance(self, MultiHarmonicRFStation)
            else self.omega_rf
        )
        voltage = (
            self.voltage[harmonic_index]
            if isinstance(self, MultiHarmonicRFStation)
            else self.voltage
        )
        gap_voltage = (
            voltage
            * voltage_correction_factors
            * backend.sin(omega_rf * ts + phi_rf + phase_offsets)
        )
        return backend.array(gap_voltage, backend.float)

    def calc_main_harmonic_t_rf(
        self, beam_beta: float, ring_circumference: float
    ) -> float:
        """
        Calculate the t_rf of the main harmonic, in [s].

        Parameters
        ----------
        beam_beta
            Relativistic beta of the beam.
        ring_circumference
            Ring circumference, in [m].

        Returns
        -------
        main_harmonic_t_rf
            The t_rf of the main harmonic, in [s].
        """
        return (2 * np.pi) / self.calc_main_harmonic_omega_rf_design(
            beam_beta, ring_circumference
        )

    def attach_beam_feedback(self, beam_feedback: BeamFeedbackBase):
        """
        Attach beam feedback to the RF station after initialization.

        Parameters
        ----------
        beam_feedback
            Beam feedback to be attached to the RF station.
        """
        from blond.physics.feedbacks.beam_feedback import (
            BeamFeedbackBase,
        )

        if isinstance(beam_feedback, BeamFeedbackBase):
            self._beam_feedback = beam_feedback
        else:
            raise TypeError(f"{type(beam_feedback)=}")

    @staticmethod
    def _set_feedback_harmonic_index_from_slot(
        cavity_feedback: LocalFeedback,
        slot: int,
    ) -> None:
        """
        Overwrite a feedback's ``harmonic_index`` with its list slot.

        The station applies each feedback's corrections at the feedback's
        position in ``cavity_feedback_list``, while a feedback computes
        them from the RF parameters at its own ``harmonic_index``. A
        disagreement would apply corrections derived from harmonic A to
        harmonic B: no crash, wrong physics. The slot is authoritative:
        writing it onto the feedback makes a disagreement impossible
        through the attach path (a ``cavity_feedback_list`` mutated
        directly afterwards is still caught at run start, see
        ``_validate_multi_harmonic_slot`` on the feedback). Duck-typed
        feedbacks that never declare a ``harmonic_index`` are left
        untouched -- nothing is grafted onto them.

        Parameters
        ----------
        cavity_feedback
            Feedback about to be placed in ``cavity_feedback_list``.
        slot
            Index of ``cavity_feedback_list`` it is placed at.
        """
        if hasattr(cavity_feedback, "harmonic_index"):
            cavity_feedback.harmonic_index = slot

    def attach_cavity_feedback(  # noqa: PLR0912
        self,
        cavity_feedback: LocalFeedback | list[LocalFeedback | None],
        harmonic_index: int | None = None,
    ):
        """
        Attach cavity feedback to the RF station after initialization.

        The slot is authoritative for the attached feedback's
        ``harmonic_index``: placing a feedback SETS its
        ``harmonic_index`` to the slot it occupies -- the
        ``harmonic_index`` argument for a single feedback, its list
        position for a list -- silently overriding any value given at
        feedback construction. Feedbacks that never declare a
        ``harmonic_index`` attribute are attached untouched.

        Parameters
        ----------
        cavity_feedback
            For multi-harmonic cavities this needs to be a list with
            the same length as `n_rf`. Any number of elements in this list can be None.
            For a single-harmonic cavity either a list of length
            one or a LocalFeedback object can be provided.
        harmonic_index
            Slot of ``cavity_feedback_list`` at which to place the
            provided feedback. This needs to be provided for
            multiharmonic cavities, where a single LocalFeedback is
            provided. ``int``, ``np.integer`` and integral ``float``
            are accepted; a fractional value is rejected -- a harmonic
            index is a list slot, not a physical quantity to be
            rounded.

        Raises
        ------
        ValueError
            If the requested slot does not exist (out of range), or if
            ``harmonic_index`` is a fractional float.
        TypeError
            If ``harmonic_index`` is not a number, or a list entry is
            neither a ``LocalFeedback`` nor None.
        """
        if isinstance(cavity_feedback, LocalFeedback):
            if harmonic_index is None:
                if self._n_rf == 1:
                    harmonic_index = 0
                else:
                    raise ValueError(
                        "If a single feedback is provided, the harmonic_index needs to be provided as well."
                    )
            harmonic_index = _coerce_harmonic_index(harmonic_index)

            if harmonic_index > self._n_rf - 1:
                raise ValueError(
                    "Harmonic index must be less than the number of RF stations."
                )
            if harmonic_index < 0:
                # A negative index passes the check above and addresses a
                # slot from the END of the list, i.e. silently the wrong
                # harmonic.
                raise ValueError(
                    f"{harmonic_index=} must not be negative, "
                    "cavity_feedback_list has no such slot."
                )

            self._set_feedback_harmonic_index_from_slot(
                cavity_feedback=cavity_feedback, slot=harmonic_index
            )
            cavity_feedback.set_parent_rf_station(rf_station=self)  # type: ignore
            self.cavity_feedback_list[harmonic_index] = cavity_feedback

        elif isinstance(cavity_feedback, list):
            if len(cavity_feedback) != self._n_rf:
                raise ValueError(
                    f"Provided list has incorrect length, must be {self._n_rf=} but was {len(cavity_feedback)=}."
                )

            if harmonic_index is not None:
                warnings.warn(
                    "Given harmonic_index will be ignored since a list was provided.",
                    UserWarning,
                    stacklevel=2,
                )

            for slot, feedback in enumerate(cavity_feedback):
                if isinstance(feedback, LocalFeedback):
                    self._set_feedback_harmonic_index_from_slot(
                        cavity_feedback=feedback, slot=slot
                    )
                    feedback.set_parent_rf_station(rf_station=self)  # type: ignore
                elif feedback is None:
                    pass
                else:
                    raise TypeError(f"{type(feedback)=}")
            if self.any_feedback_not_none:
                warnings.warn(
                    "Already present cavity feedbacks are being overridden.",
                    UserWarning,
                    stacklevel=1,
                )
            self.cavity_feedback_list = list(cavity_feedback)
        else:
            raise TypeError(f"Invalid input type {type(cavity_feedback)=}")

    def calc_synchrotron_tune_main_harmonic(
        self,
        beam: BeamBaseClass,
        phi_s: float | None = None,
        eta_0: float | None = None,
    ):
        """
        Function calculating the turn-by-turn synchrotron tune.

        The calculation assumes a single-harmonic RF system and no intensity
        effects.

        Parameters
        ----------
        beam
            Beam class to interact with this element.
        phi_s
            Synchronous phase, in [rad]. Will be calculated if not provided.
        eta_0
            First order slippage factor, in []. Will be calculated if not provided.

        Returns
        -------
        Q_s
            Synchrotron tune.
        """
        if eta_0 is None:
            eta_0 = self._ring.calc_average_eta_0(beam.reference.gamma)

        if phi_s is None:
            phi_s = self.calc_phi_s_main_harmonic(beam)

        from blond.acc_math.analytic.hamilton import (
            calc_synchrotron_tune_single_harmonic,
        )

        # Direction-signed charge for consistency with phi_s (see
        # calc_phi_s_main_harmonic); the tune itself is sign-robust
        # (calc_synchrotron_tune_single_harmonic uses |charge| and
        # |cos(phi_s)|), so this is a consistency choice, not a value change.
        Q_s0 = calc_synchrotron_tune_single_harmonic(
            charge=beam.signed_charge_with_direction(),
            voltage=self.get_main_harmonic_voltage(),
            beta=beam.reference.beta,
            energy=beam.reference.total_energy,
            phi_s=phi_s,
            harmonic=self.get_main_harmonic(),
            eta_0=eta_0,
        )

        return Q_s0

    def calc_phi_s_main_harmonic(self, beam: BeamBaseClass) -> float:
        """
        Calculate the main harmonic synchronous phase.

        Parameters
        ----------
        beam
            Beam class to interact with this element.

        Returns
        -------
        phi_s_main_harmonic
            Synchronous phase for the current RF parameters, in [rad].
        """
        # TODO rewrite for efficiency
        if self._magnetic_cycle is None:
            raise ValueError(
                "Synchronous phase requires a `magnetic_cycle`; this RF station "
                "was created via `headless(...)` without one "
                "(`magnetic_cycle=None`)."
            )
        target_total_energy = self._magnetic_cycle.get_target_total_energy(
            turn_i=(
                self._turn_counter.value
                if self._turn_counter is not None
                else None
            ),
            section_i=(
                self.section_index
                if not beam.is_counter_rotating
                else len(self._ring.section_lengths) - self.section_index - 1
            ),
            reference_time=float(beam.reference.time),
            particle_type=beam.particle_type,
        )
        # The live reference gives the design gain only while this station
        # has NOT yet moved the reference on this turn -- afterwards
        # ``target - reference.total_energy`` is zero and the ledger has been
        # consumed, so the live expression would report a stationary bucket on
        # a ramping machine. Reuse what `track_reference` already computed for
        # this turn, so a phi_s query is order-independent and always agrees
        # with :attr:`design_energy_gain`.
        cached_reference = (
            self._last_design_energy_gain_reference()
            if self._last_design_energy_gain_reference is not None
            else None
        )
        already_tracked_this_turn = (
            self._last_design_energy_gain is not None
            and self._turn_counter is not None
            and self._last_design_energy_gain_turn == self._turn_counter.value
            and cached_reference is beam.reference
        )
        if already_tracked_this_turn:
            reference_energy_change = float(self._last_design_energy_gain)
        else:
            reference_energy_change = (
                target_total_energy
                - beam.reference.total_energy
                + beam.reference.pending_rf_energy_gain
            )
        if self._ring.radiation_integrals is not None:
            energy_loss_per_turn = calculate_energy_loss_per_turn(
                energy=target_total_energy,
                radiation_integrals=self._ring.radiation_integrals,
                particle_type=beam.particle_type,
            )
            reference_energy_change = (
                reference_energy_change + energy_loss_per_turn
            )

        # Direction-signed charge, matching the tracking kick
        # (signed_charge_with_direction, cavities.py kicks): a
        # counter-rotating mu- beam is accelerated as if effective +1, so its
        # analytic phi_s must use the same effective charge to mirror the
        # co-rotating mu+ beam. Equals the raw charge for co-rotating beams.
        phi_s = calc_phi_s_single_harmonic(
            charge=beam.signed_charge_with_direction(),
            voltage=float(self.get_main_harmonic_voltage()),
            energy_gain=reference_energy_change,
            above_transition=not self._ring.is_below_transition(beam=beam),
        )

        return phi_s

    def get_main_harmonic_t_rf(
        self,
    ) -> float:
        """
        Return the t_rf of the main harmonic, in [s].

        Returns
        -------
        main_harmonic_t_rf
            The t_rf of the main harmonic, in [s].
        """
        return (2 * np.pi) / self.get_main_harmonic_omega_rf()

    @property  # as readonly attributes
    def n_rf(self) -> int:
        """
        Number of different rf waves for interaction.

        Returns
        -------
        n_rf
            Number of different rf waves.
        """
        return self._n_rf

    def _update_reference_based_attributes(
        self, reference: ReferenceCoordinates
    ) -> None:
        """
        Update internal data based on the tracked beam.

        Parameters
        ----------
        reference
            Reference to update the attributes from.
        """
        assert self._ring is not None, (
            "Not available before instancing ``Simulation(...)``"
        )
        self.omega_rf_design = self.calc_omega_rf_design(
            beam_beta=reference.beta,
            ring_circumference=self._ring.circumference,
        )

    def _track(self, beam: BeamBaseClass) -> None:
        """
        Main simulation routine to be called in the mainloop.

        Parameters
        ----------
        beam
            Beam class to interact with this element.

        Raises
        ------
        TypeError
            If `beam` is a ``ProbeBeam`` and this station carries a cavity
            feedback; see ``_refuse_probe_beam_through_cavity_feedback``.
        """
        # Before the beam, the schedules or any feedback are touched.
        self._refuse_probe_beam_through_cavity_feedback(beam=beam)
        # Before the cavity feedback reads the clock below.
        self._arm_phase_slip_clock_for_preset_offset(beam=beam)
        super()._track(beam=beam)

        # Correction from cavity loop (which also clocks the station's
        # phase loop, if any, and writes ``phi_rf_loop`` from it)
        if self.any_feedback_not_none:
            for feedback in self.cavity_feedback_list:
                if feedback is not None:
                    feedback.track(beam=beam)

        if self._local_wakefield is not None:
            self._local_wakefield.track(beam=beam)

        # Accumulate the delta_omega_rf phase slip of the revolution that just
        # completed. This must stay *here* (end of the station track, before
        # any beam-feedback ring element behind the station updates
        # delta_omega_rf for the next revolution), so the currently active
        # offset is paired with the revolution it acted on -- a blond2-era
        # convention the mucol carrier-slip machinery is built on.
        # With a beam feedback in the simulation the clock must follow every
        # passage even while the offset is still zero -- otherwise the first
        # revolution after the loop switches the offset on would be lost (or
        # span a stale gap), shifting the loop transient by one turn. Without
        # one, only a static nonzero offset can produce a slip; a simulation
        # with neither skips the bookkeeping entirely.
        if self._beam_feedback_in_simulation or np.any(
            self.delta_omega_rf != 0
        ):
            self._update_delta_phi_rf_from_beam_feedback(
                reference_time=beam.reference.time
            )

    def _track_interp(
        self,
        beam: BeamBaseClass,
        reference_energy_change: float,
        time_axis: NumpyArray | CupyArray,
        voltage: NumpyArray | CupyArray,
        sparse_metadata: dict | None = None,
    ):
        self._warn_once_if_beam_leaves_interpolation_window(
            beam=beam, time_axis=time_axis
        )
        if self._delayed_kick is not None:
            self._delayed_kick.register(
                time_axis=time_axis,
                voltage=voltage - reference_energy_change,
                sparse_metadata=sparse_metadata,
            )
        else:
            backend.specials.kick_interpolated(
                dt=beam.read_partial_dt(),
                dE=beam.write_partial_dE(),
                voltage=backend.array(voltage, dtype=backend.float),
                bin_centers=backend.array(time_axis, dtype=backend.float),
                charge=beam.signed_charge_with_direction(),
                acceleration_kick=-reference_energy_change,  # Mind the minus!
                **(sparse_metadata or {}),
            )

    def _warn_once_if_beam_leaves_interpolation_window(
        self,
        beam: BeamBaseClass,
        time_axis: NumpyArray | CupyArray,
    ) -> None:
        """
        Report, once, particles the interpolated kick cannot reach.

        Parameters
        ----------
        beam
            Beam about to be kicked.
        time_axis
            Bin centres the voltage is interpolated on [s].

        Warns
        -----
        UserWarning
            If any macroparticle lies outside ``time_axis``.

        Notes
        -----
        ``kick_interpolated`` only interpolates the RF voltage for a particle
        whose bin index lands in ``[0, n_slices - 1)``. A particle outside
        that window still receives ``acceleration_kick`` (every backend
        applies it to the whole beam) but no RF voltage.

        Mind the direction: ``dE`` is a deviation from the moving
        reference and the kick applies ``V sin(...) -
        reference_energy_change``. Without the RF term such a particle's
        ``dE`` drops by the design energy gain on every passage: its
        absolute energy stays where it was while the reference moves on,
        so it falls behind the ramp. Its trajectory past that point is not
        physical, so statistics computed over it are model artefacts.

        The exact (non-interpolated) kick has no window and applies both
        terms to every particle, so switching paths silently changes what
        happens to the tails.

        That behaviour is deliberate and is NOT corrected here; this only
        makes it visible. Reported once per station, because it is a
        property of the geometry rather than of a particular turn, and a
        per-turn repeat would drown the log.

        Cost: two reductions over ``dt`` per call while the beam still fits
        (no allocation, so it is cheap on GPU too), and nothing at all once
        the warning has fired. Deliberately in this wrapper and not in the
        kernel -- the per-particle loops stay guard-free by design.
        """
        if self._interp_window_warning_issued:
            return
        # A window needs two bin centres before it has any extent.
        minimum_bin_centres = 2
        if beam.common_array_size == 0 or len(time_axis) < minimum_bin_centres:
            return

        dt = beam.read_partial_dt()
        window_start = float(time_axis[0])
        window_stop = float(time_axis[-1])
        if (
            float(backend.min(dt)) >= window_start
            and float(backend.max(dt)) < window_stop
        ):
            return

        # Rare path: only now is it worth an O(N) count for the message.
        outside = int(backend.sum((dt < window_start) | (dt >= window_stop)))
        self._interp_window_warning_issued = True
        warnings.warn(
            f"{outside} of {beam.common_array_size} macroparticles are "
            f"outside the interpolation window "
            f"[{window_start:.6e}, {window_stop:.6e}) s of the RF station "
            f"in section {self.section_index}. The interpolated kick gives "
            "them no RF voltage, only the acceleration term: because dE is "
            "a deviation from the moving reference, their dE drops by the "
            "design energy gain on every passage, so they fall behind the "
            "ramp. Their subsequent trajectories are model artefacts, so "
            "any statistic computed over them (RMS bunch length, energy "
            "spread, emittance) is not physical. Widen the profile window "
            "if those particles matter; a station with no cavity feedback "
            "and no delayed kick takes the exact kick, which has no window. "
            "Reported once per RF station.",
            stacklevel=3,
        )

    def _arm_phase_slip_clock_for_preset_offset(
        self, beam: BeamBaseClass
    ) -> None:
        """
        Arm the phase-slip clock one revolution before the first passage.

        Only for a ``delta_omega_rf`` that was already nonzero when the run
        started. That offset has acted for the revolution before the first
        passage as well, so the clock starts one revolution period earlier,
        and the slip of the first revolution is counted: the kick of turn
        ``n`` then slips by ``n`` revolutions, as on ``blonder``. Arming the
        clock at the first passage instead lost that revolution for the
        whole run.

        An offset that is still zero at run start -- the case of a beam
        feedback switching it on -- leaves the clock to be armed at the
        first passage as before, so a beam-feedback run is unchanged.

        Parameters
        ----------
        beam
            Beam about to be tracked; its reference gives the passage time
            and the revolution period.
        """
        if (
            not self._delta_omega_rf_preset
            or self._last_reference_time_phase_slip is not None
            or self._ring is None
        ):
            return
        revolution_period = self._ring.circumference / beam.reference.velocity
        self._last_reference_time_phase_slip = (
            beam.reference.time - revolution_period
        )

    def _update_delta_phi_rf_from_beam_feedback(
        self, reference_time: float
    ) -> None:
        r"""
        Accumulate the RF phase slip caused by ``delta_omega_rf``.

        A frequency offset :math:`\delta\omega` slips the RF phase by
        :math:`\delta\omega \cdot \Delta t` between two beam passages, where
        :math:`\Delta t` is the *actually elapsed* reference time. Integrating
        the elapsed time directly is exact under acceleration and per station
        -- unlike the former per-turn lump
        ``2 pi harmonic delta_omega_rf / omega_rf_design``, which had to
        predict the coming revolution period from a design frequency whose
        reference state belongs to the wrong turn (it is not yet tracked when
        the increment is computed), so its error integrated over a ramp.

        Called at the *end* of each station ``_track`` -- the same moment the
        former lump was added, and deliberately so: a beam-feedback (phase
        loop) placed behind the station in the ring writes ``delta_omega_rf``
        *after* the station tracks, so sampling the offset here pairs the
        currently active value with the revolution it actually acted on (a
        blond2-era convention the mucol carrier-slip machinery is built
        on). The accumulated offset
        is copied into ``delta_phi_rf`` at the start of the *next* turn's
        ``_track``. Without an earlier tick the first passage only
        initialises the clock. An offset that was already nonzero at run
        start gets that earlier tick, one revolution before the first
        passage, from ``_arm_phase_slip_clock_for_preset_offset``, so its
        first revolution is counted. The clock also advances while
        ``delta_omega_rf == 0``, so an offset switched on later accumulates
        only from the most recent passage. The caller (``_track``) only
        invokes this when a beam feedback exists in the simulation or the
        offset is nonzero -- with neither, no slip can ever arise and the
        bookkeeping is skipped.

        Parameters
        ----------
        reference_time
            Beam reference time [s] at the current station passage.
        """
        if self._last_reference_time_phase_slip is not None:
            self.phase_correction_frequency_offset = (
                self.phase_correction_frequency_offset
                + self.delta_omega_rf
                * (reference_time - self._last_reference_time_phase_slip)
            )
        self._last_reference_time_phase_slip = reference_time

    def track_reference(
        self,
        reference: ReferenceCoordinates,
        is_counter_rotating: bool = False,
    ) -> float:
        """
        Update the coordinates of the reference coordinate system.

        Parameters
        ----------
        reference
            The object that holds the reference time [s] and total energy [eV].
        is_counter_rotating
            Whether the beam is counter rotating or not.

        Returns
        -------
        reference_energy_change
            Change of reference energy [eV].
        """
        # set design omega etc. for this turn (independent of the energy program)
        self._update_reference_based_attributes(reference=reference)

        # No energy program (e.g. created via ``headless(magnetic_cycle=None)``,
        # or an external code such as xsuite owns the reference): the reference
        # is left untouched and no acceleration kick is applied.
        if self._magnetic_cycle is None:
            self._last_reference_energy_change = 0.0
            self._last_design_energy_gain = 0.0
            self._last_design_energy_gain_turn = (
                self._turn_counter.value
                if self._turn_counter is not None
                else None
            )
            self._last_design_energy_gain_reference = weakref.ref(reference)
            return 0.0

        target_total_energy = self._magnetic_cycle.get_target_total_energy(
            turn_i=(
                self._turn_counter.value
                if self._turn_counter is not None
                else None
            ),
            section_i=(
                self.section_index
                if not is_counter_rotating
                else len(self._ring.section_lengths) - self.section_index - 1
            ),
            reference_time=reference.time,
            particle_type=reference.particle_type,
        )
        reference_energy_change = target_total_energy - reference.total_energy
        reference.total_energy = target_total_energy
        self._last_reference_energy_change = reference_energy_change
        # Add back whatever a reframing element upstream already applied,
        # then clear the ledger so the next station on this turn only gets
        # its own section's share.
        self._last_design_energy_gain = float(
            reference_energy_change + reference.take_pending_rf_energy_gain()
        )
        self._last_design_energy_gain_turn = (
            self._turn_counter.value
            if self._turn_counter is not None
            else None
        )
        self._last_design_energy_gain_reference = weakref.ref(reference)
        return reference_energy_change

    def calc_omega_rf_design(
        self,
        beam_beta: float,
        ring_circumference: float,
    ) -> float | NumpyArray:
        """
        Calculate angular frequency of RF station, in [rad/s].

        Parameters
        ----------
        beam_beta
            Beam reference fraction of speed of light (v/c0).
        ring_circumference
            Reference synchrotron circumference, in [m].

        Returns
        -------
        omega
            Angular frequency (2 PI f) of RF station, in [rad/s].
        """
        return self.harmonic * float(TWOPI_C0 * beam_beta / ring_circumference)

    def info_string(self, prefix="") -> str:
        """
        Inform that the feedback/wakefield is also executed within the track method.

        Parameters
        ----------
        prefix
            Prefix to add to the output string.

        Returns
        -------
        string
            Information string.
        """
        content = ""
        if self.any_feedback_not_none:
            for feedback in self.cavity_feedback_list:
                if feedback is not None:
                    content += (
                        f"{feedback.info_string(prefix=prefix + ' ↓ ')}\n"
                    )

        if self._local_wakefield is not None:
            content += (
                f"{self._local_wakefield.info_string(prefix=prefix + ' ↓ ')}\n"
            )
        content += f"{super().info_string(prefix=prefix)}"
        return content


class SingleHarmonicRFStation(
    RFStationBaseClass,
    SupportsPooledInterpolationKickMixIn,
    HasSymbolicHamiltonian,
):
    r"""
    RF station with only one RF wave for beam interaction.

    The energy change is calculated as:

    .. math::
        dE = \left( n_\text{charge} \cdot V \cdot
        \sin\left(\omega_{\text{rf}} \cdot dt + \phi_{\text{rf}}
        \right) \right) + \Delta E_\text{reference}

    where :math:`\Delta E_\text{reference}` is the change of reference energy.

    Parameters
    ----------
    voltage
        RF station's effective voltage, in [V].
        Use ``rf_station.schedule("voltage", ...)`` to influence
        the parameter along the ramp.
    phi_rf
        RF station's design phase, in [rad].
        Use rf_station``.schedule("phi_rf_design", ...)`` to influence
        the parameter along the ramp.
    harmonic
        RF station's design harmonic [].
        Use ``rf_station.schedule("harmonic", ...)`` to influence
        the parameter along the ramp.
    section_index
        Section index to group elements into sections.
    local_wakefield
        Optional wakefield to interact with beam.
    cavity_feedback
        Optional cavity feedback to change cavity parameters.
    beam_feedback
        Optional beam feedback.
    name
        User given name of the element.
    delayed_kick
        The common interface to apply the kick later.
        `PooledInterpolationKick.track(...)` must be executed elsewhere.
    delayed_kick_time_axis
        The time axis along which to interpolate the kick.
        This impacts the accuracy and range of the RF kick.
        Must currently be uniformly spaced (e.g. the `hist_x` of a
        `StaticProfile`) -- `kick_interpolated`'s uniform-spacing
        guard raises `ValueError` on a gapped, multi-bucket-island
        array such as `EquidistantMultiProfile.hist_x`, since the
        sparse-profile metadata needed to resolve particles to their
        own bucket is not (yet) forwarded through this parameter.
    **kwargs
        Additional keyword arguments for method
        resolution order of inheriting elements.

    Examples
    --------
    Parameters can be scheduled along the simulation execution

    >>> import numpy as np
    >>> from blond import SingleHarmonicRFStation
    >>> rf_station = SingleHarmonicRFStation(...)
    >>> rf_station.schedule(attribute='phi_rf_design', value=np.array(...))
    """

    voltage: float | None
    phi_rf: float | None
    omega_rf: float | None

    def __init__(
        self,
        voltage: float | None = None,
        phi_rf: float | None = None,
        harmonic: float | None = None,
        section_index: int = 0,
        local_wakefield: WakeField | None = None,
        cavity_feedback: LocalFeedback
        | tuple[LocalFeedback, ...]
        | None = None,
        beam_feedback: BeamFeedbackBase | None = None,
        name: str | None = None,
        delayed_kick: PooledInterpolationKick | None = None,
        delayed_kick_time_axis: NumpyArray | CupyArray | None = None,
        **kwargs: dict[str, Any],  # for MRO of fused elements
    ):
        if voltage is not None:
            assert voltage >= 0, f"{voltage=}"
        if harmonic is not None:
            assert harmonic > 0, f"{harmonic=}"

        super().__init__(
            n_rf=1,
            section_index=section_index,
            local_wakefield=local_wakefield,
            cavity_feedback=cavity_feedback,
            beam_feedback=beam_feedback,
            name=name,
            delayed_kick=delayed_kick,
            delayed_kick_time_axis=delayed_kick_time_axis,
            **kwargs,  # for MRO of fused elements
        )

        self.voltage: float | None = voltage
        self.phi_rf_design: float | None = phi_rf
        self.harmonic: float | None = harmonic

        self.delta_phi_rf: float = 0.0
        self.delta_omega_rf: float = 0.0
        self.phase_correction_frequency_offset: float = 0.0

        if self._delayed_kick is not None and self.any_feedback_not_none:
            assert delayed_kick_time_axis is None, (
                f"Got {delayed_kick_time_axis=}"
            )
        self._delayed_kick_time_axis = delayed_kick_time_axis

    def get_main_harmonic(self) -> float:
        """
        Return the harmonic number of the main harmonic.

        Returns
        -------
        main_harmonic
            Harmonic number of the main harmonic.
        """
        return self.harmonic

    def get_main_harmonic_voltage(self) -> float:
        """
        Return the voltage of the main harmonic, in [V].

        Returns
        -------
        main_harmonic_voltage
            Voltage of the main harmonic, in [V].
        """
        if self.any_feedback_not_none:
            warnings.warn(
                "`get_main_harmonic_voltage` returns unperturbed "
                "voltage, even though local feedbacks are active.",
                UserWarning,
                stacklevel=2,
            )
        return self.voltage

    def get_main_harmonic_phi_rf(self) -> float:
        """
        Return the phi_rf of the main harmonic, in [rad].

        Returns
        -------
        main_harmonic_phi_rf
            The phi_rf of the main harmonic, in [rad].
        """
        return self.phi_rf

    def calc_main_harmonic_omega_rf_design(
        self,
        beam_beta: float,
        ring_circumference: float,
    ) -> float:
        """
        Return the omega_rf of the main harmonic, in [rad/s].

        Parameters
        ----------
        beam_beta
            Relativistic beta of the beam.
        ring_circumference
            Ring circumference, in [m].

        Returns
        -------
        _main_harmonic_omega_rf
            The omega_rf of the main harmonic, in [rad/s].
        """
        return self.calc_omega_rf_design(
            beam_beta=beam_beta,
            ring_circumference=ring_circumference,
        )

    def get_main_harmonic_omega_rf(self) -> float:
        """
        Return the omega_rf of the main harmonic, in [rad/s].

        Returns
        -------
        main_harmonic_omega_rf
            The omega_rf of the main harmonic, in [rad/s].
        """
        return self.omega_rf

    def get_main_harmonic_omega_rf_design(self) -> float:
        """
        Return the omega_rf_design of the main harmonic, in [rad/s].

        Returns
        -------
        main_harmonic_omega_rf_design
            The omega_rf_design of the main harmonic, in [rad/s].
        """
        return self.omega_rf_design

    def get_main_harmonic_cavity_feedback(self) -> LocalFeedback:
        """
        Return the LocalFeedback acting on the main harmonic.

        Returns
        -------
        main_harmonic_cavity_feedback
            The cavity feedback of the main harmonic, if it exists.
        """
        return self.cavity_feedback_list[0]

    def calc_gap_voltage_without_feedbacks(
        self, ts: NumpyArray
    ) -> NumpyArray | CupyArray:
        """
        Calculate total gap voltage in the RF station.

        This function calculates the total gap voltage including
        both the beam-induced and generator-induced voltages inside the
        RF cavities of the RF station.

        Parameters
        ----------
        ts
            Time array at which to evaluate, in [s].

        Returns
        -------
        gap_voltage
            Gap voltage in [V] within the length of the profile.
        """
        gap_voltage = self._get_gap_voltage_per_harmonic(
            ts=ts,
            harmonic_index=None,
        )
        return gap_voltage

    def _track(self, beam: BeamBaseClass) -> None:
        """
        Main simulation routine to be called in the mainloop.

        Parameters
        ----------
        beam
            Beam class to interact with this element.
        """
        # Apply phase shift that was caused in last turn
        # to this turn before beam and cavity feedbacks get updated.
        self.delta_phi_rf = deepcopy(self.phase_correction_frequency_offset)
        # Looks different to B2, but is actually correct, since the accumulation
        # is done in the property phi_rf

        super()._track(beam=beam)

        reference = beam.reference
        reference_energy_change = self.track_reference(
            reference, beam.is_counter_rotating
        )

        if beam.common_array_size > 0:
            if self.any_feedback_not_none:
                voltage = backend.array(
                    self.calc_gap_voltage_with_feedbacks(), dtype=backend.float
                )
                time_axis = self.cavity_feedback_list[0].profile.hist_x
                sparse_metadata = (
                    self.cavity_feedback_list[0].profile.sparse_kick_metadata
                    if isinstance(
                        self.cavity_feedback_list[0].profile,
                        EquidistantMultiProfile,
                    )
                    else None
                )
                if self._delayed_kick is not None:
                    assert (
                        self._delayed_kick_time_axis is None
                    )  # in principle checked at init

                self._track_interp(
                    beam=beam,
                    reference_energy_change=reference_energy_change,
                    time_axis=time_axis,
                    voltage=voltage,
                    sparse_metadata=sparse_metadata,
                )
            elif self._delayed_kick is not None:
                assert self._delayed_kick_time_axis is not None

                time_axis = self._delayed_kick_time_axis
                voltage = self.calc_gap_voltage_without_feedbacks(ts=time_axis)
                self._track_interp(
                    beam=beam,
                    reference_energy_change=reference_energy_change,
                    time_axis=time_axis,
                    voltage=voltage,
                )
            else:
                # Also with a local wakefield: the RF kick stays exact.
                # Interpolating it on the wake's profile would add an
                # interpolation error, give no RF voltage outside the
                # profile window, and need the sparse-kick metadata on a
                # gapped multi-bunch profile.
                self._track_no_interp(
                    beam=beam,
                    reference_energy_change=reference_energy_change,
                )

    def _track_no_interp(
        self, beam: BeamBaseClass, reference_energy_change: float
    ):
        """
        Track without interpolation.

        Parameters
        ----------
        beam
            Beam class to interact with this element.
        reference_energy_change
            Update of the reference coordinate system, in [eV].
        """
        assert self.voltage is not None
        assert self.phi_rf is not None
        assert self.omega_rf is not None

        backend.specials.kick_single_harmonic(
            dt=beam.read_partial_dt(),
            dE=beam.write_partial_dE(),
            voltage=self.voltage,
            phi_rf=self.phi_rf,
            omega_rf=self.omega_rf,
            charge=beam.signed_charge_with_direction(),
            acceleration_kick=-reference_energy_change,  # Mind the minus!
        )

    def calc_gap_voltage_with_feedbacks(self):
        """
        Calculate total gap voltage in the RF station.

        This function calculates the total gap voltage including
        both the beam-induced and generator-induced voltages inside the
        RF cavities of the RF station.

        Returns
        -------
        gap_voltage
            Gap voltage in [V] within the length of the profile.
        """
        gap_voltage = self._get_gap_voltage_per_harmonic(
            ts=self.cavity_feedback_list[0].profile.hist_x,
            phase_offsets=self.cavity_feedback_list[0].phase_correction,
            voltage_correction_factors=self.cavity_feedback_list[
                0
            ].relative_voltage_correction,
        )

        return gap_voltage

    @staticmethod
    def headless(
        section_index: int,
        voltage: float,
        phi_rf: float,
        harmonic: float,
        circumference: float,
        beam_reference_beta: float,
        magnetic_cycle: MagneticCycleBase | None = None,
        local_wakefield: WakeField | None = None,
        cavity_feedback: LocalFeedback | None = None,
        delayed_kick: PooledInterpolationKick | None = None,
        delayed_kick_time_axis: NumpyArray | CupyArray | None = None,
        turn_counter: DynamicParameter | None = None,
    ) -> SingleHarmonicRFStation:
        """
        Initialize object without simulation context.

        Parameters
        ----------
        section_index
            Section index to group elements into sections.
        voltage
            RF station's effective voltage in [V].
        phi_rf
            RF station's design phase in [rad].
        harmonic
            RF station's design harmonic [].
        circumference
            Synchrotron circumference in [m].
        beam_reference_beta
            Beam velocity as a fraction of the speed of light [1].
        magnetic_cycle
            Energy program driving the reference-energy update.
            If ``None`` (default), no reference-energy update is performed:
            the beam reference is left untouched and only the RF kick is
            applied (e.g. a pure RF kick, or when an external code such as
            xsuite owns the reference). Pass a :class:`~blond.cycles.magnetic_cycle.MagneticCycleBase`
            (e.g. ``ConstantMagneticCycle(..., in_unit="total energy")``) to
            accelerate towards a target total energy.
        local_wakefield
            Optional wakefield to interact with beam.
        cavity_feedback
            Optional cavity feedback to change cavity parameters.
        delayed_kick
            The common interface to apply the kick later.
            `PooledInterpolationKick.track(...)` must be executed elsewhere.
        delayed_kick_time_axis
            The time axis along which to interpolate the kick.
            This impacts the accuracy and range of the RF kick.
            Must currently be uniformly spaced (e.g. the `hist_x` of
            a `StaticProfile`) -- `kick_interpolated`'s
            uniform-spacing guard raises `ValueError` on a gapped,
            multi-bucket-island array such as
            `EquidistantMultiProfile.hist_x`, since the sparse-profile
            metadata needed to resolve particles to their own bucket
            is not (yet) forwarded through this parameter.
        turn_counter
            Live turn counter; accessed as ``turn_counter.value`` each track call.

        Returns
        -------
        rf_station
            Initialized RF station object.
        """
        from types import SimpleNamespace

        single_harmonic_rf_station = SingleHarmonicRFStation(
            section_index=section_index,
            local_wakefield=local_wakefield,
            cavity_feedback=cavity_feedback,
            voltage=voltage,
            phi_rf=phi_rf,
            harmonic=harmonic,
            delayed_kick=delayed_kick,
            delayed_kick_time_axis=delayed_kick_time_axis,
        )

        single_harmonic_rf_station.configure(
            turn_counter=turn_counter,
            magnetic_cycle=magnetic_cycle,
            ring=SimpleNamespace(
                circumference=circumference,
                section_lengths=np.array([circumference]),
            ),
        )

        single_harmonic_rf_station.configure_run(
            beam=SimpleNamespace(
                reference=SimpleNamespace(beta=beam_reference_beta)
            ),
            n_turns=1,
        )
        return single_harmonic_rf_station

    def get_hamilton_symbolic(
        self, replace_symbols: bool = True
    ) -> sympy.Expr:
        r"""
        Return the partial Hamiltonian symbolic expression.

        The tracker applies the kick

        .. math::

            \Delta dE = q V \sin(\omega\, dt + \phi)
                        - \Delta E_\mathrm{ref},

        where :math:`\Delta E_\mathrm{ref}` is the change of reference
        total energy on this turn (the ``acceleration_kick``). Hamilton's
        equation :math:`\Delta dE = -\partial H/\partial dt` then gives

        .. math::

            H = \frac{q V}{\omega} \cos(\omega\, dt + \phi)
                + \Delta E_\mathrm{ref}\, dt.

        :math:`\Delta E_\mathrm{ref}` is the DESIGN energy gain of the
        most recent ``_track`` call (:attr:`design_energy_gain`), which
        includes any share a reframing element upstream already applied
        to the reference; it is zero before the first track and for
        non-accelerating cycles.

        Parameters
        ----------
        replace_symbols
            If ``True``, the according symbolic variables will be replaced by
            their current numeric value.

        Returns
        -------
        expression
            The symbolic expression.
        """
        dt = sympy.Symbol("dt", real=True)
        q = sympy.Symbol("q", real=True)
        if replace_symbols:
            assert self.voltage is not None
            assert self.omega_rf_design is not None
            assert self.phi_rf_design is not None

            V = float(self.voltage)
            omega = float(self.omega_rf_design)
            phi = float(self.phi_rf_design)

        else:
            V = sympy.Symbol("V")
            omega = sympy.Symbol("omega_rf", positive=True)
            phi = sympy.Symbol("phi_rf", real=True)

        return (
            q * V / omega * sympy.cos(omega * dt + phi)
            + float(self.design_energy_gain) * dt
        )


class MultiHarmonicRFStation(
    RFStationBaseClass,
    SupportsPooledInterpolationKickMixIn,
    HasSymbolicHamiltonian,
):
    r"""
    RF station with several RF wave for beam interaction.

    The energy change is calculated as:

    .. math::
        dE = \sum_{j} \left( n_\text{charge} \cdot V_j \cdot
        \sin\left(\omega_{\text{rf}, j} \cdot dt + \phi_{\text{rf}, j}\right)
        \right) + \Delta E_\text{reference}

    where :math:`\Delta E_\text{reference}` is the change of reference energy.

    Parameters
    ----------
    n_harmonics
        Number of different RF waves for interaction.
    main_harmonic_idx
        Index of the RF station's main harmonic.
        Used to calculate attributes that rely on only one harmonic.
    voltage
        Cavity's effective voltages (per harmonic) in [V].
        Use ``rf_station.schedule("voltage", ...)`` to influence
        the parameter along the ramp.
    phi_rf
        Cavity's design phases (per harmonic) in [rad].
        Use rf_station``.schedule("phi_rf_design", ...)`` to influence
        the parameter along the ramp.
    harmonic
        Cavity's design harmonics (per harmonic) [].
        Use ``rf_station.schedule("harmonic", ...)`` to influence
        the parameter along the ramp.
    section_index
        Section index to group elements into sections.
    local_wakefield
        Optional wakefield to interact with beam.
    cavity_feedback
        Optional cavity feedback to change cavity parameters.
    beam_feedback
        Optional beam feedback.
    name
        User given name of the element.
    delayed_kick
        The common interface to apply the kick later.
        `PooledInterpolationKick.track(...)` must be executed elsewhere.
    delayed_kick_time_axis
        The time axis along which to interpolate the kick.
        This impacts the accuracy and range of the RF kick.
        Must currently be uniformly spaced (e.g. the `hist_x` of a
        `StaticProfile`) -- `kick_interpolated`'s uniform-spacing
        guard raises `ValueError` on a gapped, multi-bucket-island
        array such as `EquidistantMultiProfile.hist_x`, since the
        sparse-profile metadata needed to resolve particles to their
        own bucket is not (yet) forwarded through this parameter.
    **kwargs
        Additional keyword arguments for method
        resolution order of inheriting elements.

    Examples
    --------
    Parameters can be scheduled along the simulation execution

    >>> from blond import MultiHarmonicRFStation
    >>> rf_station = MultiHarmonicRFStation(...)
    >>> rf_station.schedule(attribute='phi_rf', value=np.array(...))
    """

    voltage: NumpyArray | CupyArray | None
    phi_rf: NumpyArray | CupyArray | None
    omega_rf: NumpyArray | CupyArray | None

    def __init__(
        self,
        n_harmonics: int,
        main_harmonic_idx: int,
        voltage: NumpyArray | None = None,
        phi_rf: NumpyArray | None = None,
        harmonic: NumpyArray | None = None,
        section_index: int = 0,
        local_wakefield: WakeField | None = None,
        cavity_feedback: LocalFeedback
        | tuple[LocalFeedback, ...]
        | None = None,
        beam_feedback: BeamFeedbackBase | None = None,
        name: str | None = None,
        delayed_kick: PooledInterpolationKick | None = None,
        delayed_kick_time_axis: NumpyArray | CupyArray | None = None,
        **kwargs: dict[str, Any],  # for MRO of fused elements
    ):
        if voltage is not None:
            assert np.all(voltage >= 0), f"{voltage=}"
        if harmonic is not None:
            assert np.all(harmonic > 0), f"{harmonic=}"

        assert main_harmonic_idx < n_harmonics, (
            f"{n_harmonics=}, but {main_harmonic_idx=}."
        )

        super().__init__(
            n_rf=n_harmonics,
            section_index=section_index,
            local_wakefield=local_wakefield,
            cavity_feedback=cavity_feedback,
            beam_feedback=beam_feedback,
            name=name,
            delayed_kick=delayed_kick,
            delayed_kick_time_axis=delayed_kick_time_axis,
            main_harmonic_idx=main_harmonic_idx,
            **kwargs,  # for MRO of fused elements
        )

        self.main_harmonic_idx = main_harmonic_idx

        self.voltage: NumpyArray | None = (
            np.array(voltage) if (voltage is not None) else None
        )
        self.phi_rf_design: NumpyArray | None = (
            np.array(phi_rf) if (phi_rf is not None) else None
        )
        self.harmonic: NumpyArray | None = (
            np.array(harmonic) if (harmonic is not None) else None
        )

        for array_name, input_array in (
            ("voltage", voltage),
            ("phi_rf", phi_rf),
            ("harmonic", harmonic),
        ):
            if input_array is not None and len(input_array) != n_harmonics:
                raise ValueError(
                    f"Length of input array must be equal to {n_harmonics=}, "
                    f"but {array_name} had the length {len(input_array)}"
                )

        assert main_harmonic_idx < n_harmonics, (
            f"main_harmonic_index was {main_harmonic_idx}, "
            f"but needs to be smaller than {n_harmonics}"
        )

        self.delta_phi_rf: NumpyArray = np.zeros(n_harmonics)
        self.delta_omega_rf: NumpyArray = np.zeros(n_harmonics)
        self.phase_correction_frequency_offset: NumpyArray = np.zeros(
            n_harmonics
        )

        if self._delayed_kick is not None and self.any_feedback_not_none:
            assert delayed_kick_time_axis is None, (
                f"Got {delayed_kick_time_axis=}."
            )
        self._delayed_kick_time_axis = delayed_kick_time_axis

    def get_main_harmonic(self) -> float:
        """
        Return the harmonic number of the main harmonic.

        Returns
        -------
        main_harmonic
            Harmonic number of the main harmonic.
        """
        return self.harmonic[self.main_harmonic_idx]  # type: ignore

    def get_main_harmonic_voltage(self) -> float:
        """
        Return the voltage of the main harmonic, in [V].

        Returns
        -------
        main_harmonic_voltage
            Voltage of the main harmonic, in [V].
        """
        if self.any_feedback_not_none:
            warnings.warn(
                "`get_main_harmonic_voltage` returns unperturbed "
                "voltage, even though local feedbacks are active.",
                UserWarning,
                stacklevel=2,
            )
        return self.voltage[self.main_harmonic_idx]  # type: ignore

    def get_main_harmonic_phi_rf(self) -> float:
        """
        Return the phi_rf of the main harmonic, in [rad].

        Returns
        -------
        main_harmonic_phi_rf
            The phi_rf of the main harmonic, in [rad].
        """
        return self.phi_rf[self.main_harmonic_idx]  # type: ignore

    def calc_main_harmonic_omega_rf_design(
        self, beam_beta: float, ring_circumference: float
    ) -> float:
        """
        Return the omega_rf of the main harmonic, in [rad/s].

        Parameters
        ----------
        beam_beta
            Relativistic beta of the beam.
        ring_circumference
            Ring circumference, in [m].

        Returns
        -------
        main_harmonic_omega_rf
            The omega_rf of the main harmonic, in [rad/s].
        """
        return self.calc_omega_rf_design(  # type: ignore
            beam_beta=beam_beta,
            ring_circumference=ring_circumference,
        )[self.main_harmonic_idx]

    def get_main_harmonic_omega_rf(self) -> float:
        """
        Return the omega_rf of the main harmonic, in [rad/s].

        Returns
        -------
        omega_rf
            The angular frequency of the main harmonic, in [rad/s].
        """
        assert self.omega_rf is not None
        return self.omega_rf[self.main_harmonic_idx]

    def get_main_harmonic_omega_rf_design(self) -> float:
        """
        Return the omega_rf_design of the main harmonic, in [rad/s].

        Returns
        -------
        main_harmonic_omega_rf_design
            The omega_rf_design of the main harmonic, in [rad/s].
        """
        return self.omega_rf_design[self.main_harmonic_idx]

    def get_main_harmonic_cavity_feedback(self) -> LocalFeedback:
        """
        Return the LocalFeedback acting on the main harmonic.

        Returns
        -------
        main_harmonic_cavity_feedback
            The cavity feedback of the main harmonic, if it exists.
        """
        return self.cavity_feedback_list[self.main_harmonic_idx]

    def calc_gap_voltage_without_feedbacks(
        self, ts: NumpyArray
    ) -> NumpyArray | CupyArray:
        """
        Calculate total gap voltage in the RF station.

        This function calculates the total gap voltage including
        both the beam-induced and generator-induced voltages inside the
        RF cavities of the RF station.

        Parameters
        ----------
        ts
            Time array at which to evaluate, in [s].

        Returns
        -------
        gap_voltage
            Gap voltage in [V] within the length of the profile.
        """
        gap_voltage = backend.zeros(len(ts))
        for ind in range(self.n_rf):
            gap_voltage += self._get_gap_voltage_per_harmonic(
                ts=ts,
                harmonic_index=ind,
            )
        return gap_voltage

    def _first_attached_feedback_profile(self):
        """
        Return the profile of the first non-None cavity feedback.

        A feedback may sit at any harmonic slot, so the interpolation
        grid must come from the first attached feedback, not from slot 0
        (which may be empty).

        Returns
        -------
        profile
            Profile of the first non-None entry of
            ``cavity_feedback_list``.
        """
        attached = [
            feedback
            for feedback in self.cavity_feedback_list
            if feedback is not None
        ]
        profile = attached[0].profile if attached else None

        # Every feedback's per-bin corrections are computed on ITS OWN
        # profile, but the sum below is evaluated on this one grid, so a
        # second feedback whose profile differs is read off the wrong bins.
        # Not an error -- the usual multi-harmonic setup gives all
        # feedbacks the same profile -- but silent if it ever stops being
        # true, hence the one-shot warning.
        if len(attached) > 1 and not self._multi_feedback_grid_reported:
            # getattr, not attribute access: a feedback double that does
            # not define ``profile`` is simply not evidence of a mismatch.
            differing = [
                feedback
                for feedback in attached[1:]
                if getattr(feedback, "profile", profile) is not profile
            ]
            if differing:
                self._multi_feedback_grid_reported = True
                warnings.warn(
                    f"{len(differing) + 1} cavity feedbacks are attached to "
                    f"the RF station in section {self.section_index} and "
                    "they do not all share one profile. The summed gap "
                    "voltage is evaluated on the FIRST attached feedback's "
                    "grid, so the others' phase_correction / "
                    "relative_voltage_correction arrays are applied "
                    "element-wise against bins that are not their own. "
                    "Give every feedback on a station the same profile. "
                    "Reported once per station.",
                    stacklevel=3,
                )
        if profile is None:
            raise RuntimeError(
                "No cavity feedback is attached to this "
                "MultiHarmonicRFStation, so there is no profile grid to "
                "evaluate the gap voltage on. Use "
                "calc_gap_voltage_without_feedbacks instead."
            )
        return profile

    def calc_gap_voltage_with_feedbacks(self):
        """
        Calculate total gap voltage in the RF station.

        This function calculates the total gap voltage including
        both the beam-induced and generator-induced voltages inside the
        RF cavities of the RF station.

        Returns
        -------
        gap_voltage
            Gap voltage in [V] within the length of the profile.
        """
        profile = self._first_attached_feedback_profile()
        gap_voltage = backend.zeros(profile.n_bins)
        for ind, feedback in enumerate(self.cavity_feedback_list):
            if feedback is not None:
                gap_voltage += self._get_gap_voltage_per_harmonic(
                    ts=profile.hist_x,
                    harmonic_index=ind,
                    voltage_correction_factors=feedback.relative_voltage_correction,
                    phase_offsets=feedback.phase_correction,
                )
            else:
                gap_voltage += self._get_gap_voltage_per_harmonic(
                    ts=profile.hist_x,
                    harmonic_index=ind,
                )

        return gap_voltage

    def _track(self, beam: BeamBaseClass) -> None:
        """
        Main simulation routine to be called in the mainloop.

        Parameters
        ----------
        beam
            Beam class to interact with this element.
        """
        # Apply phase shift that was caused in last turn
        # to this turn before beam and cavity feedbacks get updated.
        self.delta_phi_rf = deepcopy(self.phase_correction_frequency_offset)
        # Looks different to B2, but is actually correct, since the accumulation
        # is done in the property phi_rf

        super()._track(beam=beam)

        reference = beam.reference
        reference_energy_change = self.track_reference(
            reference, beam.is_counter_rotating
        )

        if beam.common_array_size > 0:
            if self.any_feedback_not_none:
                voltage = backend.array(
                    self.calc_gap_voltage_with_feedbacks(), dtype=backend.float
                )
                feedback_profile = self._first_attached_feedback_profile()
                time_axis = feedback_profile.hist_x
                sparse_metadata = (
                    feedback_profile.sparse_kick_metadata
                    if isinstance(
                        feedback_profile,
                        EquidistantMultiProfile,
                    )
                    else None
                )
                if self._delayed_kick is not None:
                    assert (
                        self._delayed_kick_time_axis is None
                    )  # in principle checked at init
                self._track_interp(
                    beam=beam,
                    reference_energy_change=reference_energy_change,
                    time_axis=time_axis,
                    voltage=voltage,
                    sparse_metadata=sparse_metadata,
                )
            elif self._delayed_kick is not None:
                assert self._delayed_kick_time_axis is not None

                time_axis = self._delayed_kick_time_axis
                voltage = self.calc_gap_voltage_without_feedbacks(
                    ts=self._delayed_kick_time_axis,
                )
                self._track_interp(
                    beam=beam,
                    reference_energy_change=reference_energy_change,
                    time_axis=time_axis,
                    voltage=voltage,
                )
            else:
                # Also with a local wakefield: the RF kick stays exact, as
                # on SingleHarmonicRFStation.
                self._track_no_interp(
                    beam=beam, reference_energy_change=reference_energy_change
                )

    def _track_no_interp(
        self, beam: BeamBaseClass, reference_energy_change: float
    ):
        """
        Track without interpolation.

        Parameters
        ----------
        beam
            Beam class to interact with this element.
        reference_energy_change
            Update of the reference coordinate system, in [eV].
        """
        assert self.voltage is not None
        assert self.phi_rf is not None
        assert self.omega_rf is not None

        backend.specials.kick_multi_harmonic(
            dt=beam.read_partial_dt(),
            dE=beam.write_partial_dE(),
            # Host arrays on every backend: a GPU kernel receives them by
            # value, so moving them to the device would only add copies.
            voltage=np.asarray(self.voltage, dtype=backend.float),
            phi_rf=np.asarray(self.phi_rf, dtype=backend.float),
            omega_rf=np.asarray(self.omega_rf, dtype=backend.float),
            charge=beam.signed_charge_with_direction(),
            n_rf=self.n_rf,
            acceleration_kick=-reference_energy_change,  # Mind the minus!
        )

    @staticmethod
    def headless(
        section_index: int,
        voltage: NumpyArray,
        phi_rf: NumpyArray,
        harmonic: NumpyArray,
        circumference: float,
        main_harmonic_idx: int,
        beam_reference_beta: float,
        magnetic_cycle: MagneticCycleBase | None = None,
        local_wakefield: WakeField | None = None,
        cavity_feedback: LocalFeedback | None = None,
        beam_feedback: BeamFeedbackBase | None = None,
        delayed_kick: PooledInterpolationKick | None = None,
        delayed_kick_time_axis: NumpyArray | CupyArray | None = None,
        turn_counter: DynamicParameter | None = None,
    ) -> MultiHarmonicRFStation:
        """
        Initialize object without simulation context.

        Parameters
        ----------
        section_index
            Section index to group elements into sections.
        voltage
            RF station's effective voltages (per harmonic) in [V].
        phi_rf
            RF station's design phases (per harmonic) in [rad].
        harmonic
            RF station's design harmonics (per harmonic) [].
        circumference
            Synchrotron circumference in [m].
        main_harmonic_idx
            Index of the cavity's main harmonic
            Used to calculate attributes that rely on only one harmonic.
        beam_reference_beta
            Beam reference fraction of speed of light (v/c0) [].
        magnetic_cycle
            Energy program driving the reference-energy update.
            If ``None`` (default), no reference-energy update is performed:
            the beam reference is left untouched and only the RF kick is
            applied (e.g. a pure RF kick, or when an external code such as
            xsuite owns the reference). Pass a :class:`~blond.cycles.magnetic_cycle.MagneticCycleBase`
            (e.g. ``ConstantMagneticCycle(..., in_unit="total energy")``) to
            accelerate towards a target total energy.
        local_wakefield
            Optional wakefield to interact with beam.
        cavity_feedback
            Optional cavity feedback to change cavity parameters.
        beam_feedback
            Optional beam feedback to change cavity parameters.
        delayed_kick
            The common interface to apply the kick later.
            `PooledInterpolationKick.track(...)` must be executed elsewhere.
        delayed_kick_time_axis
            The time axis along which to interpolate the kick.
            This impacts the accuracy and range of the RF kick.
            Must currently be uniformly spaced (e.g. the `hist_x` of
            a `StaticProfile`) -- `kick_interpolated`'s
            uniform-spacing guard raises `ValueError` on a gapped,
            multi-bucket-island array such as
            `EquidistantMultiProfile.hist_x`, since the sparse-profile
            metadata needed to resolve particles to their own bucket
            is not (yet) forwarded through this parameter.
        turn_counter
            Live turn counter; accessed as ``turn_counter.value`` each track call.

        Returns
        -------
        rf_station
            Initialized RF station object.
        """
        from types import SimpleNamespace

        multi_harmonic_rf_station = MultiHarmonicRFStation(
            harmonic=np.array(harmonic, dtype=float),
            voltage=np.array(voltage, dtype=float),
            phi_rf=np.array(phi_rf, dtype=float),
            n_harmonics=len(voltage),
            section_index=section_index,
            local_wakefield=local_wakefield,
            cavity_feedback=cavity_feedback,
            beam_feedback=beam_feedback,
            main_harmonic_idx=main_harmonic_idx,
            delayed_kick=delayed_kick,
            delayed_kick_time_axis=delayed_kick_time_axis,
        )

        multi_harmonic_rf_station.configure(
            turn_counter=turn_counter,
            magnetic_cycle=magnetic_cycle,
            ring=SimpleNamespace(
                circumference=circumference,
                section_lengths=np.array([circumference]),
            ),
        )
        multi_harmonic_rf_station.configure_run(
            beam=SimpleNamespace(
                reference=SimpleNamespace(beta=beam_reference_beta)
            ),
            n_turns=1,
        )
        return multi_harmonic_rf_station

    def get_hamilton_symbolic(
        self, replace_symbols: bool = True
    ) -> sympy.Expr:
        r"""
        Return the partial Hamiltonian symbolic expression.

        The tracker applies the kick

        .. math::

            \Delta dE = \sum_j q V_j \sin(\omega_j\, dt + \phi_j)
                        - \Delta E_\mathrm{ref},

        where :math:`\Delta E_\mathrm{ref}` is the change of reference
        total energy on this turn. Hamilton's equation
        :math:`\Delta dE = -\partial H/\partial dt` gives

        .. math::

            H = \sum_j \frac{q V_j}{\omega_j}
                       \cos(\omega_j\, dt + \phi_j)
                + \Delta E_\mathrm{ref}\, dt.

        :math:`\Delta E_\mathrm{ref}` is taken from the most recent
        ``_track`` call.

        Parameters
        ----------
        replace_symbols
            If ``True``, the according variables will be replaced by
            their current numeric value.
            ``False`` is intended to derive the value of an parameter
            analytically.

        Returns
        -------
        expression
            The symbolic expression.
        """
        dt = sympy.Symbol("dt", real=True)
        q = sympy.Symbol("q", real=True)

        expr = sympy.Integer(0)
        for rf_idx in range(self.n_rf):
            if replace_symbols:
                assert self.voltage is not None
                assert self.omega_rf_design is not None
                assert self.phi_rf_design is not None

                V_j = float(self.voltage[rf_idx])
                omega_j = float(self.omega_rf_design[rf_idx])
                phi_j = float(self.phi_rf_design[rf_idx])
            else:
                V_j = sympy.Symbol(f"V_{rf_idx}")
                omega_j = sympy.Symbol(f"omega_{rf_idx}", positive=True)
                phi_j = sympy.Symbol(f"phi_{rf_idx}", real=True)

            expr += q * V_j / omega_j * sympy.cos(omega_j * dt + phi_j)

        return expr + float(self.design_energy_gain) * dt
