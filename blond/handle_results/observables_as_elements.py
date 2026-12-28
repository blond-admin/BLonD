# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""
Logs energy and time at some points around the simulation, is inserted like all other elements.

Cannot be used with from_locals.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray as NumpyArray

from blond.core.backends.backend import backend
from blond.core.backends.mpi_distributed.callables import (
    bucket_slot_table,
    phase_space_statistics,
    phase_space_statistics_per_bucket,
)
from blond.core.base import BeamObservationElement, DynamicParameter
from blond.core.beam.base import BeamBaseClass
from blond.core.beam.beams import ProbeBeam
from blond.core.ordering import requires
from blond.generals.cupy_.no_cupy_import import copy_to_cpu
from blond.handle_results.array_recorders import DenseArrayRecorder
from blond.handle_results.observables import ObservablesBaseClass
from blond.physics.impedances.base import WakeField

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Sequence

    from cupy.typing import NDArray as CupyArray  # type: ignore

    from blond.core.backends.mpi_distributed.callables import (
        PhaseSpaceStatistics,
    )
    from blond.core.simulation.simulation import Simulation
    from blond.physics.rf_station import RFStationBaseClass


class BeamObservationInRingElement(
    BeamObservationElement, ObservablesBaseClass
):
    """
    Observation element placed in the ring, records beam data mid-turn.

    This element should be placed at a specific location in your pipeline. It
    cannot be used with .from_locals().

    Parameters
    ----------
    each_turn_i : int, optional
        Interval of turns at which to record data (e.g., `each_turn_i=1`
        records every turn). Defaults to 1.
    section_index : int, optional
        Index of the pipeline section where this observation element is placed.
        Defaults to 0.
    n_turns : int, optional
        Number of turns to record. Defaults to 1.
    folder : str, optional
        Directory that `to_disk` writes the observation data to. Data is
        always recorded in memory. An empty string means the current
        working directory. Defaults to ``""``.
    name : str or None, optional
        Optional name for this observation element. Defaults to ``None``.
    beam : BeamBaseClass or None, optional
        Beam to be observed by this element.
    """

    def __init__(
        self,
        each_turn_i: int = 1,
        section_index: int = 0,
        n_turns: int = 1,
        folder: str = "",
        name: str | None = None,
        beam: BeamBaseClass | None = None,
    ) -> None:
        super().__init__(section_index=section_index, name=name, folder=folder)
        self.each_turn_i = each_turn_i
        self.n_turns = n_turns

        self._beam_id_filter = None if beam is None else id(beam)

    def on_run_simulation(
        self,
        simulation: Simulation,
        beam: BeamBaseClass,  # this is not used in this context
        n_turns: int,
        **kwargs: dict[
            str,
            Any,
        ],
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
            Additional keyword arguments.
        """
        own_class_in_simulation_elements = (
            simulation.ring.elements.get_elements(BeamObservationInRingElement)
        )
        num_elements_of_own_instance_in_pipeline = sum(
            [1 if el is self else 0 for el in own_class_in_simulation_elements]
        )
        n_entries = (
            num_elements_of_own_instance_in_pipeline
            * self._calc_n_entries(n_turns)
        )

        self._dEs = DenseArrayRecorder(
            self.common_filepath + "_dEs", (n_entries, beam.common_array_size)
        )
        self._dts = DenseArrayRecorder(
            self.common_filepath + "_dts", (n_entries, beam.common_array_size)
        )
        self._reference_time = DenseArrayRecorder(
            self.common_filepath + "_reference_time", (n_entries,)
        )
        self._reference_total_energy = DenseArrayRecorder(
            self.common_filepath + "_reference_total_energy", (n_entries,)
        )
        self._flags = DenseArrayRecorder(
            self.common_filepath + "_flags",
            (n_entries, beam.common_array_size),
        )

    def _track(self, beam: BeamBaseClass) -> None:
        """
        Record beam data without modifying it.

        Parameters
        ----------
        beam
            Beam class to interact with this element.
        """
        if isinstance(beam, ProbeBeam):
            return
        if self._beam_id_filter is None or self._beam_id_filter == id(beam):
            self._dEs.write(beam.read_partial_dE())
            self._dts.write(beam.read_partial_dt())
            self._reference_time.write(beam.reference.time)
            self._reference_total_energy.write(beam.reference.total_energy)
            self._flags.write(beam.read_partial_flags())

    @property  # as readonly attributes
    def reference_time(self):
        """
        Return reference_time [s].

        Returns
        -------
        reference_time
            Reference time in seconds.
        """
        return self._reference_time.get_valid_entries()

    @property
    def reference_total_energy(self):
        """
        Return Total beam energy [eV].

        Returns
        -------
        reference_total_energy
            Total beam energy in eV.
        """
        return self._reference_total_energy.get_valid_entries()

    @property  # as readonly attributes
    def dts(self):
        """
        Return dt coordinates of the beam [s].

        Returns
        -------
        dts
            Time coordinates of the beam in seconds.
        """
        return self._dts.get_valid_entries()

    @property  # as readonly attributes
    def dEs(self):
        """
        Return dEs coordinates of the beam [eV].

        Returns
        -------
        dEs
            Energy coordinates of the beam in eV.
        """
        return self._dEs.get_valid_entries()

    @property  # as readonly attributes
    def flags(self):
        """
        Return flags-arrays.

        Returns
        -------
        flags
            Flags arrays.
        """
        return self._flags.get_valid_entries()


class BunchObservationMetaParams(BeamObservationElement, ObservablesBaseClass):
    """
    Records mean and standard deviation of both energy and time coordinates and estimates the bunch emittance.

    The observation object needs to be placed in a section. Only one recording will be performed per section.

    Parameters
    ----------
    each_turn_i
        Value to control that the element is
        callable each n-th turn.
    beam
        Simulation beam object that should be observed.
        Must be given when simulating with counter-rotating beams.
        If `None`, any beam that is simulated is also observed.
    folder
        Path to the target folder used for
        saving or loading files.
    section_index
        Index of the ring section this element is placed in.
    name
        Element name; auto-generated if ``None``.
    label
        Short name used in plots and legends, e.g. ``"co_rotating"``.
        Defaults to ``name``.
    turn_fraction
        Fraction of a revolution, in the observed beam's own traversal
        order, already elapsed where this element sits.  Added to the
        turn number in :attr:`turns` so that the samples of several
        instances of one beam can be interleaved into one within-turn
        trace.  Bookkeeping only: it does not change *when* the element
        fires.
    filled_buckets
        Numbers of the RF buckets that hold a bunch, counted from 0.
        The means, RMS sizes, emittance and particle count are then
        recorded per listed bucket, with shape
        ``(n_observations, len(filled_buckets))``, and the particles
        elsewhere are counted in :attr:`n_outside_buckets`.  By default
        the statistics are those of the whole beam.
    rf_station
        RF station whose main harmonic defines the buckets.  Required
        with `filled_buckets`.  Its present frequency and phase are
        used, so the buckets follow the RF along a ramp.
    bucket_start_phase
        Main-harmonic phase ``omega_rf * dt + phi_rf`` at which bucket 0
        starts, in [rad].  Each bucket is one RF period long, so with
        the default 0 a bunch at phase ``pi`` is centred in bucket 0;
        ``-pi`` centres a bunch at phase 0.

    Notes
    -----
    Being a ring element, this samples the beam **where it sits** in the
    element list, at that beam's own passage.  That is what makes it
    usable with counter-rotating beams: the mainloop walks the list
    forwards for the co-rotating beam and backwards for the
    counter-rotating one, and the ``beam`` filter selects the passage
    to record.  One instance per beam behind every RF station gives
    ``n_sections`` samples per turn per beam, which resolves a
    synchrotron oscillation that once-per-turn sampling aliases.
    """

    # Options that may stay `None`
    _NOT_A_RECORDER = ObservablesBaseClass._NOT_A_RECORDER | {
        "_beam_id_filter",
        "_filled_buckets",
        "_rf_station",
        "_bucket_slots",
    }

    def __init__(  # noqa: PLR0913 - the placement bookkeeping is optional
        self,
        each_turn_i: int,
        beam: BeamBaseClass | None = None,
        folder: str = "",
        *,
        section_index: int = 0,
        name: str | None = None,
        label: str | None = None,
        turn_fraction: float = 0.0,
        filled_buckets: Sequence[int] | None = None,
        rf_station: RFStationBaseClass | None = None,
        bucket_start_phase: float = 0.0,
    ):
        super().__init__(folder=folder, section_index=section_index, name=name)
        if (filled_buckets is None) != (rf_station is None):
            raise ValueError(
                "`filled_buckets` and `rf_station` must be given together."
            )
        self._filled_buckets = filled_buckets
        self._rf_station = rf_station
        self._bucket_start_phase = float(bucket_start_phase)
        self._bucket_slots: NumpyArray | CupyArray | None = None
        self.each_turn_i = each_turn_i
        self.label = self.name if label is None else str(label)
        self.turn_fraction = float(turn_fraction)
        # use ID because `prepare_beam` would trigger
        # bugs when setting ``self.beam = beam``
        self._beam_id_filter: int | None = (
            id(beam) if beam is not None else None
        )
        self._turn_counter: DynamicParameter | None = None
        self._turns: DenseArrayRecorder | None = None
        self._total_energy: DenseArrayRecorder | None = None
        self._intensity: DenseArrayRecorder | None = None
        self._sigma_dt: DenseArrayRecorder | None = None
        self._sigma_dE: DenseArrayRecorder | None = None
        self._mean_dt: DenseArrayRecorder | None = None
        self._mean_dE: DenseArrayRecorder | None = None
        self._rms_emittance: DenseArrayRecorder | None = None
        self._n_macroparticles: DenseArrayRecorder | None = None
        self._n_outside_buckets: DenseArrayRecorder | None = None

    def on_run_simulation(
        self,
        simulation: Simulation,
        beam: BeamBaseClass,
        n_turns: int,
        **kwargs,
    ) -> None:
        """
        Lateinit method when :func:`blond.core.simulation.simulation.Simulation.run_simulation` is called.

        Parameters
        ----------
        simulation
            Simulation context manager.
        beam
            Simulation beam object.
        n_turns
            Number of turns to simulate.
        **kwargs
            Additional keyword arguments.
        """
        super().on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=n_turns,
        )

        count = sum([el == self for el in simulation.ring.elements.elements])

        n_entries = count * self._calc_n_entries(n_turns)
        shape = n_entries
        statistics_shape: int | tuple[int, int] = n_entries
        if self._filled_buckets is not None:
            self._bucket_slots, n_slots = bucket_slot_table(
                self._filled_buckets
            )
            statistics_shape = (n_entries, n_slots)

        self._turn_counter = simulation.turn_counter
        self._turns = DenseArrayRecorder(
            f"{self.common_filepath}_turns",
            shape,
        )
        self._total_energy = DenseArrayRecorder(
            f"{self.common_filepath}_total_energy",
            shape,
        )
        self._intensity = DenseArrayRecorder(
            f"{self.common_filepath}_intensity",
            shape,
        )
        self._mean_dt = DenseArrayRecorder(
            f"{self.common_filepath}_mean_dt",
            statistics_shape,
        )
        self._mean_dE = DenseArrayRecorder(
            f"{self.common_filepath}_mean_dE",
            statistics_shape,
        )
        self._sigma_dt = DenseArrayRecorder(
            f"{self.common_filepath}_sigma_dt",
            statistics_shape,
        )
        self._sigma_dE = DenseArrayRecorder(
            f"{self.common_filepath}_sigma_dE",
            statistics_shape,
        )
        self._rms_emittance = DenseArrayRecorder(
            f"{self.common_filepath}_emittance_stat",
            statistics_shape,
        )
        self._n_macroparticles = DenseArrayRecorder(
            f"{self.common_filepath}_n_macroparticles",
            statistics_shape,
        )
        self._n_outside_buckets = DenseArrayRecorder(
            f"{self.common_filepath}_n_outside_buckets",
            shape,
        )

    def _track(
        self,
        beam: BeamBaseClass,
    ) -> None:
        """
        Update memory with new values.

        Parameters
        ----------
        beam
            Beam class to interact with this element.
        """
        if isinstance(beam, ProbeBeam):
            return
        if self._beam_id_filter is None or self._beam_id_filter == id(beam):
            self._turns.write(
                float(self._turn_counter.value) + self.turn_fraction
            )
            self._total_energy.write(float(beam.reference.total_energy))
            self._intensity.write(float(beam.intensity))
            # Without particles these are NaN; the row stays aligned.
            statistics, n_outside = self._statistics_of(beam)
            self._sigma_dt.write(statistics.sigma_dt)
            self._sigma_dE.write(statistics.sigma_dE)
            self._mean_dt.write(statistics.mean_dt)
            self._mean_dE.write(statistics.mean_dE)
            self._rms_emittance.write(statistics.rms_emittance)
            self._n_macroparticles.write(statistics.n_macroparticles)
            self._n_outside_buckets.write(n_outside)

    def _statistics_of(
        self, beam: BeamBaseClass
    ) -> tuple[PhaseSpaceStatistics, int]:
        """
        Calculate the statistics of the beam, or of its filled buckets.

        Parameters
        ----------
        beam
            Beam class to interact with this element.

        Returns
        -------
        statistics
            Statistics of the whole beam or of each filled bucket.
        n_outside
            Number of particles outside the filled buckets.
        """
        if self._filled_buckets is None:
            return phase_space_statistics(dt=beam._dt, dE=beam._dE), 0
        omega_rf = float(self._rf_station.get_main_harmonic_omega_rf())
        phi_rf = float(self._rf_station.get_main_harmonic_phi_rf())
        return phase_space_statistics_per_bucket(
            dt=beam._dt,
            dE=beam._dE,
            bucket_slots=self._bucket_slots,
            n_slots=len(self._filled_buckets),
            t_start=(self._bucket_start_phase - phi_rf) / omega_rf,
            t_bucket=2 * np.pi / omega_rf,
        )

    @property  # as readonly attributes
    def turns(self):
        """
        Turn number of each sample, including the within-turn position.

        ``turn_counter + turn_fraction`` at the time of the sample.
        Concatenating the samples of several instances of one beam and
        sorting by this gives the within-turn trace.

        Returns
        -------
        turns
            Fractional turn number per sample.
        """
        return self._turns.get_valid_entries()

    @property  # as readonly attributes
    def total_energy(self):
        """
        Reference total energy per sample, in [eV].

        Returns
        -------
        total_energy
            Reference total energy of the observed beam, in [eV].
        """
        return self._total_energy.get_valid_entries()

    @property  # as readonly attributes
    def intensity(self):
        """
        Beam intensity per sample, i.e. real particles in the beam.

        Constant unless the particle type decays, in which case the
        samples resolve the decay along the ring.

        Returns
        -------
        intensity
            Number of real particles represented by the beam.
        """
        return self._intensity.get_valid_entries()

    @property  # as readonly attributes
    def sigma_dt(self):
        """
        Standard deviation of the time coordinate.

        Returns
        -------
        sigma_dt
            Standard deviation of the time coordinate.
        """
        return self._sigma_dt.get_valid_entries()

    @property  # as readonly attributes
    def sigma_dE(self):
        """
        Standard deviation of the energy coordinate, in [eV].

        Returns
        -------
        sigma_dE
            Standard deviation of the energy coordinate in eV.
        """
        return self._sigma_dE.get_valid_entries()

    @property  # as readonly attributes
    def mean_dt(self):
        """
        Mean of the time coordinate.

        Returns
        -------
        mean_dt
            Mean of the time coordinate.
        """
        return self._mean_dt.get_valid_entries()

    @property  # as readonly attributes
    def mean_dE(self):
        """
        Mean of the energy coordinate.

        Returns
        -------
        mean_dE
            Mean of the energy coordinate.
        """
        return self._mean_dE.get_valid_entries()

    @property  # as readonly attributes
    def rms_emittance(self):
        r"""
        Root-Mean=Square emittance.

        The statistical emittance is calculated with

        .. math::
            \epsilon = \sqrt{\langle \Delta t^2 \rangle \langle \Delta E^2 \rangle - \langle \Delta t \Delta E \rangle^2}

        Returns
        -------
        rms_emittance
            Root-Mean-Square emittance.
        """
        return self._rms_emittance.get_valid_entries()

    @property  # as readonly attributes
    def n_macroparticles(self):
        """
        Number of macro-particles the statistics are taken over.

        Returns
        -------
        n_macroparticles
            Particle count of the whole beam or of each filled bucket.
        """
        return self._n_macroparticles.get_valid_entries()

    @property  # as readonly attributes
    def n_outside_buckets(self):
        """
        Number of macro-particles outside the filled buckets.

        Returns
        -------
        n_outside_buckets
            Particle count per sample; 0 without `filled_buckets`.
        """
        return self._n_outside_buckets.get_valid_entries()


class InducedVoltageObservationCR(
    BeamObservationElement, ObservablesBaseClass
):
    """
    Observation object for induced voltages in counterrotation.

    Observation object for induced voltages in counterrotation.
    It is expected, that the observation object is
    placed both behind and in-front of the cavity object.

    Parameters
    ----------
    each_turn_i
        Value to control that the element is
        callable each n-th turn.
    wake_field
        Cavity object, which holds the wakefield to report the induced voltage of.
    section_index : int, optional
        Index of the pipeline section where this observation element is placed.
        Defaults to 0.
    folder
        Path to the target folder used for
        saving or loading files.
    """

    def __init__(
        self,
        each_turn_i: int,
        wake_field: WakeField,
        section_index: int = 0,
        folder: str = "",
    ):
        super().__init__(folder=folder, section_index=section_index)

        self.each_turn_i = each_turn_i

        self._induced_voltage: DenseArrayRecorder | None = None
        self._total_voltage: DenseArrayRecorder | None = None
        self._beam_reference_time: DenseArrayRecorder | None = None
        self._beam_profile: DenseArrayRecorder | None = None
        self._wake_field = wake_field

        self.beam_state: bool | None = None
        self.last_turn: int | None = None
        self.turn_counter: DynamicParameter | None = None
        # One-shot latch for the feedback/wakefield grid-mismatch
        # warning. Lives here rather than with the recorders so it
        # exists before the first track and is not re-armed by a
        # second `on_run_simulation`.
        self._grid_mismatch_reported = False

    @requires(["RFStationBaseClass"])
    def on_run_simulation(
        self,
        simulation: Simulation,
        beam: BeamBaseClass,
        n_turns: int,
        **kwargs,
    ) -> None:
        """
        Lateinit method when :func:`blond.core.simulation.simulation.Simulation.run_simulation` is called.

        Parameters
        ----------
        simulation
            Simulation context manager.
        beam
            Simulation beam object.
        n_turns
            Number of turns to simulate.
        **kwargs
            Additional keyword arguments.
        """
        super().on_run_simulation(
            simulation=simulation,
            beam=beam,
            n_turns=n_turns,
        )
        self.turn_counter = simulation.turn_counter

        count = 2  # 2 beams

        ind_volt_len = len(self._wake_field._profile.hist_x)

        n_entries = count * self._calc_n_entries(n_turns)
        shape = (n_entries, ind_volt_len)

        self._induced_voltage = DenseArrayRecorder(
            f"{self.common_filepath}_induced_voltage",
            shape,
        )

        self._total_voltage = DenseArrayRecorder(
            f"{self.common_filepath}_total_voltage",
            shape,
        )

        self._beam_profile = DenseArrayRecorder(
            f"{self.common_filepath}_beam_profile",
            shape,
        )

        self._beam_reference_time = DenseArrayRecorder(
            f"{self.common_filepath}_beam_reference_time",
            n_entries,
        )

    @property  # as readonly attributes
    def induced_voltage(self):
        """
        Induced voltage on the specified cavity object for both beams.

        Returns
        -------
        induced_voltage
            Induced voltage arrays for both beams.
        """
        return self._induced_voltage.get_valid_entries()

    @property  # as readonly attributes
    def total_voltage(self):
        """
        Total gap voltage on the specified cavity for both beams.

        The RF gap voltage of the parent station PLUS the beam-induced
        voltage of this wakefield, on the wakefield profile's grid -- i.e.
        the total longitudinal voltage the beam sees, not the induced part
        alone (that is :attr:`induced_voltage`).

        The RF part INCLUDES the cavity-feedback correction when the
        parent station carries a feedback, so a station running both a
        feedback and a multi-turn wake records the voltage the beam
        actually sees. With no feedback attached it is the plain RF drive.
        A standalone wakefield with no parent station has no RF part at
        all, and the induced voltage alone is recorded.

        Returns
        -------
        total_voltage
            Total gap voltage arrays for both beams, in [V].
        """
        return self._total_voltage.get_valid_entries()

    @property  # as readonly attributes
    def beam_reference_time(self):
        """
        Beam reference time on the specified cavity object for both beams.

        Returns
        -------
        beam_reference_time
            Reference time according to the induced voltages for both beams.
        """
        return self._beam_reference_time.get_valid_entries()

    @property  # as readonly attributes
    def beam_profile(self):
        """
        Beam profile, the wakefield was calculated with.

        Returns
        -------
        beam_profile
            Beam profile array.
        """
        return self._beam_profile.get_valid_entries()

    def _rf_gap_voltage_on_profile_grid(self, parent) -> NumpyArray:
        """
        RF gap voltage of the parent station on this wakefield's grid.

        Parameters
        ----------
        parent
            The RF station the observed wakefield is attached to.

        Returns
        -------
        gap_voltage
            RF gap voltage sampled on ``self._wake_field.profile.hist_x``,
            in [V], INCLUDING the cavity-feedback correction when the
            station carries one.

        Notes
        -----
        A station may legitimately carry both a cavity feedback and a
        multi-turn-wake local wakefield, and then the voltage the beam
        actually sees is the feedback-corrected one -- recording the
        uncorrected RF drive would drop the entire generator contribution,
        which is usually the point of the study.

        ``calc_gap_voltage_with_feedbacks`` is evaluated on the FEEDBACK's
        profile grid (its per-bin corrections are defined there), while the
        induced voltage this is added to lives on the WAKEFIELD's. The two
        are normally the same profile object, in which case the values are
        used directly. When they differ the gap voltage is interpolated
        onto the wakefield grid, which is the only way to form a sum on one
        axis; a mismatch is reported once, because interpolating a
        per-bin feedback correction loses detail the feedback resolved.
        """
        profile_grid = self._wake_field.profile.hist_x
        if not parent.any_feedback_not_none:
            return parent.calc_gap_voltage_without_feedbacks(profile_grid)

        # The first ATTACHED feedback: slot 0 may be empty when only a
        # higher harmonic carries one, e.g. ``[None, feedback]``.
        feedback_grid = next(
            feedback
            for feedback in parent.cavity_feedback_list
            if feedback is not None
        ).profile.hist_x
        gap_voltage = parent.calc_gap_voltage_with_feedbacks()
        if feedback_grid is profile_grid or (
            len(feedback_grid) == len(profile_grid)
            and bool(backend.all(feedback_grid == profile_grid))
        ):
            return gap_voltage

        if not self._grid_mismatch_reported:
            self._grid_mismatch_reported = True
            warnings.warn(
                "The cavity feedback and the observed wakefield use "
                "different profile grids, so the feedback-corrected gap "
                "voltage is interpolated onto the wakefield's grid to form "
                "total_voltage. The per-bin feedback correction is "
                "smoothed by that interpolation; give the two the same "
                "profile if total_voltage has to resolve it. Reported "
                "once.",
                stacklevel=3,
            )
        return backend.interp(profile_grid, feedback_grid, gap_voltage)

    def _track(
        self,
        beam: BeamBaseClass,
    ) -> None:
        """
        Update memory with new values.

        Parameters
        ----------
        beam
            Beam class to interact with this element.
        """
        if (
            self.beam_state != beam._is_counter_rotating
            or self.last_turn != self.turn_counter.value
        ):
            # First passage of the beam should not be recorded.
            # The architecture in the pipeline is generally OBS CAV OBS, meaning,
            # that the observation will be hit first without the
            # voltage having been calculated yet for the passing beam.
            # For the next beam passing, it will be the other way around but
            # with a different beam state.
            self.beam_state = beam._is_counter_rotating
            self.last_turn = self.turn_counter.value
            return
        try:
            current_recorded = copy_to_cpu(self._wake_field.induced_voltage)
        except AttributeError:
            return
        parent = getattr(self._wake_field, "_parent_rf_station", None)
        if parent is None:
            # Standalone WakeField (not attached as a station's
            # local_wakefield): there is no RF gap voltage to add, so the
            # total is undefined. Record the induced voltage only.
            total_voltage = current_recorded
        else:
            # Both on the host: the gap voltage is a backend array, which
            # on CUDA cannot be added to the host copy of the induced one.
            total_voltage = (
                copy_to_cpu(self._rf_gap_voltage_on_profile_grid(parent))
                + current_recorded
            )
        # Written together, so a failure above leaves no row unpaired.
        self._induced_voltage.write(current_recorded)
        self._total_voltage.write(total_voltage)
        self._beam_reference_time.write(beam.reference.time)
        self._beam_profile.write(self._wake_field.profile.hist_y)
