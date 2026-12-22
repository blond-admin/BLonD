# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""Base classes for the implementation of cavity feedbacks."""

from __future__ import annotations

# Import the module, not the name: a bare ``deque`` in the module namespace is
# documented by automodule, and on Python 3.14 (the CI doc image) autodoc fails
# to format its C-level signature, which breaks the ``-W`` doc build.
import warnings
from abc import abstractmethod
from copy import deepcopy
from typing import TYPE_CHECKING

import numpy as np

from blond.core.backends.backend import backend
from blond.core.base import AltersReference
from blond.core.reference_clock.reference_clock import ReferenceCoordinates
from blond.core.ring.helpers import requires
from blond.generals.cupy_.no_cupy_import import copy_to_cpu
from blond.physics.feedbacks.base import LocalFeedback
from blond.physics.feedbacks.beam_current import rf_beam_current
from blond.physics.feedbacks.cavity_solvers import (
    cavity_response_sparse_matrix,
    cavity_response_sparse_matrix_second_order,
    coarse_step_exponent,
    exponential_drive_weight,
    exponential_voltage_multiplier,
    pretrack_fill_voltage,
    propagate_beam_free_voltage,
)
from blond.physics.feedbacks.envelope_inputs_kernel import unit_phasors
from blond.physics.feedbacks.envelope_kernel import envelope_open_loop_scan
from blond.physics.feedbacks.generator_regulation import (
    GeneratorRegulationMixin,
)
from blond.physics.feedbacks.iq import cartesian_to_polar
from blond.physics.feedbacks.rf_center_grid import RFCenterGridMixin
from blond.physics.feedbacks.rf_center_segment import (
    PerTurnGridSpan,
    RFCenterSegment,
)
from blond.physics.profiles import StaticProfile
from blond.physics.rf_station import (
    MultiHarmonicRFStation,
    RFStationBaseClass,
    SingleHarmonicRFStation,
    _coerce_harmonic_index,
)

#: Relative tolerance to which a coarse-grid segment's centres must be
#: equally spaced. ``np.arange`` centres deviate by rounding only (~1e-16).
SEGMENT_UNIFORMITY_RTOL = 1.0e-9

if TYPE_CHECKING:
    from numpy.typing import NDArray as NumpyArray

    from blond.core.beam.base import BeamBaseClass
    from blond.core.simulation.simulation import Simulation
    from blond.physics.feedbacks.feedforward_table import FeedforwardTable
    from blond.physics.feedbacks.generator_current_controller import (
        GeneratorCurrentController,
    )
    from blond.physics.feedbacks.station_phase_loop import (
        StationPhaseLoop,
    )


class IQCavityFeedbackBase(LocalFeedback):
    """
    Base class to design cavity feedbacks.

    Abstract IQ-envelope cavity feedback: it owns the beam profile, the
    coarse/fine grid arrays and the RF-parameter accessors onto the
    parent RF station. The muon-collider
    :class:`IQCavityFeedbackCoarseGrid` is its concrete subclass. The
    vocabulary is defined in the "Concepts and notation" section of
    :ref:`mucol_cavity_feedback_overview`.

    Parameters
    ----------
    profile
        Beam profile the feedback acts on.
    n_cavities
        Number of cavities the feedback controls. May be fractional: an
        effective-voltage scale (the summed fine-grid antenna voltage is
        the per-cavity voltage multiplied by ``n_cavities``) rather than
        a physical cavity count.
    n_rf_periods_per_coarse_grid
        Number of periods for the coarse grid.
    harmonic_index
        Index of the RF harmonic that should be controlled by the feedback.
    name
        Name of the object.

    Attributes
    ----------
    n_cavities
        Number of cavities the feedback is working on (may be fractional,
        see above).
    harmonic_index
        The harmonic index the cavity feedback is working on.
    n_rf_periods_per_coarse_grid
        Width of one coarse-grid step in RF periods; sets the coarse sampling
        time and thereby the number of coarse samples per turn.
    """

    def __init__(
        self,
        profile: StaticProfile,
        n_cavities: int | float,
        n_rf_periods_per_coarse_grid: int | float,
        harmonic_index: int,
        name: str | None = None,
    ):
        assert isinstance(profile, StaticProfile), (
            "IQ cavity feedbacks require static profiles"
        )
        super().__init__(
            profile=profile,
            name=name,
        )

        # Number of cavities the feedback is working on. Deliberately not
        # coerced to int: a fractional value is an effective-voltage scale.
        assert n_cavities > 0, f"{n_cavities=}, but must be bigger 0."
        self.n_cavities = n_cavities

        # The harmonic index the cavity feedback is working on. Strict
        # coercion: int / np.integer / integral float pass silently, a
        # fractional value is a hard error (a harmonic index is a list
        # slot, not a physical quantity to be rounded).
        self.harmonic_index = _coerce_harmonic_index(harmonic_index)

        # Ratio between rf periods and coarse grid sampling period.
        # A value in (0, 1) is the sub-stepping mode: several coarse-grid
        # points per RF period, i.e. a finer sampling of the generator
        # command and of the coarse beam current. The coarse step itself is
        # exact for any step length (see _advance_coarse_voltage), so this
        # is not a stability device. It is a deliberate configuration and
        # is therefore accepted without warning.
        if n_rf_periods_per_coarse_grid <= 0:
            raise ValueError(f"{n_rf_periods_per_coarse_grid=} must be > 0.")
        # A non-integer number of *whole* RF periods (n >= 1) de-aligns the
        # coarse grid from the RF buckets and can break the coupling between
        # feedback loops, so warn about that case only.
        if (
            n_rf_periods_per_coarse_grid >= 1
            and n_rf_periods_per_coarse_grid
            != int(n_rf_periods_per_coarse_grid)
        ):
            warnings.warn(
                "n_rf_periods_per_coarse_grid is not an integer number of RF "
                "periods; coupling between loops might break",
                stacklevel=2,
            )
        self.n_rf_periods_per_coarse_grid = n_rf_periods_per_coarse_grid

        # --- The eight IQ state arrays -------------------------------
        # All eight are complex IQ envelopes (demodulated at the design RF
        # carrier), all are host (numpy) arrays, and all are ``None``
        # until the first passage fills them. They live on two different
        # time grids, with two different index origins and two different
        # voltage scalings; the docstrings below are the contract each
        # reader must honour. Two of the conventions deliberately DIVERGE
        # from their siblings and are called out where they occur:
        # ``antenna_voltage_fine_grid`` is the only array scaled by
        # ``n_cavities``, and ``beam_current_forward_coarse_grid`` is the
        # only coarse array that is not whole-turn indexed.
        self.beam_current_forward_coarse_grid: NumpyArray | None = None
        """Beam current on the coarse grid, in [A].

        GRID: coarse, but only over this passage's FORWARD segment --
        ``n_forward_centers`` entries, one per forward coarse centre
        (``calculate_rf_beam_current_partial`` passes that count as
        ``n_points`` to ``rf_beam_current``).

        INDEX ORIGIN: FORWARD-SEGMENT-LOCAL, unlike the two whole-turn
        coarse grids below. Entry ``0`` is the first coarse centre of the
        forward segment, not of the turn, so a reader holding a whole-turn
        ``rf_centers`` index must subtract the forward offset
        ``len(rf_centers) - rf_centers_lengths[-1]`` -- which is exactly
        what ``cavity_response`` and ``_kernel_beam_current`` do. The
        backfill (already-elapsed) span at the head of the turn has no
        entry here at all, because it is replayed with ``no_beam=True``.

        SCALING: total beam current, NOT per cavity. It is never divided
        by ``n_cavities``: every cavity of the station is passed by the
        whole beam, so this is the current each single cavity sees, and it
        enters the per-cavity envelope step of ``_advance_coarse_voltage``
        directly.

        UNITS: amperes -- the demodulated beam charge [C] of
        ``rf_beam_current`` divided by the forward coarse sampling time.
        The sign follows the direction-signed charge convention of
        ``rf_beam_current`` (a counter-rotating beam gives the same gap
        current as a co-rotating one).
        """
        self.beam_current_fine_grid: NumpyArray | None = None
        """Beam current on the fine grid, in [A].

        GRID: fine -- the beam profile's own histogram grid, one entry per
        profile bin (``profile.n_bins``, sampled at ``profile.hist_x``).

        INDEX ORIGIN: profile-bin local, i.e. bunch-local time inside the
        profile window ``[profile.cut_left, profile.cut_right]``, reset
        every turn. It is not indexed against ``rf_centers`` at all.

        SCALING: total beam current, NOT per cavity (see the coarse
        sibling above).

        UNITS: amperes -- the demodulated beam charge [C] of
        ``rf_beam_current`` divided by ``profile.hist_step``.
        """
        self.antenna_voltage_coarse_grid: NumpyArray | None = None
        """Antenna voltage on the coarse grid, in [V].

        GRID: coarse, spanning the WHOLE passage -- ``len(rf_centers)``
        entries, i.e. this passage's backfill (already-elapsed) segments
        followed by its forward segment. ``reset_arrays`` sizes it from
        ``rf_centers`` every turn.

        INDEX ORIGIN: whole-turn -- entry ``i`` belongs to
        ``rf_centers[i]``, aligned one-to-one with the grid. (Beware when
        comparing against ``beam_current_forward_coarse_grid``, which is
        forward-segment-local.)

        SCALING: PER CAVITY -- the voltage of one single cavity of the
        station. The station total is this times ``n_cavities``; only the
        fine-grid antenna voltage below carries that factor already.

        UNITS: volts, as a complex IQ envelope in the antenna-voltage
        frame (amplitude ``abs``, phase ``angle``); it is not the
        instantaneous gap voltage.

        FRAME / COMPOSITION: this is the DEMODULATION-FRAME SUM of the two
        source-split components below,
        ``antenna_voltage_beam_coarse_grid +
        antenna_voltage_gen_coarse_grid * generator frame rotation``
        (see ``IQCavityFeedbackCoarseGrid._update_frame_rotations``). The
        components are the propagated state; this sum is (re)composed from
        them cell by cell: with the CURRENT passage's rotation over the
        forward span, and over the backfill span with the rotation of the
        phase accumulated up to each cell. With nothing driving the
        generator -- no controller, zero ``generator_current_bias``, and
        neither a carried generator current nor a carried
        generator-sourced voltage (an initial or pre-fill voltage seeds
        that one) -- the generator component is identically zero and this
        sum equals the beam component bit-for-bit, the composition adding
        an exact zero.
        """
        self.antenna_voltage_gen_coarse_grid: NumpyArray | None = None
        """Generator-sourced antenna voltage on the coarse grid, in [V].

        The generator-driven component of the (linear) envelope ODE:
        same grid, index origin and per-cavity scaling as
        ``antenna_voltage_coarse_grid``, propagated by the same coarse
        recursion but sourced by the generator current alone.

        FRAME: natively anchored to the piecewise DESIGN clock -- the
        generator current is injected as a constant per segment at each
        segment's own design frequency, which *are* samples of the design
        program, so this component does not carry the multi-section
        registration phase. It is rotated into the
        demodulation frame only when the sum above is composed. Stays
        identically zero while the generator current is zero and no
        initial/pre-fill voltage was given.
        """
        self.antenna_voltage_beam_coarse_grid: NumpyArray | None = None
        """Beam-sourced antenna voltage on the coarse grid, in [V].

        The beam-induced component of the (linear) envelope ODE: same
        grid, index origin and per-cavity scaling as
        ``antenna_voltage_coarse_grid``, propagated by the same coarse
        recursion but sourced by ``-I_beam / 2`` alone.

        FRAME: the demodulation frame -- deposits enter through the
        demodulated beam current (whose ``carrier_phase_offset``
        subtracted the station phase and the registration phase) and the
        readout adds the identical total back, closing
        the chain for every carried deposit exactly as before the split.
        With nothing driving the generator (see above) this component
        IS the former single state, bit-for-bit.
        """
        self.antenna_voltage_fine_grid: NumpyArray | None = None
        """Antenna voltage on the fine grid, in [V], times ``n_cavities``.

        GRID: fine -- the profile grid (``profile.n_bins`` entries at
        ``profile.hist_x``), integrated by ``cavity_response_fine`` from
        the coarse state at the centre BEFORE the forward span, propagated
        beam-free to ``profile.cut_left``.

        INDEX ORIGIN: profile-bin local (bunch-local time), like the fine
        beam current above.

        SCALING: TOTAL STATION -- and this is the one scaling divergence
        among the arrays: ``cavity_response_fine`` ends with
        ``antenna_voltage_fine_grid *= n_cavities``, while both coarse
        grids stay per cavity. That is what makes the readout
        ``relative_voltage_correction = abs(V_ant_fine) / station voltage``
        come out around 1, since the parent station's ``voltage`` is the
        total station voltage.

        UNITS: volts, complex IQ envelope (same frame as the coarse
        antenna voltage).
        """
        self.setpoint_feedforward: FeedforwardTable | None = None
        """Reference-side feedforward over the whole run, in [V].

        INDEX: the feedback's free-running cell clock (the count of
        tracked coarse cells, across spans, backfill replays, passages
        and turns), NOT the per-passage coarse grid -- so one table
        covers a run and needs no re-installing per passage. ``None``
        (the default) is no feedforward at all, and a cell the table
        does not cover gets an exact zero.

        The generator loop regulates the antenna voltage to a single
        scalar setpoint. Where the beam takes a large bite out of the
        cavity once per passage, that reference is a target the loop
        cannot hold: it saturates on the ripple, and a PI's anti-windup
        then freezes the integral for as long as it is clamped. Writing
        the voltage the loop *can* hold into this table makes the
        reference ``pi_setpoint + table``, so its authority is spent on
        what is left. UNITS: volts, in the IQ frame of
        :attr:`~blond.physics.feedbacks.generator_regulation.GeneratorRegulationMixin.pi_setpoint`.

        The caller owns the prediction; this class only applies it, and
        learns nothing. It does NOT flatten the ripple the beam sees,
        and cannot: on the muon-collider RCS1 the RF beam current peaks
        near 1100 A against 5 mA of generator headroom.
        """
        self.generator_current_feedforward: FeedforwardTable | None = None
        """Drive-side feedforward over the whole run, in [A].

        INDEX: the cell clock, as :attr:`setpoint_feedforward`. SCALING:
        per cavity, in the frame of ``generator_current_bias`` -- it is
        an addition to that bias, and the control law commands
        ``clamp(I_0 + I_ff + correction)``: the klystron limit and a
        PI's anti-windup both act on the sum. ``None`` (the default) is
        no feedforward, bit-identical to a feedback without the term.

        Both tables are read on controller samples only, since the
        command is formed there and held in between; one entry per
        ``controller_update_interval`` cells therefore loses nothing.
        Fed both -- the drive programme here and the voltage trajectory
        it is predicted to produce in :attr:`setpoint_feedforward` -- the
        loop sees no error where the prediction holds and regulates only
        the model's mistakes.

        It needs a controller to carry it (there is no other writer of
        the generator grid); for feedforward *without* feedback attach a
        zero-gain ``GeneratorCurrentPController``, which commands
        ``clamp(I_0 + I_ff)`` and keeps the klystron limit.
        """
        self.generator_current_coarse_grid: NumpyArray | None = None
        """Generator current on the coarse grid, in [A].

        GRID: coarse, spanning the WHOLE passage -- ``len(rf_centers)``
        entries, sized and seeded by ``reset_arrays`` (with the
        feedforward ``generator_current_bias``, except over the leading
        backfill cells, which hold the last commanded value).

        INDEX ORIGIN: whole-turn, aligned one-to-one with ``rf_centers``,
        exactly like ``antenna_voltage_coarse_grid``. Entry ``i`` is the
        current that DRIVES the step to cell ``i + 1``
        (``cavity_response`` reads index ``i - 1`` when updating ``i``).

        SCALING: PER CAVITY -- the current fed to one single cavity, the
        same convention as the coarse antenna voltage (the two are related
        by the per-cavity ``R_over_Q``). With a controller attached it is
        the controller's per-cavity output: its held command, or, when
        the controller carries a klystron pole
        (``klystron_time_constant``), the klystron's output chasing it.

        UNITS: amperes, complex IQ envelope.
        """
        self.generator_current_fine_grid: NumpyArray | None = None
        """Generator current on the fine grid, in [A].

        GRID: fine -- the profile grid (``profile.n_bins`` entries at
        ``profile.hist_x``), obtained in ``circuit_track`` by interpolating
        the FORWARD segment of ``generator_current_coarse_grid`` onto
        ``profile.hist_x``.

        INDEX ORIGIN: profile-bin local (bunch-local time), like the other
        two fine grids.

        SCALING: PER CAVITY -- it is an interpolation of the per-cavity
        coarse grid and is never multiplied by ``n_cavities`` (the factor
        is applied to the resulting fine antenna voltage instead).

        UNITS: amperes, complex IQ envelope.
        """

        # Number of RF stations in the ring, filled in on_run_simulation once
        # the ring is known. The default of one station is the conservative
        # choice for consumers that size buffers from it (see
        # n_rf_stations_in_ring): fewer stations means a wider grid margin.
        self._n_rf_stations_in_ring: int = 1

    def _resolve_main_harmonic(self, value):
        """
        Reduce a parent RF-station value to the tracked main harmonic.

        A :class:`SingleHarmonicRFStation` carries scalar RF quantities, while
        a multi-harmonic station carries a per-harmonic array that must be
        indexed by :attr:`harmonic_index`. Centralising the dispatch here keeps
        the RF-parameter properties (``omega_rf``, ``phi_rf`` etc.) to one line
        each and confines the ``isinstance`` check to a single place.

        Parameters
        ----------
        value
            The parent station's value: scalar for a single-harmonic station,
            per-harmonic array otherwise.

        Returns
        -------
        resolved
            The value at the tracked harmonic.
        """
        if isinstance(self._parent_rf_station, SingleHarmonicRFStation):
            return value
        return value[self.harmonic_index]

    def get_voltage_from_parent_rf_station(self) -> float:
        """
        Convenience function to get the voltage from the parent RF station.

        Returns
        -------
        voltage
            Voltage from the parent RF station, either at harmonic_index or the only one.
        """
        return self._resolve_main_harmonic(self._parent_rf_station.voltage)

    @abstractmethod  # pragma: no cover
    # NOTE: the debug helper ``plot_antenna_voltage`` moved to the test
    # plotting module
    # ``unittests/physics/feedbacks/accelerators/mucol/plotting.py``.
    def circuit_track(
        self,
        omega_input: float,
        no_beam: bool = False,
        start_index: int = 0,
        end_index: int = -1,
    ) -> None:
        r"""
        Advance the feedback circuit over a coarse-grid segment.

        Parameters
        ----------
        omega_input
            Frequency in the tracked segment.
        no_beam
            Beam dependant parts of the feedback can be skipped if this is True.
        start_index
            Index of the coarse grid at which to start computing the response.
        end_index
            Index of the coarse grid until which to compute the response.

        Notes
        -----
        This is meant to be implemented in the child class by the user.
        """
        pass

    @property
    def n_rf_stations_in_ring(self) -> int:
        """
        Number of RF stations in the ring this feedback belongs to.

        Counted against ``RFStationBaseClass``, so single- and multi-harmonic
        stations count alike. Consumers that size a per-turn buffer need it
        because one turn of coarse grid can overshoot by up to one section
        (see
        :class:`~blond.handle_results.observables.IQCavityFeedbackObservation`).

        Returns
        -------
        n_rf_stations_in_ring
            Number of RF stations; one until the simulation is initialised.
        """
        return self._n_rf_stations_in_ring

    @property
    def harmonic(self) -> float:
        """
        Harmonic number of the parent cavity at harmonic_index.

        Returns
        -------
        harmonic
            Harmonic number of the parent cavity at harmonic_index.
        """
        if isinstance(self._parent_rf_station, SingleHarmonicRFStation):
            return self._parent_rf_station.get_main_harmonic()
        else:
            return self._parent_rf_station.harmonic[self.harmonic_index]

    def _refuse_rf_frequency_offset(self) -> None:
        """
        Refuse an RF-frequency offset on the parent station.

        This feedback anchors its envelope frames to the design RF, and a
        global frequency loop is incompatible with the MuCol architecture,
        so the station's ``delta_omega_rf`` at this feedback's harmonic
        must stay exactly zero. Checked at run start and at every passage,
        which also catches an offset written during the run.

        Raises
        ------
        NotImplementedError
            If the parent station's ``delta_omega_rf`` is not zero at this
            feedback's harmonic.
        """
        offset = self._parent_rf_station.delta_omega_rf
        if offset is None:
            return
        offset = self._resolve_main_harmonic(offset)
        if offset != 0.0:
            raise NotImplementedError(
                "IQCavityFeedbackCoarseGrid does not support an RF-frequency "
                f"offset: the parent station has delta_omega_rf = {offset} "
                "rad/s. The feedback runs on the design RF; leave "
                "delta_omega_rf at zero (no global frequency loop)."
            )

    @property
    def phi_rf_loop(self) -> float:
        """
        Per-station phase-loop offset of the parent cavity.

        The offset a
        :class:`~blond.physics.feedbacks.station_phase_loop.StationPhaseLoop`
        writes into the station's RF phase. A phase STEP: it is
        the station clock the frame rotations use, and where it changes
        from
        one coarse cell to the next the carried beam-sourced envelope is
        counter-rotated by the change (``_update_frame_rotations``, the
        per-cell beam step rotations). Exactly ``0.0`` without such a
        loop.

        Returns
        -------
        phi_rf_loop
            The parent station's current offset [rad].
        """
        return float(self._parent_rf_station.phi_rf_loop)

    @property
    def phi_rf_design(self) -> float:
        """
        Design RF phase of the parent cavity at harmonic_index.

        A change between two passages moves the RF reference like a
        phase-loop step, and the carried beam-sourced envelope is
        counter-rotated by it (``_update_frame_rotations``).

        Returns
        -------
        phi_rf_design
            The parent station's design phase [rad].
        """
        return float(
            self._resolve_main_harmonic(self._parent_rf_station.phi_rf_design)
        )

    @property
    def omega_rf_design(self) -> float:
        """
        Design RF frequency of the parent cavity at harmonic_index.

        Returns
        -------
        omega_rf_design
            Design RF frequency of the parent cavity at harmonic_index.
        """
        return self._resolve_main_harmonic(
            self._parent_rf_station.omega_rf_design
        )

    @property
    def omega_rf(self) -> float:
        """
        Actual RF frequency of the parent cavity at harmonic_index.

        Returns
        -------
        omega_rf_actual
            Actual RF frequency of the parent cavity at harmonic_index.
        """
        return self._resolve_main_harmonic(self._parent_rf_station.omega_rf)

    @property
    def phi_rf(self) -> float:
        """
        Actual RF phase of the parent cavity at harmonic_index.

        Returns
        -------
        phi_rf_actual
            Actual RF phase of the parent cavity at harmonic_index.
        """
        return self._resolve_main_harmonic(self._parent_rf_station.phi_rf)

    @property
    def t_rev(self) -> float:
        """
        Revolution time based on the harmonic and the design frequency.

        Returns
        -------
        t_rev
            Revolution time based on the harmonic and the design frequency.
        """
        return float((2 * np.pi * self.harmonic) / self.omega_rf_design)

    @property
    def sampling_time_coarse(self) -> float:
        """
        Coarse step evaluated on the RF frequency [s].

        ``n_rf_periods_per_coarse_grid`` periods of ``omega_rf``. The grid
        itself is generated on the design clock,
        ``2 * pi / omega_rf_design`` (see ``rf_center_grid``); the two
        agree because the feedback refuses an RF-frequency offset. Take
        grid geometry from the design frequency, not from this value.

        No tracking code reads it. Its one consumer, the forward-Euler
        step-size check, was removed with the Euler coarse step on
        2026-09-11; it remains a public, user-facing estimate of the coarse
        cell width, e.g. in the remedy of the fine-grid causality error.

        Returns
        -------
        sampling_time_coarse
            Coarse step on the RF frequency [s].
        """
        return self.n_rf_periods_per_coarse_grid * 2 * np.pi / self.omega_rf

    @property
    def station_voltage_coarse_grid(self) -> NumpyArray:
        """
        Parent rf station voltage replicated over the coarse grid [V].

        The *total* station voltage (all cavities of this station), one value
        per coarse sample, at phase 0 by construction. Its phase is the
        frame the readout ``phase_correction`` is referenced to; the readout
        takes that phase from the scalar station voltage and does not build
        this array.

        This is not the controller setpoint. The PI regulates to
        ``pi_setpoint``, which is the explicit per-cavity ``voltage_setpoint``
        given at construction, or -- when that is None -- this station voltage
        divided by ``n_cavities``.

        Returns
        -------
        station_voltage_coarse_grid
            Station voltage on the coarse grid [V].
        """
        return (
            np.ones_like(self.antenna_voltage_coarse_grid)
            * self.get_voltage_from_parent_rf_station()
        )


class IQCavityFeedbackCoarseGrid(
    IQCavityFeedbackBase, RFCenterGridMixin, GeneratorRegulationMixin
):
    r"""
    Cavity feedback that tracks the antenna voltage on a coarse time grid.

    New to cavity feedback? The vocabulary used throughout (antenna voltage,
    IQ envelope, coarse vs fine grid, ``R/Q``, ``Q_L``, beam loading, kick,
    the reference clocks) is defined in the "Concepts and notation" section
    of :ref:`mucol_cavity_feedback_overview`.

    The antenna voltage is advanced on a coarse grid (the ``rf_centers``) with
    the exact exponential propagator of the cavity-envelope ODE for a source
    held constant over each step; see ``cavity_response`` and, for the
    derivation, ``_advance_coarse_voltage``.

    By default (no ``controller``) the generator current is a constant value
    (``generator_current_bias``). Passing a
    :class:`~blond.physics.feedbacks.generator_current_controller.GeneratorCurrentController`
    instead turns it into a regulated generator current: each coarse-grid
    step the feedback forms the antenna-voltage error in the *kick frame*
    -- ``V_set - V_sum[n] * exp(+i (gap + phi_acc[n]))``, the envelope the
    station actually applies, ``phi_acc[n]`` being the grid-vs-carrier
    phase accumulated up to cell ``n`` (the forward segment's value over
    the whole forward span) -- and lets the controller convert it into the
    generator current (see ``_update_generator_current``). All control
    tuning (gains, loop delay, klystron limit) lives on the controller.

    Where this sits in the turn: the parent RF station first applies its
    scheduled parameters for this passage, then calls this feedback's
    ``_track``, which rebuilds the coarse grid, demodulates the beam
    current, advances the envelope and finally writes
    ``relative_voltage_correction`` and ``phase_correction``; only after
    that does the station advance the beam reference
    (``track_reference``) and build the interpolated kick out of those two
    arrays (``calc_gap_voltage_with_feedbacks``). So the
    antenna voltage computed during a passage shapes THAT SAME passage's
    kick, not the next one's -- the loop is closed within the turn.

    Parameters
    ----------
    profile
        Static profile the feedback should act on.
    R_over_Q
        R/Q of one whole (multi-cell) cavity, not of one cell, in the circuit
        convention ``V^2 / (2 omega U)``: half the linac value, so a nine-cell
        TESLA cavity is 518, not 1036 Ohm -- the
        convention of ``Resonators``.
    Q_L
        Loaded quality factor of the cavity.
    generator_current_bias
        Constant generator-current bias [A]: the value the controller
        regulates around, and the generator current itself when no
        controller is attached.
    n_cavities
        Number of cavities connected to the feedback.
    initial_voltage
        Initial voltage [V].
    n_rf_periods_per_coarse_grid
        Width of one coarse-grid step, expressed in RF periods, i.e. the
        sampling period is ``n_rf_periods_per_coarse_grid * t_rf``. An integer
        ``>= 1`` places one coarse point every ``n`` RF periods (the standard
        mode). A fractional value in ``(0, 1)`` is the *sub-stepping* mode:
        several coarse points per RF period (see Notes). Default is 1.
    delta_omega_cavity_resonance
        Cavity detuning ``omega_res - omega_rf`` in [rad/s]; positive means
        the resonance is above the RF, and the free envelope then rotates
        as ``exp(+i delta_omega_cavity_resonance t)``. It is held
        relative to the moving RF frequency, i.e. a perfect tuner: under a
        ramp the resonance follows the RF. (A fixed-tune cavity on a ramp
        needs ``delta_omega_cavity_resonance`` reprogrammed.) Applied to the cavity response as a per-step phase
        rotation, but *not* to the coarse-grid spacing (see
        Notes). Default is 0.
    second_order_fine_grid_solver_enable
        If True, integrate the fine-grid cavity response with the second-order
        (trapezoidal / Crank-Nicolson) solver instead of the default
        first-order forward-Euler one. The second-order solver is much more
        accurate at coarse profile binning (its error scales as the bin size
        squared rather than linearly). Default is False.
    controller
        Optional generator-current controller (a
        :class:`~blond.physics.feedbacks.generator_current_controller.GeneratorCurrentController`)
        that converts the antenna-voltage error into the generator current.
        If None, the generator current stays at the constant value
        ``generator_current_bias``.
    voltage_setpoint
        Explicit **per-cavity** voltage setpoint in the IQ frame [V] used to
        form the error the controller acts on. Reachable as ``pi_setpoint``;
        if None, ``pi_setpoint`` derives it from the parent rf station as
        station voltage / ``n_cavities``. Distinct from the read-only
        ``station_voltage_coarse_grid`` property, which is the *total*
        station voltage over the coarse grid. Must be real and positive
        (phase 0): the station's phase correction is referenced to the
        station voltage at phase 0, so a rotated setpoint would be regulated
        but not applied -- a non-real value raises ``ValueError``. Rotate
        ``phi_rf`` on the station instead.
    controller_update_interval
        Coarse cells between controller updates [1]. The coarse grid is the
        *cavity model's* step -- one RF period per cell by default, so
        1.3 GHz on an RCS -- and no LLRF samples that fast. This decouples
        the two rates: the controller is evaluated every
        ``controller_update_interval``-th cell and its command is held
        (zero order) over the cells in between, exactly as a digital loop
        holds its DAC between samples, while the cavity recursion keeps
        stepping every cell. Default 1, which regulates on every cell as
        before. Note that the controller's own ``n_delay`` then counts
        *controller* samples, not coarse cells, so a physical loop delay
        must be discretised on ``controller_update_interval * coarse step``.
    n_pretrack
        Feedforward cavity fill budget in turns. If given, the initial antenna
        voltage is seeded (in ``on_run_simulation``) from the constant-current
        fill of the cavity instead of the scalar ``initial_voltage``; see
        :func:`~blond.physics.feedbacks.cavity_solvers.pretrack_fill_voltage`. The
        fill uses the constant ``generator_current_bias`` only -- the
        controller, if any, acts on the tracked turns after injection, and it
        is evaluated on the *design* RF clock, the clock the coarse recursion
        it seeds is driven at. Default None (start from ``initial_voltage``).
    injection_voltage
        Target ``|V_ant|`` [V] at injection. When set (requires ``n_pretrack``)
        the seed is the fill transient at the moment ``|V_ant|`` first reaches
        this value, i.e. the beam is injected part-way through the fill.
        Default None (seed from the fill after ``n_pretrack`` turns).
    harmonic_index
        Index into the parent station's harmonic list that this feedback
        regulates: every RF parameter (``omega_rf``, ``phi_rf``, the
        station voltage, ...) and the coarse-grid design frequency are
        read at this harmonic. This is only the default used while the
        feedback is unattached: ``attach_cavity_feedback`` (and the
        station constructor, which routes through it) overrides it with
        the slot the feedback is placed at in ``cavity_feedback_list``
        -- the slot is authoritative. A ``cavity_feedback_list`` mutated
        directly after the attach is still caught at run start (see
        ``_validate_multi_harmonic_slot``); a single-harmonic station
        only has harmonic 0. Must be integral -- ``int``, ``np.integer``
        or integral ``float``; a fractional value is rejected. Default
        is 0.
    setpoint_feedforward
        Reference-side feedforward over the whole run [V], a
        :class:`~blond.physics.feedbacks.feedforward_table.FeedforwardTable`
        on this feedback's cell clock; see :attr:`setpoint_feedforward`.
        Default ``None``, which is bit-neutral.
    generator_current_feedforward
        Drive-side feedforward over the whole run [A], added to the bias
        inside the control law, before the klystron clamp; see
        :attr:`generator_current_feedforward`. Requires a ``controller``.
        Default ``None``, which is bit-neutral. Neither table is computed
        here: a model inversion or a shot-to-shot learner owns it.

    Notes
    -----
    **The coarse grid (** ``_rf_centers`` **).** Everything this class
    computes is indexed by this one array: the coarse antenna voltage, the
    coarse generator current and the forward beam current are all sampled
    on it, and the fine (profile) grid is seeded from the entry before
    its forward span, propagated beam-free to the window start. It has two properties that a reader will not guess from the
    array itself, and they are independent of one another.

    *Segment-local times, hence NOT globally monotonic.* One passage's
    grid is built as an ordered list of ``RFCenterSegment`` records -- one
    per backfill frequency segment, plus the forward segment --
    and ``_rebuild_grid_arrays`` simply concatenates their ``centers``.
    Each segment's centres start near zero *in that segment's own frame*
    (see ``_generate_rf_centers``), so the flat array rises inside a
    segment and drops back to about ``t_rf / 2`` at every segment
    boundary. ``_rf_centers[k]`` is therefore NOT an absolute time:
    placing it globally would need the durations of all preceding
    segments. That is why ``_preceding_segment_residual`` exists, and why
    the coarse step into the first cell of segment ``j`` is
    ``residual_{j-1} + _rf_centers[start_j]`` instead of a difference of
    two neighbouring entries. Differencing ACROSS a segment boundary is
    meaningless (it comes out negative).

    *Phase-consistent, but not uniformly spaced in time.* Every centre
    sits at the same RF phase -- the falling-edge zero of
    ``sin(omega t)``, half an RF period into the bucket -- laid out on the
    DESIGN clock (``calc_omega_rf_design``). Station phases never move
    that seed: ``phi_rf_design`` and the phase-loop offset enter only as
    demodulation/readout phases, never as grid geometry. The step, however, is
    ``n_rf_periods_per_coarse_grid * t_rf`` with the *design* ``t_rf`` OF
    THAT SEGMENT, and that period changes from segment to segment and
    from turn to turn under acceleration. Measured on a two-section
    accelerating ring: ``np.diff`` of a segment reproduces its own
    ``n * t_rf`` to ~1e-21 s, while the segment period itself shrinks by
    ~1e-15 s from one segment to the next. So the spacing is exact within
    a segment and different in the next one -- do not read a single
    constant ``dt`` off the flat array.

    The sub-stepping mode (``n_rf_periods_per_coarse_grid < 1``, see
    below) keeps the first property and drops the second's seed: there a
    segment's centres continue the previous segment's tiling -- one full
    *previous* step after its last centre, i.e. a first local centre of
    ``step_previous - residual_previous`` -- rather than restarting at the
    bucket's falling edge, so they are continuation samples and not bucket
    centres. Measured, that first local centre is only near ``t_rf / 2``
    while the carried residual is still ~0 (the very first turn) and sits
    at ~0 from the second turn on. The grid stays segment-local either
    way, and the local clock still restarts at every segment.

    **Diagnostics.** The switches that record grid snapshots
    (``debug``), re-check the grid every passage
    (``validate_grid_each_turn``) or end the passage after the grid
    without a correction (``grid_only_no_correction``) are not part of
    this class. Only tests consume them, so they live on the test variant
    ``blond.testing.cavity_feedback.DiagnosticIQCavityFeedbackCoarseGrid``,
    which tracks bit-for-bit like this class with all three off.

    **Sub-stepping (** ``n_rf_periods_per_coarse_grid`` **< 1).** A
    fractional ``n`` places several coarse samples per RF period,
    ``dt = n_rf_periods_per_coarse_grid * t_rf``. The coarse step is exact
    for any step length -- it integrates the decay and the detuning rotation
    in closed form for a source held over the step (see
    ``_advance_coarse_voltage``) -- so sub-stepping is not needed for
    stability at low ``Q_L`` or large detuning. What it changes is the
    sampling: the generator command is held, and the controller stepped,
    over shorter cells, and the beam current is binned onto them. In this
    mode the coarse grid no longer re-aligns to an RF bucket each turn; the
    centres tile continuously across the turn boundary (see
    ``_generate_rf_centers``). That tiling makes the demodulation frame one
    previous coarse step, ``omega * dT = 2 pi n``, an odd multiple of ``pi``
    only at ``n = 0.5``, so ``0.5`` is the only sub-step
    ``_assert_demodulation_frame_aligned`` accepts once the beam loading is
    observable.

    **RF-frequency offset: not supported.** The coarse grid, the
    beam-current demodulation carrier and the generator drive all run on
    the *design* RF clock (see ``forward_segment_omega_design``). A station
    RF-frequency offset ``delta_omega_rf`` (a global frequency loop) is
    incompatible with the MuCol architecture, so the feedback refuses one
    other than zero, at run start and at every passage
    (``_refuse_rf_frequency_offset``). Note this is the RF *frequency*
    offset of the parent station, distinct from the
    ``delta_omega_cavity_resonance`` constructor argument above (the
    cavity *resonance* detuning), which enters the cavity response as a
    per-step phase rotation and does not move the grid.
    """

    # Compile the per-cell coarse-envelope recursion to a numba host kernel
    # (see :mod:`~blond.physics.feedbacks.envelope_kernel`). The pure-Python
    # path is kept as the readable reference and the fallback for degenerate
    # (coincident) coarse steps; klystron-limit saturation is handled inside
    # the kernel. Set ``False`` on an instance to force the reference path.
    use_numba_envelope_kernel: bool = True

    # Every passage re-histograms the passing beam into ``profile``
    # (``calculate_rf_beam_current_partial``) before anything here reads
    # its line density, so the counter-rotating placement check needs no
    # ring occurrence of this profile to know each beam reads its own
    # histogram (``MainloopCounterRotatingBeams._live_consumed_profiles``).
    histograms_own_profile: bool = True

    def __init__(
        self,
        profile,
        R_over_Q: float,
        Q_L: float,
        generator_current_bias: complex,
        n_cavities: int | float,
        initial_voltage: float = 30.0e6,
        n_rf_periods_per_coarse_grid: int = 1,
        delta_omega_cavity_resonance: float = 0.0,
        second_order_fine_grid_solver_enable: bool = False,
        controller: GeneratorCurrentController | None = None,
        voltage_setpoint: complex | None = None,
        controller_update_interval: int = 1,
        n_pretrack: int | None = None,
        injection_voltage: float | None = None,
        harmonic_index: int = 0,
        setpoint_feedforward: FeedforwardTable | None = None,
        generator_current_feedforward: FeedforwardTable | None = None,
    ):
        super().__init__(
            profile=profile,
            n_cavities=n_cavities,
            harmonic_index=harmonic_index,
            n_rf_periods_per_coarse_grid=n_rf_periods_per_coarse_grid,
        )

        self.setpoint_feedforward = setpoint_feedforward
        self.generator_current_feedforward = generator_current_feedforward
        self.R_over_Q = R_over_Q
        self.Q_L = Q_L

        self.delta_omega_cavity_resonance = delta_omega_cavity_resonance
        # self._segments is the single source of truth for the per-turn coarse
        # grid; rf_centers / rf_centers_lengths are derived from it (see
        # _rebuild_grid_arrays) so the flat arrays the tracking loop indexes can
        # never desync from the segment list.
        self._segments: list[RFCenterSegment] = []
        self._rf_centers = np.zeros(0)
        """Flat coarse-grid centre times [s] of the current passage.

        The concatenation of the per-segment ``centers`` of ``_segments``,
        rebuilt by ``_rebuild_grid_arrays``. Every other quantity of this
        class is indexed by it, which is why its two counter-intuitive
        properties -- the entries are segment-LOCAL times (so the array is
        not globally monotonic) and the step is the design ``t_rf`` of the
        segment it belongs to (so the spacing is not one constant ``dt``)
        -- are spelled out in "The coarse grid" under Notes in the class
        docstring. Read that before indexing or differencing this array.
        """
        self._rf_centers_lengths = np.zeros(0, dtype=int)
        # Unfilled tail [s] between the last coarse centre generated
        # BEFORE the current passage and that passage; the
        # demodulation frame of calculate_rf_beam_current_partial. The
        # 0.0 here is a placeholder: the design RF period is not known
        # yet, so the first _close_previous_turn_grid replaces it with
        # the tiling-consistent first-passage value (see its FIRST
        # PASSAGE note). Without that continuation a station that is the
        # ring's FIRST reference-altering element generates no backfill
        # on turn 0 and demodulates that turn pi out of phase -- the
        # beam-induced voltage then comes out with the wrong sign.
        self._residual_time_last_rf_centers_calculation = 0.0
        # Residual [s] the PREVIOUS turn's last segment ended on. The first
        # segment of a turn steps across the turn boundary from it; the live
        # scalar above cannot serve, because by the time the grid is walked
        # it has been overwritten by THIS turn's last-generated segment (see
        # _preceding_segment_residual).
        self._residual_time_carried_into_turn: float | None = None
        # The forward segment the PREVIOUS passage ended on. Its ``omega``
        # is the carrier the envelope carried into this passage was
        # demodulated against, and its ``accumulated_phase`` is what this
        # passage's backfill segments continue from (see
        # RFCenterGridMixin._backfill_accumulated_phases). ``None`` before
        # this station's first passage.
        self._forward_segment_carried_into_turn: RFCenterSegment | None = None

        self._ring_circumference: float | None = None

        self._reference_altering_elements: (
            tuple[AltersReference, ...] | None
        ) = None
        self._reference_altering_elements_reverse: (
            tuple[AltersReference, ...] | None
        ) = None
        self._own_index_in_reference_list: int | None = None
        self._own_index_in_reference_list_reverse: int | None = None

        self._forward_segment_omega_design: float | None = None
        self._forward_tracking_time: float | None = None
        self._tracked_forward_until_element: AltersReference | None = None
        self._last_segment_omega_design: float | None = None
        # The residual tail expressed in RF PERIODS, i.e. a fraction, not a
        # count: ``rf_center_grid`` assigns
        # ``_residual_time_last_rf_centers_calculation / t_rf`` to it. It was
        # annotated ``int``, which the assignment never honours (only the
        # ``int(...)`` truncation at its n != 1 read site does).
        self._residual_taps_last_rf_centers_calculation: float = 0.0

        self._backfill_time_array: NumpyArray | None = None
        self._backfill_segment_omega_design_list: NumpyArray | None = None

        self._reference_state_until_tracked: ReferenceCoordinates | None = None
        self._last_tracked_turn_frwrd: int = 0
        self._last_tracked_beam_state_frwrd: bool | None = None

        self._init_passage_tracking_state()

        self._init_turn_boundary_carries()

        self._init_voltage = initial_voltage

        self._second_order_fine_grid_solver_enable = (
            second_order_fine_grid_solver_enable
        )

        self._generator_current_bias = generator_current_bias

        # --- Optional generator-current controller ---
        # When ``controller`` is None the generator current stays at the
        # constant value (pure constant-current drive). Otherwise the
        # controller converts the antenna-voltage error into the generator
        # current; see _update_generator_current. All control tuning lives on
        # the controller, not on this feedback.
        self._controller = controller
        # Setpoint policy (the real-and-positive rule and its rationale)
        # lives with ``pi_setpoint`` on GeneratorRegulationMixin.
        self._validate_voltage_setpoint(voltage_setpoint)
        self._voltage_setpoint = voltage_setpoint
        self._omega_input_for_pi: float | None = None
        # Sampling rate of the loop, in cavity-model steps. The phase is the
        # free-running clock: it counts coarse cells across spans and turns,
        # so a segment boundary or a passage does not re-phase the LLRF.
        if (
            int(controller_update_interval) != controller_update_interval
            or controller_update_interval < 1
        ):
            raise ValueError(
                "controller_update_interval must be a positive whole "
                f"number of coarse cells, got "
                f"{controller_update_interval!r}"
            )
        self._controller_update_interval = int(controller_update_interval)
        self._controller_update_phase = 0
        # Cells tracked so far, the cell clock a station-attached phase
        # loop is run on (``_controller_update_phase`` is its residue
        # modulo the update interval).
        self._cells_tracked: int = 0
        # Cell clock at the first cell of the standing coarse grid: it
        # places a grid index on the clock (``_cell_clock_of``), which is
        # what the feedforward tables are indexed on and what reads a
        # passage back onto it (``coarse_grid_first_cell``).
        self._grid_first_cell: int = 0
        # Per-cell phase-loop offsets a clocked loop produced for the
        # passage being tracked (backfill cells, then the forward offset);
        # ``None`` without a loop.
        self.phase_loop: StationPhaseLoop | None = None
        """The beam phase loop this feedback clocks, if any (set by
        :class:`~blond.physics.feedbacks.station_phase_loop.StationPhaseLoop`
        on construction). It is run on this feedback's controller samples
        and its output is carried into the parent station's
        ``phi_rf_loop`` cell by cell; a feedback carries at most one."""

        self._clocked_phase_loop_offsets: NumpyArray | None = None

        # --- Optional feedforward cavity pre-fill / injection matching ---
        # When n_pretrack is set, on_run_simulation seeds the initial antenna
        # voltage from the constant-current (feedforward) cavity fill instead
        # of the scalar initial_voltage; with injection_voltage the seed is the
        # fill transient at the point |V_ant| reaches that target. The PI
        # controller, if any, only acts on the tracked turns after injection.
        self.n_pretrack = n_pretrack
        self.injection_voltage = injection_voltage
        if self.injection_voltage is not None and self.n_pretrack is None:
            raise ValueError(
                "injection_voltage requires n_pretrack (the cavity fill "
                "budget in turns); set n_pretrack or drop injection_voltage."
            )

    @property
    def rf_centers(self) -> NumpyArray:
        """
        Flat coarse-grid centre times of the current passage, in [s].

        The stated read surface of ``_rf_centers``: the concatenation of
        the per-segment ``centers`` of ``_segments``. The whole-turn
        coarse quantities of this class are indexed by it; the one
        coarse array that is not is
        ``beam_current_forward_coarse_grid``, which is
        forward-segment-local and has to be reached through
        :attr:`forward_offset` (see the INDEX ORIGIN paragraph of that
        attribute's docstring). Its own two counter-intuitive
        properties -- the entries are segment-LOCAL times (the array is
        not globally monotonic) and the step is the design ``t_rf`` of
        the segment an entry belongs to (the spacing is not one constant
        ``dt``) -- must be read in "The coarse grid" under Notes in the
        class docstring before indexing or differencing it.

        Read-only on purpose: ``_segments`` is the source of truth of the
        grid and ``_rebuild_grid_arrays`` derives this array from it.
        Assigning here would write the flat array alone and desync it
        from the segment list the recorded grid is reconstructed from.

        Returns
        -------
        rf_centers
            Coarse-grid centre times of the current passage, in [s].
        """
        return self._rf_centers

    @property
    def rf_centers_lengths(self) -> NumpyArray:
        """
        Number of coarse cells each grid segment contributed.

        The stated read surface of ``_rf_centers_lengths``: entry ``j``
        is the length of segment ``j`` of :attr:`rf_centers`, in grid
        order, so the last entry is the forward (real passage) segment
        and the entries before it are the backfill reconstruction.

        Read-only for the same reason as :attr:`rf_centers`: both flat
        arrays are derived from ``_segments`` by ``_rebuild_grid_arrays``,
        and writing one here would desync it from that source of truth.

        Returns
        -------
        rf_centers_lengths
            Cell count per segment of the current passage's coarse grid.
        """
        return self._rf_centers_lengths

    @property
    def forward_offset(self) -> np.integer:
        """
        Index origin conversion, whole-turn to forward-segment index.

        ``len(rf_centers) - rf_centers_lengths[-1]``, i.e. the number of
        backfill cells preceding the forward segment. A whole-turn coarse
        index minus this offset is the matching index into the
        forward-segment-local ``beam_current_forward_coarse_grid`` (see
        the INDEX ORIGIN paragraph of that attribute's docstring), which
        is the one coarse array that is not whole-turn indexed.

        Read-only: it is derived from the two flat arrays, which are
        themselves derived from ``_segments``.

        Returns
        -------
        forward_offset
            Number of coarse cells before the forward segment, as a
            ``numpy.integer`` and NOT a Python ``int``:
            :attr:`rf_centers_lengths` is an integer array, so
            subtracting its last entry yields a NumPy scalar. That is
            deliberate -- the value stays bit-for-bit the expression its
            callers used to open-code. It indexes and slices exactly
            like an ``int``; a caller that needs a true Python ``int``
            (a JSON payload, a type-checked signature) should cast it,
            the way ``observables.py`` does with ``int(...)``.

        Raises
        ------
        IndexError
            If the coarse grid has not been built yet:
            ``_rf_centers_lengths`` stays empty until the first passage
            fills it, and there is then no last segment to subtract.
            The other coarse readers of this class fail the same way, so
            read this only once the feedback has tracked a passage.
        """
        return len(self._rf_centers) - self._rf_centers_lengths[-1]

    @property
    def controller_update_interval(self) -> int:
        """
        Coarse cells between controller updates [1].

        Returns
        -------
        interval
            1 regulates on every cavity-model step; ``x`` samples the loop
            ``x`` times slower and holds the command in between.
        """
        return self._controller_update_interval

    def _init_turn_boundary_carries(self) -> None:
        """
        Initialise the turn-boundary carries of the coarse recursion.

        The two antenna-voltage components are the propagated state (see
        :meth:`reset_arrays` / :meth:`cavity_response`); the un-suffixed
        value is the carried demodulation-frame SUM, kept for diagnostics
        and the coincident-first-cell duplication.
        """
        self._last_val_ant_voltage: complex = 0.0
        self._last_val_ant_voltage_gen: complex = 0.0
        self._last_val_ant_voltage_beam: complex = 0.0
        self._last_val_generator_current: float = 0.0
        self._last_rf_centers_entry: float | None = None

    def _init_passage_tracking_state(self) -> None:
        """
        Initialise the per-passage bookkeeping attributes.

        Groups the state written once per ``_track`` call: the
        simultaneous counter-rotating passage detection (the arrival time
        and direction of the previous ``_track`` call, plus the
        coarse-cell width of its forward grid as the coincidence
        tolerance), the forward segment's accumulated grid-vs-carrier
        phase of this passage, and the frame rotations derived from it.
        The accumulated phase itself is not state of the feedback: each
        coarse-grid segment record stores it
        (``RFCenterSegment.accumulated_phase``); the copy here is the
        passage's, which the demodulation and the readout share.
        """
        self._last_track_arrival_time: float | None = None
        self._last_track_is_counter_rotating: bool | None = None
        self._last_forward_cell_width: float | None = None
        # The forward segment's accumulated grid-vs-carrier phase at this
        # passage: subtracted by the demodulation and added back by the
        # readout. Exactly 0.0 without multi-section acceleration.
        self._forward_accumulated_phase: float = 0.0
        # Per-passage frame rotations (see ``_update_frame_rotations``);
        # exactly unity until a passage computes them, which is also the
        # neutral value for direct (test) driving of the cell loops.
        self._generator_frame_rotation: complex = 1.0 + 0.0j
        self._kick_frame_rotation: complex = 1.0 + 0.0j
        self._pi_error_frame_rotation: complex = 1.0 + 0.0j
        # The phase-loop offset in force at the end of the previous
        # passage: the first cell of the next grid steps from it (see
        # ``_update_frame_rotations``).
        self._phi_rf_loop_seen: float = 0.0
        # The station's design phase at the previous passage; a change is a
        # step of the RF reference like a phase-loop step (see
        # ``_update_frame_rotations``). ``None`` before the first passage.
        self._phi_rf_design_seen: float | None = None
        # Grid-local index of the cell whose phase-loop offset the fine
        # grid, the readout and the kick of the current passage run in:
        # the bunch's own cell with a clocked loop, the first forward cell
        # otherwise (set by ``_clock_phase_loop``). The fine solve's seed
        # is counter-rotated by every step up to it
        # (``_beam_step_rotation_into_readout_frame``).
        self._readout_frame_cell: int = 0
        # Per-cell rotations of the current passage's grid, backfill cells
        # first, then the forward span (see ``_update_frame_rotations``):
        # the generator and kick frame rotations, the PI-error rotation
        # into the actuator frame, and the counter-rotation of the carried
        # beam-sourced envelope where the phase-loop offset steps between
        # a cell and the one before. Empty until a passage computes them;
        # every cell beyond them -- any grid driven directly rather than
        # through ``_track`` -- takes the per-passage scalars above and
        # unity for the step.
        self._cell_generator_frame_rotations: NumpyArray = np.zeros(
            0, dtype=np.complex128
        )
        self._cell_kick_frame_rotations: NumpyArray = np.zeros(
            0, dtype=np.complex128
        )
        self._cell_pi_error_frame_rotations: NumpyArray = np.zeros(
            0, dtype=np.complex128
        )
        self._cell_beam_step_rotations: NumpyArray = np.zeros(
            0, dtype=np.complex128
        )
        # The phase-loop offset of every cell of the current grid [rad].
        self._cell_phase_loop_offsets: NumpyArray = np.zeros(0)

    def _validate_multi_harmonic_slot(self) -> None:
        """
        Enforce slot/index agreement on a multi-harmonic parent station.

        ``MultiHarmonicRFStation.calc_gap_voltage_with_feedbacks``
        applies each feedback's ``phase_correction`` /
        ``relative_voltage_correction`` at the feedback's LIST slot
        (``enumerate(cavity_feedback_list)``), while the feedback
        computes them from the RF parameters at its OWN
        ``harmonic_index``. If the two disagree, corrections computed
        from harmonic A are silently applied to harmonic B -- no crash,
        wrong physics. Hence this run-start check: locate SELF in the
        parent's ``cavity_feedback_list`` by identity and require the
        slot to equal ``harmonic_index``.

        Run-start, not construction: the parent station is attached
        AFTER this feedback is built (``attach_cavity_feedback`` calls
        ``set_parent_rf_station``, typically from the station's own
        ``__init__`` with the feedback as an argument), so ``__init__``
        cannot see it. ``on_run_simulation`` is the first hook that both
        knows the parent and still precedes every grid build -- the same
        reason the first passage's demodulation frame is seeded there.

        Raises
        ------
        ValueError
            If this feedback is missing from the parent's
            ``cavity_feedback_list``, or occupies a slot different from
            its ``harmonic_index``.
        """
        if not isinstance(self._parent_rf_station, MultiHarmonicRFStation):
            return
        slots = [
            index
            for index, feedback in enumerate(
                self._parent_rf_station.cavity_feedback_list
            )
            if feedback is self
        ]
        if not slots:
            raise ValueError(
                f"{type(self).__name__} has a MultiHarmonicRFStation "
                "parent, but is not in that station's "
                "cavity_feedback_list, so the station would never apply "
                "its corrections. Pass the feedback to the station "
                "(cavity_feedback=..., "
                f"harmonic_index={self.harmonic_index}) when building "
                "it, instead of only setting the parent station."
            )
        if len(slots) > 1:
            raise ValueError(
                f"{type(self).__name__} occupies several slots "
                f"({slots}) of the parent MultiHarmonicRFStation's "
                "cavity_feedback_list. One feedback instance regulates "
                "one harmonic; build a separate feedback per harmonic."
            )
        slot = slots[0]
        if slot != self.harmonic_index:
            raise ValueError(
                f"{type(self).__name__} regulates the RF parameters of "
                f"harmonic_index={self.harmonic_index}, but occupies "
                f"slot {slot} of the parent MultiHarmonicRFStation's "
                "cavity_feedback_list, where "
                "calc_gap_voltage_with_feedbacks would silently apply "
                f"its corrections to harmonic {slot}. Construct the "
                f"feedback with harmonic_index={slot}, or place it at "
                f"slot {self.harmonic_index} when building the station."
            )

    @requires(["RFStationBaseClass", "BeamBaseClass"])
    def on_run_simulation(
        self,
        simulation: Simulation,
        beam: BeamBaseClass,
        n_turns: int,
        **kwargs,
    ) -> None:
        """
        Initialisation function at the start of the simulation.

        All array elements are defined based on the parameters of
        the parent rf station, which at this point in time is
        already fully initialised.

        Parameters
        ----------
        simulation
            Simulation object to initialise on.
        beam
            Beam object to initialise on.
        n_turns
            Number of turns in the simulation.
        **kwargs
            Unused in this function.

        Raises
        ------
        ValueError
            If the parent RF station is a
            :class:`~blond.physics.rf_station.MultiHarmonicRFStation` and
            this feedback's ``harmonic_index`` disagrees with its slot in
            the parent's ``cavity_feedback_list``; see
            ``_validate_multi_harmonic_slot``.
        """
        self._validate_multi_harmonic_slot()

        self._reference_altering_elements = (
            simulation.ring.elements.get_elements(AltersReference)
        )

        self._ring_circumference = simulation.ring.circumference
        # Number of RF stations in the ring. The multi-section frame
        # correction in _track only applies with more than one, since it
        # compensates the *other* stations' mid-turn grid re-seeding; a
        # single station re-seeds only at its own passage (no mid-turn
        # frequency mismatch), so the correction must be a no-op there.
        self._n_rf_stations_in_ring = sum(
            isinstance(element, RFStationBaseClass)
            for element in self._reference_altering_elements
        )
        self._own_index_in_reference_list = (
            self._reference_altering_elements.index(self._parent_rf_station)
        )
        self._reference_altering_elements_reverse = (
            self._reference_altering_elements[::-1]
        )
        self._own_index_in_reference_list_reverse = (
            self._reference_altering_elements_reverse.index(
                self._parent_rf_station
            )
        )

        self._reference_state_until_tracked = deepcopy(beam.reference)

        # Feedforward cavity pre-fill: seed the initial antenna voltage from
        # the constant-current fill (optionally injection-matched), now that
        # omega_rf / t_rev are available. The PI controller, if attached, only
        # acts on the tracked turns after injection, so the fill stays a pure
        # feedforward (constant generator_current_bias) transient.
        self._refuse_rf_frequency_offset()
        if self.n_pretrack is not None:
            # DESIGN CLOCK: the seed initialises the coarse recursion,
            # which is driven at _forward_segment_omega_design, i.e.
            # calc_omega_rf_design. Its no-beam fixed point is therefore
            # V* = -(R/Q) omega_design I_gen / lambda(omega_design).
            # omega_rf_design is the run-start value of that
            # forward-tracking frequency (which only exists once tracking
            # has started), and t_rev below reads the same clock, so the
            # whole call is clock-consistent.
            self._init_voltage = pretrack_fill_voltage(
                r_over_q=self.R_over_Q,
                q_l=self.Q_L,
                omega=self.omega_rf_design,
                delta_omega_cavity_resonance=self.delta_omega_cavity_resonance,
                generator_current=self._generator_current_bias,
                n_pretrack=self.n_pretrack,
                t_rev=self.t_rev,
                injection_voltage=self.injection_voltage,
            )

    def circuit_track(
        self,
        omega_input: float,
        no_beam: bool = False,
        start_index: int = 0,
        end_index: int = -1,
    ) -> None:
        """
        Advance the antenna voltage over a coarse-grid segment of rf_centers.

        Two steps: advance the coarse cells of the segment
        (``_circuit_track_cells``), and -- when the segment carries beam --
        resolve the resulting envelope onto the fine (profile) grid
        (``_resolve_fine_grid_voltage``), which is what the station readout
        is built from. A no-beam segment (a replayed backfill span) stops
        after the coarse cells: it has no beam current to resolve and its
        fine grid is never read.

        Parameters
        ----------
        omega_input
            Frequency in the tracked segment.
        no_beam
            No beam in this segment.
        start_index
            Index of self._rf_centers at which to start computing the response.
        end_index
            Index of rf_centers until which to compute the response.
        """
        self._circuit_track_cells(
            omega_input=omega_input,
            no_beam=no_beam,
            start_index=start_index,
            end_index=end_index,
        )

        if not no_beam:
            self._resolve_fine_grid_voltage(omega_input=omega_input)

    def _circuit_track_cells(
        self,
        omega_input: float,
        no_beam: bool,
        start_index: int,
        end_index: int,
    ) -> None:
        """
        Advance the coarse-grid recursion over ``[start_index, end_index)``.

        Dispatches to the compiled path (:meth:`_circuit_track_cells_kernel`)
        when ``use_numba_envelope_kernel`` is set and the controller, if any,
        supplies a compiled scan, otherwise to the pure-Python per-cell
        reference. Both produce byte-identical coarse grids; the
        kernel exists only to remove the per-cell interpreter overhead.

        Parameters
        ----------
        omega_input
            Angular frequency of this segment.
        no_beam
            Whether the segment carries no beam.
        start_index
            First ``rf_centers`` index of the segment.
        end_index
            One past the last ``rf_centers`` index of the segment.
        """
        # The optional controller update recovers the per-step sampling time
        # from ``omega_times_dt / omega_input``; expose omega_input for it.
        self._omega_input_for_pi = omega_input
        # The feedforward tables live on the cell clock; a passage's spans
        # are tracked in order from index 0, so the clock at index 0 places
        # every cell of the grid on it (``_cell_clock_of``).
        if start_index == 0:
            self._grid_first_cell = self._cells_tracked
        if (
            self.generator_current_feedforward is not None
            and not self._controller_active
        ):
            raise ValueError(
                "generator_current_feedforward needs a controller to carry "
                "it into the generator current; for feedforward without "
                "feedback attach a zero-gain GeneratorCurrentPController."
            )
        # The compiled scan runs the control law inside the loop, so it needs
        # the controller to supply a compiled form of itself. A controller
        # that does not (and any custom implementation of the interface) is
        # driven cell-by-cell on the reference path instead. The controller
        # runs on every tracked span, backfill segments included; only a
        # feedback with no controller attached takes the compiled path
        # unconditionally.
        controller_runs = self._controller_active
        if self.use_numba_envelope_kernel and (
            not controller_runs or self._controller.supports_envelope_scan
        ):
            self._circuit_track_cells_kernel(
                omega_input, no_beam, start_index, end_index
            )
        else:
            self._circuit_track_cells_python(
                omega_input, no_beam, start_index, end_index
            )
        # Advance the free-running update clock by the cells this span
        # consumed, so the next span (or turn) continues it instead of
        # restarting. Coincident cells count: they carry no time, but the
        # clock is a cell counter and the jitter is one cell of a sub-step.
        self._controller_update_phase = (
            self._controller_update_phase + max(end_index - start_index, 0)
        ) % self._controller_update_interval
        self._cells_tracked += max(end_index - start_index, 0)

    def _circuit_track_cells_python(
        self,
        omega_input: float,
        no_beam: bool,
        start_index: int,
        end_index: int,
    ) -> None:
        """
        Reference per-cell coarse-grid recursion (pure Python).

        The readable reference the numba kernel mirrors, and the exact fallback
        for degenerate coincident coarse points (zero step), which the kernel
        path defers here so the duplicate-and-warn handling is applied.

        Parameters
        ----------
        omega_input
            Angular frequency of this segment.
        no_beam
            Whether the segment carries no beam.
        start_index
            First ``rf_centers`` index of the segment.
        end_index
            One past the last ``rf_centers`` index of the segment.
        """
        # The step into this segment's first cell crosses a segment (or turn)
        # boundary, so it is the local time of that cell plus the PRECEDING
        # segment's unfilled tail; every later cell steps by the segment's
        # one bulk step (see _segment_steps, which also clamps a few-ULP
        # negative first step to a coincident point).
        first_step, bulk_step = self._segment_steps(
            omega_input, start_index, end_index
        )
        for rf_centers_idx in range(start_index, end_index):
            delta_t = (
                first_step if rf_centers_idx == start_index else bulk_step
            )
            assert delta_t >= 0, f"{delta_t}"
            if delta_t == 0:
                # A coincident coarse point carries ZERO elapsed time, so the
                # state at this cell is exactly the previous one's:
                # V(t + 0) = V(t). Duplicate it (and the generator current
                # with it) instead of leaving the zeros prefill -- otherwise
                # the next cell would advance from v_prev = 0, destroying the
                # coherent cavity voltage and refilling it only over
                # tau = 2 Q_L / omega (hundreds of turns at Q_L ~ 1e6).
                # Duplication also keeps the two downstream readers of the
                # grid honest: reset_arrays carries the LAST cell into the
                # next turn, and the fine-grid solver takes its initial
                # condition from the cell BEFORE the first forward one.
                warnings.warn(
                    "double taking of rf_centers value, duplicating the "
                    "previous cell",
                    stacklevel=1,
                )
                if rf_centers_idx == 0:
                    # No predecessor in this grid: the state carried across
                    # the turn boundary is the previous cell.
                    self.antenna_voltage_gen_coarse_grid[0] = (
                        self._last_val_ant_voltage_gen
                    )
                    self.antenna_voltage_beam_coarse_grid[0] = (
                        self._last_val_ant_voltage_beam
                    )
                    self.generator_current_coarse_grid[0] = (
                        self._last_val_generator_current
                    )
                else:
                    self.antenna_voltage_gen_coarse_grid[rf_centers_idx] = (
                        self.antenna_voltage_gen_coarse_grid[
                            rf_centers_idx - 1
                        ]
                    )
                    self.antenna_voltage_beam_coarse_grid[rf_centers_idx] = (
                        self.antenna_voltage_beam_coarse_grid[
                            rf_centers_idx - 1
                        ]
                    )
                    self.generator_current_coarse_grid[rf_centers_idx] = (
                        self.generator_current_coarse_grid[rf_centers_idx - 1]
                    )
                # The demodulation-frame sum duplicates with its parts
                # (composed with THIS cell's rotation -- the sum is derived
                # from the component state, never propagated).
                self.antenna_voltage_coarse_grid[rf_centers_idx] = (
                    self._compose_coarse_sum(rf_centers_idx)
                )
                # The controller is deliberately NOT stepped: no time has
                # elapsed, so there is no new sample to regulate on.
                continue
            self.cavity_response(
                omega_input * delta_t,
                coarse_grid_index_to_update=rf_centers_idx,
                relative_detuning=self.delta_omega_cavity_resonance
                / omega_input,
                no_beam=no_beam,
                update_controller=(
                    (
                        self._controller_update_phase
                        + rf_centers_idx
                        - start_index
                    )
                    % self._controller_update_interval
                    == 0
                ),
            )

    def _circuit_track_cells_kernel(
        self,
        omega_input: float,
        no_beam: bool,
        start_index: int,
        end_index: int,
    ) -> None:
        """
        Compiled coarse-grid recursion over one segment.

        Precomputes on the host the per-cell step sizes, the exact
        propagator's voltage multiplier / drive weight and the frame rotations
        (all state-independent), and runs the sequential recursion in one
        compiled call: with a controller attached, the controller's own
        closed-loop scan (its law around the shared cavity model, see
        :mod:`~blond.physics.feedbacks.control_law_kernels`), fed its own
        state and handed back whatever the scan returns; without one, the
        open-loop cavity model
        (:func:`~blond.physics.feedbacks.envelope_kernel.envelope_open_loop_scan`).
        This method never looks inside a controller's state, so any law
        that supplies a compiled scan runs here unchanged. Degenerate
        segments (a zero-length coarse step from coincident points) fall
        back to :meth:`_circuit_track_cells_python`.

        Parameters
        ----------
        omega_input
            Angular frequency of this segment.
        no_beam
            Whether the segment carries no beam.
        start_index
            First ``rf_centers`` index of the segment.
        end_index
            One past the last ``rf_centers`` index of the segment.
        """
        n_cells = end_index - start_index
        if n_cells <= 0:
            return

        delta_t = self._coarse_step_sizes(omega_input, start_index, end_index)
        if delta_t is None:
            # A coincident (zero) step needs the reference path, which is
            # the only one that duplicates the previous cell into it.
            self._circuit_track_cells_python(
                omega_input, no_beam, start_index, end_index
            )
            return

        omega_times_dt = omega_input * delta_t
        relative_detuning = self.delta_omega_cavity_resonance / omega_input
        # ``delta_t`` is the boundary step, then one bulk step: the
        # propagator is evaluated for those two, not per cell.
        voltage_multiplier, drive_weight = self._segment_step_multipliers(
            float(omega_times_dt[0]),
            float(omega_times_dt[-1]),
            n_cells,
            relative_detuning,
        )
        beam_current = self._kernel_beam_current(
            no_beam, start_index, end_index, n_cells
        )

        if start_index == 0:
            voltage_gen_init = complex(self._last_val_ant_voltage_gen)
            voltage_beam_init = complex(self._last_val_ant_voltage_beam)
            generator_current_init = complex(self._last_val_generator_current)
        else:
            voltage_gen_init = self.antenna_voltage_gen_coarse_grid[
                start_index - 1
            ]
            voltage_beam_init = self.antenna_voltage_beam_coarse_grid[
                start_index - 1
            ]
            generator_current_init = self.generator_current_coarse_grid[
                start_index - 1
            ]

        voltage_gen_out = np.empty(n_cells, dtype=np.complex128)
        voltage_beam_out = np.empty(n_cells, dtype=np.complex128)
        voltage_out = np.empty(n_cells, dtype=np.complex128)
        # Pre-filled with the current generator grid: the open-loop scan
        # reads it as each cell's drive, matching cavity_response reading
        # generator_current_coarse_grid[idx-1]; a closed-loop scan overwrites
        # every cell with its command. astype copies, so no scan mutates the
        # grid before the write-back below.
        generator_current_out = self.generator_current_coarse_grid[
            start_index:end_index
        ].astype(np.complex128)
        # Per cell, like the multipliers: a backfill cell carries the phase
        # accumulated up to it, a forward cell the passage's rotation.
        (
            generator_frame_rotations,
            kick_frame_rotations,
            error_frame_rotations,
            beam_step_rotations,
        ) = self._calculate_coarse_frame_rotations(start_index, end_index)

        if not self._controller_active:
            # No controller: the cavity alone, driven by the grid as it
            # stands. The setpoint stays unevaluated (it may need the
            # parent RF station) and the generator grid is left untouched.
            envelope_open_loop_scan(
                voltage_multiplier,
                drive_weight,
                omega_times_dt,
                beam_current,
                voltage_gen_out,
                voltage_beam_out,
                voltage_out,
                generator_current_out,
                voltage_gen_init,
                voltage_beam_init,
                generator_current_init,
                float(self.R_over_Q),
                generator_frame_rotations,
                beam_step_rotations,
            )
        else:
            # The controller owns its compiled law and marshals its own
            # tuning and state; this class passes the state straight
            # through and hands the scan's result straight back, without
            # knowing either layout. It runs on every tracked span, the
            # no-beam backfill segments included (see ``cavity_response``).
            closed_loop_scan = self._controller.envelope_scan_kernel()
            controller_state_after = closed_loop_scan(
                voltage_multiplier,
                drive_weight,
                omega_times_dt,
                beam_current,
                voltage_gen_out,
                voltage_beam_out,
                voltage_out,
                generator_current_out,
                voltage_gen_init,
                voltage_beam_init,
                generator_current_init,
                float(self.R_over_Q),
                generator_frame_rotations,
                kick_frame_rotations,
                error_frame_rotations,
                beam_step_rotations,
                self._controller_update_interval,
                self._controller_update_phase,
                complex(self.pi_setpoint),
                self._feedforward_over_span(
                    self.setpoint_feedforward, start_index, end_index
                ),
                self._feedforward_over_span(
                    self.generator_current_feedforward, start_index, end_index
                ),
                float(omega_input),
                *self._controller.envelope_scan_state(),
            )
            self._controller.absorb_envelope_scan_state(controller_state_after)

        self.antenna_voltage_beam_coarse_grid[start_index:end_index] = (
            voltage_beam_out
        )
        self.antenna_voltage_gen_coarse_grid[start_index:end_index] = (
            voltage_gen_out
        )
        self.antenna_voltage_coarse_grid[start_index:end_index] = voltage_out
        # Commit the generator grid: the commands of a closed loop, or the
        # pre-filled values unchanged on the open-loop path -- a no-op, as
        # on the reference path, which leaves the grid alone without a
        # controller.
        self.generator_current_coarse_grid[start_index:end_index] = (
            generator_current_out
        )

    def _step_into_first_cell(
        self,
        omega_input: float,
        start_index: int,
        end_index: int,
    ) -> float:
        """
        Length of the coarse step that ends at a segment's first centre.

        That step crosses a segment (or turn) boundary, so it is the first
        cell's own local time plus the PRECEDING segment's unfilled tail
        (see :meth:`_preceding_segment_residual`). The very first centre
        ever tracked has no predecessor to step from, so the spacing to
        the next centre of the same segment stands in for it -- or this
        segment's own coarse step when it holds a single centre, since the
        next centre would then belong to a segment at another frequency.

        Parameters
        ----------
        omega_input
            Angular frequency of this segment [rad/s].
        start_index
            First ``rf_centers`` index of the segment.
        end_index
            One past the last ``rf_centers`` index of the segment.

        Returns
        -------
        delta_t
            Length of the step ending at ``rf_centers[start_index]`` [s].
        """
        if start_index == 0 and self._last_rf_centers_entry is None:
            if start_index + 1 < end_index:
                return float(self._rf_centers[1] - self._rf_centers[0])
            return float(
                self.n_rf_periods_per_coarse_grid * 2 * np.pi / omega_input
            )
        return float(
            self._rf_centers[start_index]
            + self._preceding_segment_residual(start_index)
        )

    def _segment_steps(
        self,
        omega_input: float,
        start_index: int,
        end_index: int,
    ) -> tuple[float, float]:
        """
        The two coarse steps of a segment: into its first cell, and the bulk.

        A segment's centres are ``np.arange`` samples at one design
        frequency, so every step after the first is the same physical step;
        ``np.diff`` of the centres differs from it only by rounding. The
        segment therefore steps by ONE bulk step, its first spacing, and the
        propagator is evaluated once for it (and once for the first cell)
        rather than once per cell. The first cell's step crosses the segment
        (or turn) boundary and is its own (:meth:`_step_into_first_cell`);
        a few-ULP negative one is clamped to zero, a coincident point.

        Parameters
        ----------
        omega_input
            Angular frequency of this segment.
        start_index
            First ``rf_centers`` index of the segment.
        end_index
            One past the last ``rf_centers`` index of the segment.

        Returns
        -------
        first_step
            Step into the first cell [s]; zero for a coincident point, and
            negative only for a grid out of order.
        bulk_step
            Step between the later cells [s]; ``first_step`` for a
            single-cell segment, which has no later cell.
        """
        first_step = float(
            self._step_into_first_cell(omega_input, start_index, end_index)
        )
        # A few ULPs below zero when a centre lands almost exactly on a
        # turn/segment boundary -- e.g. for sub-stepping ratios (n < 1) that
        # divide the turn evenly, where the carried residual is numerically
        # zero. Floating-point noise, not an ordering violation: a
        # coincident point.
        rf_period = 2 * np.pi / omega_input
        if -1e-9 * rf_period < first_step < 0:
            first_step = 0.0
        n_cells = end_index - start_index
        min_cells_for_bulk_step = 2
        if n_cells < min_cells_for_bulk_step:
            return first_step, first_step
        segment_centers = self._rf_centers[start_index:end_index]
        bulk_step = float(segment_centers[1] - segment_centers[0])
        assert bulk_step > 0 and np.all(
            np.abs(np.diff(segment_centers) - bulk_step)
            <= SEGMENT_UNIFORMITY_RTOL * bulk_step
        ), (
            f"coarse-grid segment [{start_index}, {end_index}) is not "
            "uniform: its centres must be equally spaced (a zero or "
            "negative step can only occur at a segment boundary)"
        )
        return first_step, bulk_step

    def _coarse_step_sizes(
        self,
        omega_input: float,
        start_index: int,
        end_index: int,
    ) -> NumpyArray | None:
        """
        Per-cell coarse step sizes for a segment, for the kernel.

        The two steps of :meth:`_segment_steps` spread over the segment's
        cells: the boundary step, then the bulk step on every later cell --
        exactly the steps :meth:`_circuit_track_cells_python` takes.

        Parameters
        ----------
        omega_input
            Angular frequency of this segment.
        start_index
            First ``rf_centers`` index of the segment.
        end_index
            One past the last ``rf_centers`` index of the segment.

        Returns
        -------
        delta_t
            Per-cell step sizes [s], or ``None`` when the first step is not
            positive (a coincident point, or a grid out of order), which only
            the reference path handles: it warns and duplicates the previous
            cell on a zero step and asserts on a negative one.
        """
        first_step, bulk_step = self._segment_steps(
            omega_input, start_index, end_index
        )
        if not first_step > 0:
            return None
        delta_t = np.full(end_index - start_index, bulk_step)
        delta_t[0] = first_step
        return delta_t

    def _advance_coarse_voltage(
        self,
        v_prev: complex,
        generator_current: complex,
        beam_current: complex,
        omega_times_dt: float,
        relative_detuning: float,
    ) -> complex:
        r"""
        Advance the coarse-grid antenna voltage by one step.

        Applies the exact exponential propagator of the cavity-envelope ODE
        for a source held constant over the step,
        ``V_next = e^L * v_prev + drive * (e^L - 1) / L``, with the per-step
        drive ``drive = (R/Q) omega dt (I_gen - I_beam/2)``. The Notes below
        derive it and explain why the forward-Euler step this class took
        until 2026-09-11 is only its first-order truncation.

        The step exponent and the propagator weights come from
        :mod:`~blond.physics.feedbacks.cavity_solvers`, so this per-cell
        path and the per-segment :meth:`_segment_step_multipliers` spell the
        recursion once.

        Parameters
        ----------
        v_prev
            Antenna voltage of the previous coarse sample [V].
        generator_current
            Generator current driving this step [A].
        beam_current
            Beam current of this step [A].
        omega_times_dt
            RF phase advanced in this step [rad], i.e. ``omega * dt``.
        relative_detuning
            Detuning normalised to the step frequency
            (``delta_omega_cavity_resonance / omega``), so
            ``delta_omega_cavity_resonance * dt = relative_detuning *
            omega_times_dt``.

        Returns
        -------
        complex
            The advanced antenna voltage [V].

        Notes
        -----
        **Envelope ODE.** Per cavity, the IQ envelope of the antenna voltage
        obeys

        .. math::
            \frac{\mathrm{d}V}{\mathrm{d}t} = \lambda V + s, \qquad
            \lambda = -\frac{\omega}{2 Q_L} + i\,\Delta\omega, \qquad
            s = \frac{R}{Q}\,\omega
                \left(I_\mathrm{gen} - \frac{I_\mathrm{beam}}{2}\right).

        The coarse model holds ``s`` constant over one step: ``I_gen`` is the
        zero-order-held command of the previous cell (the controller output,
        or the bias, written there one step earlier) and ``I_beam`` is the
        beam current binned onto this cell.

        **Exact step.** For constant ``s`` the ODE integrates in closed form
        over a step ``dt``:

        .. math::
            V_{n+1} = e^{L} V_n
                + \int_0^{\Delta t} e^{\lambda (\Delta t - \tau)}\,
                  s\,\mathrm{d}\tau
              = e^{L} V_n + s\,\Delta t\,\frac{e^{L} - 1}{L},
            \qquad L = \lambda\,\Delta t.

        Nothing is expanded or truncated: for a piecewise-constant source this
        is the solution of the ODE at the end of the step, for any ``dt``,
        ``Q_L`` and ``delta_omega_cavity_resonance``. The code spells it
        ``v_prev * B + drive * W`` with ``B = e^L``, ``W = (e^L - 1) / L``
        and ``drive = s dt``.

        **Forward Euler is its first-order truncation.** Keeping only
        ``e^L ~ 1 + L`` and ``(e^L - 1) / L ~ 1`` gives

        .. math::
            V_{n+1} = (1 + L)\,V_n + s\,\Delta t,

        the update of BLonD 2's ``LHCCavityLoop.cavity_response``; with
        ``samples = omega dt`` and
        ``detuning = delta_omega_cavity_resonance / omega`` it reads
        ``V[n] = V[n-1] (1 - samples / (2 Q_L) + i detuning samples) +
        (R/Q) samples (I_gen[n-1] - I_beam[n-1] / 2)``. This class inherited
        that form as its default coarse step; the forward-Euler step, the
        switch to the exact one and the Euler validity guard were removed on
        2026-09-11.

        **Why Euler is only an approximation.**

        * Its local error is ``e^L - (1 + L) = L^2 / 2 + O(L^3)`` per step,
          so it is only first order globally.
        * Pure detuning: ``|1 + i delta_omega_cavity_resonance dt| =
          sqrt(1 + (delta_omega_cavity_resonance dt)^2) > 1``, so
          the Euler envelope grows every step where the exact one,
          ``|exp(i delta_omega_cavity_resonance dt)| = 1``, only rotates.
        * Decay: the Euler factor ``1 - d`` with the per-step decay
          ``d = omega dt / (2 Q_L)`` changes sign once ``d > 1``, and the
          recursion diverges once ``|1 + L| > 1`` -- with detuning already
          at a tiny ``d`` once
          ``(delta_omega_cavity_resonance dt)^2 > d (2 - d)``. The exact
          ``|e^L| = exp(-d)`` is at most 1 for every step.
        * Deposit weight: Euler weights the held source by ``1`` instead of
          ``(e^L - 1) / L = 1 + L / 2 + O(L^2)``.

        **Size and cost.** For the shipped muon-collider parameters (one RF
        period per coarse cell, ``Q_L ~ 1.3e6``, detuning of order kHz)
        ``|L|`` is a few ``1e-6`` per step. On the multi-turn convolution
        harness of the unit tests (one section static, and four sections
        accelerating) the two steps gave beam-induced voltages differing by
        7.1e-7 and 8.5e-7 relative on the second and third turn (measured
        2026-09-11). The exact step costs the same: ``B`` and ``W`` depend
        only on the step length and the cavity parameters, and a segment
        has two step lengths, so the kernel path evaluates them per segment
        (:meth:`_segment_step_multipliers`) and the recursion is the same
        multiply-and-add either way.
        """
        drive = (
            self.R_over_Q
            * omega_times_dt
            * (generator_current - 0.5 * beam_current)
        )
        # L = lambda * dt (dimensionless growth exponent for this step).
        step_exponent = coarse_step_exponent(
            omega_times_dt, self.Q_L, relative_detuning
        )
        # The drive weight (e^L - 1) / L stays accurate (-> 1) as L -> 0 and
        # is guarded at the exact zero, which this scalar path -- unlike the
        # vectorised one -- can be handed.
        growth = exponential_voltage_multiplier(step_exponent)
        drive_weight = exponential_drive_weight(step_exponent)
        return v_prev * growth + drive * drive_weight

    def _segment_step_multipliers(
        self,
        omega_times_dt_first: float,
        omega_times_dt_bulk: float,
        n_cells: int,
        relative_detuning: float,
    ) -> tuple[NumpyArray, NumpyArray]:
        """
        Voltage multiplier and drive weight of a segment, spread per cell.

        ``B = e^L`` and ``W = (e^L - 1) / L`` of the exact exponential
        propagator depend only on the step and the detuning (derivation, and
        the forward-Euler ``B = 1 + L``, ``W = 1`` it replaced: Notes of
        :meth:`_advance_coarse_voltage`). A segment takes two steps -- into
        its first cell, then one bulk step (:meth:`_segment_steps`) -- so
        they are evaluated twice per segment, with the very scalar
        arithmetic of :mod:`~blond.physics.feedbacks.cavity_solvers` the
        per-cell :meth:`_advance_coarse_voltage` uses, and the two paths
        agree bit-for-bit.

        Parameters
        ----------
        omega_times_dt_first
            ``omega * dt`` of the step into the first cell (strictly
            positive; a zero step has already fallen back to the reference
            path).
        omega_times_dt_bulk
            ``omega * dt`` of every later step.
        n_cells
            Cells of the segment.
        relative_detuning
            Detuning normalised to the segment frequency
            (``delta_omega_cavity_resonance / omega``).

        Returns
        -------
        voltage_multiplier
            Per-cell voltage multiplier ``B`` (complex128).
        drive_weight
            Per-cell drive weight ``W`` (complex128).
        """
        bulk_exponent = coarse_step_exponent(
            omega_times_dt_bulk, self.Q_L, relative_detuning
        )
        voltage_multiplier = np.full(
            n_cells,
            exponential_voltage_multiplier(bulk_exponent),
            dtype=np.complex128,
        )
        drive_weight = np.full(
            n_cells,
            exponential_drive_weight(bulk_exponent),
            dtype=np.complex128,
        )
        first_exponent = coarse_step_exponent(
            omega_times_dt_first, self.Q_L, relative_detuning
        )
        voltage_multiplier[0] = exponential_voltage_multiplier(first_exponent)
        drive_weight[0] = exponential_drive_weight(first_exponent)
        return voltage_multiplier, drive_weight

    def _compose_coarse_sum(self, coarse_grid_index: int) -> complex:
        """
        Compose the demodulation-frame sum at one coarse-grid index.

        ``V_beam + V_gen * generator frame rotation``: the beam component
        already lives in the demodulation frame, the design-anchored
        generator component is rotated into it with this cell's rotation
        (see :meth:`_frame_rotations_of_cell`). With nothing driving the
        generator that component is identically zero, so the sum is then
        the beam component bit-for-bit without a special case.

        Parameters
        ----------
        coarse_grid_index
            Coarse-grid index to compose; both component arrays must
            already hold this cell.

        Returns
        -------
        composed_sum
            The demodulation-frame antenna voltage at that cell [V].
        """
        voltage_beam = self.antenna_voltage_beam_coarse_grid[coarse_grid_index]
        generator_frame_rotation, _ = self._frame_rotations_of_cell(
            coarse_grid_index
        )
        return voltage_beam + (
            self.antenna_voltage_gen_coarse_grid[coarse_grid_index]
            * generator_frame_rotation
        )

    def _frame_rotations_of_cell(
        self, coarse_grid_index: int
    ) -> tuple[complex, complex]:
        """
        Generator and kick frame rotation of one coarse cell.

        A cell of the current passage's grid takes its own rotations
        (backfill cells the phase accumulated up to them, forward cells
        the forward segment's); every cell beyond the per-cell arrays --
        a grid driven directly rather than through :meth:`_track` --
        takes the per-passage scalars (see :meth:`_update_frame_rotations`).

        Parameters
        ----------
        coarse_grid_index
            Whole-turn coarse-grid index of the cell.

        Returns
        -------
        generator_frame_rotation
            Rotation the design-anchored generator component of this cell
            is composed with.
        kick_frame_rotation
            Rotation taking this cell's demodulation-frame sum into the kick
            frame, in which the PI error is formed.
        """
        if coarse_grid_index < len(self._cell_generator_frame_rotations):
            return (
                self._cell_generator_frame_rotations[coarse_grid_index],
                self._cell_kick_frame_rotations[coarse_grid_index],
            )
        return self._generator_frame_rotation, self._kick_frame_rotation

    def _pi_error_frame_rotation_of_cell(
        self, coarse_grid_index: int
    ) -> complex:
        """
        Rotation of the kick-frame PI error into the actuator frame.

        Parameters
        ----------
        coarse_grid_index
            Whole-turn coarse-grid index of the cell.

        Returns
        -------
        pi_error_frame_rotation
            ``exp(+i station clock)`` of that cell; the per-passage scalar
            beyond the per-cell arrays.
        """
        if coarse_grid_index < len(self._cell_pi_error_frame_rotations):
            return self._cell_pi_error_frame_rotations[coarse_grid_index]
        return self._pi_error_frame_rotation

    @property
    def cell_clock(self) -> int:
        """
        The free-running count of coarse cells tracked so far.

        The clock the feedforward tables (and a phase loop's gain
        schedule) are indexed on: it advances by every tracked cell --
        backfill replays and coincident cells included -- across spans,
        passages and turns, and is never re-phased. A controller sample
        falls on every cell whose clock is a multiple of
        ``controller_update_interval``.

        Returns
        -------
        cell_clock
            Cells tracked since construction.
        """
        return self._cells_tracked

    @property
    def coarse_grid_first_cell(self) -> int:
        """
        Cell clock of the first cell of the standing coarse grid.

        Entry ``i`` of any whole-passage coarse grid
        (``antenna_voltage_coarse_grid``, ``generator_current_coarse_grid``,
        :meth:`regulation_error_coarse_grid`) was tracked at cell
        ``coarse_grid_first_cell + i``, which is what places a passage
        read back after tracking onto the clock a table is written on.

        Returns
        -------
        first_cell
            The clock when the standing grid's first cell was tracked.
        """
        return self._grid_first_cell

    def error_frame_rotation_coarse_grid(self) -> NumpyArray:
        """
        Rotation of the kick-frame error into the actuator frame, per cell.

        The unit phasor :meth:`regulation_error_coarse_grid` multiplies
        the kick-frame error by. A reference-side feedforward is written
        in the kick frame and a drive-side one in the actuator frame, so
        this is what carries a quantity from one table's frame into the
        other's.

        Returns
        -------
        rotation
            One unit complex value per cell of the standing coarse grid.
        """
        n_cells = len(self._rf_centers)
        return self._calculate_coarse_frame_rotations(0, n_cells)[2]

    def regulation_error_coarse_grid(
        self, include_feedforward: bool = True
    ) -> NumpyArray:
        """
        The error the generator loop regulates on, over the standing grid.

        ``(pi_setpoint + setpoint_feedforward - V * kick) * error_frame``
        per cell, i.e. the kick-frame voltage error rotated into the
        actuator frame -- the frame ``generator_current_bias`` and a
        drive-side feedforward live in. On a controller sample it is
        exactly the value the control law was handed; on the cells in
        between it is the error the loop did not look at. Call it after a
        passage has been tracked.

        Parameters
        ----------
        include_feedforward
            ``True`` (the default) is the error the loop saw. ``False``
            leaves :attr:`setpoint_feedforward` out, which is the error
            against the *setpoint* -- how far the voltage really is from
            where it should be, whatever the loop was told to hold.

        Returns
        -------
        error
            One complex value per cell of the standing coarse grid [V].
        """
        n_cells = len(self._rf_centers)
        _, kick_frame_rotations, error_frame_rotations, _ = (
            self._calculate_coarse_frame_rotations(0, n_cells)
        )
        reference = self.pi_setpoint
        if include_feedforward and self.setpoint_feedforward is not None:
            reference = reference + self.setpoint_feedforward.over_cells(
                self._grid_first_cell, n_cells
            )
        return (
            reference - self.antenna_voltage_coarse_grid * kick_frame_rotations
        ) * error_frame_rotations

    def _cell_clock_of(self, coarse_grid_index: int) -> int:
        """
        Place a coarse-grid index of the standing grid on the cell clock.

        Parameters
        ----------
        coarse_grid_index
            Whole-turn coarse-grid index of a cell of the standing grid.

        Returns
        -------
        cell
            The feedback's free-running cell count at that cell.
        """
        return self._grid_first_cell + coarse_grid_index

    def _feedforward_over_span(
        self,
        table: FeedforwardTable | None,
        start_index: int,
        end_index: int,
    ) -> NumpyArray:
        """
        A feedforward table expanded over one span, for the kernel.

        Parameters
        ----------
        table
            :attr:`setpoint_feedforward` or
            :attr:`generator_current_feedforward`.
        start_index, end_index
            Half-open whole-turn coarse-grid range of the span.

        Returns
        -------
        feedforward
            One complex value per cell. A fresh zero array where no table
            is attached, which the kernel adds as an exact zero.
        """
        n_cells = end_index - start_index
        if table is None:
            return np.zeros(n_cells, dtype=np.complex128)
        return table.over_cells(self._cell_clock_of(start_index), n_cells)

    def _setpoint_feedforward_of_cell(self, coarse_grid_index: int) -> complex:
        """
        Reference-side feedforward added to the setpoint at this cell.

        Parameters
        ----------
        coarse_grid_index
            Whole-turn coarse-grid index of the cell.

        Returns
        -------
        feedforward
            :attr:`setpoint_feedforward` at the cell [V], or an exact
            ``0`` where none is in force -- which is what keeps an unfed
            loop bit-identical to one that never had the term.
        """
        table = self.setpoint_feedforward
        if table is None:
            return 0.0 + 0.0j
        return table.value_at(self._cell_clock_of(coarse_grid_index))

    def _generator_current_feedforward_of_cell(
        self, coarse_grid_index: int
    ) -> complex:
        """
        Drive-side feedforward added to the bias at this cell.

        Parameters
        ----------
        coarse_grid_index
            Whole-turn coarse-grid index of the cell.

        Returns
        -------
        feedforward
            :attr:`generator_current_feedforward` at the cell [A], or an
            exact ``0`` where none is in force.
        """
        table = self.generator_current_feedforward
        if table is None:
            return 0.0 + 0.0j
        return table.value_at(self._cell_clock_of(coarse_grid_index))

    def _beam_step_rotation_of_cell(self, coarse_grid_index: int) -> complex:
        """
        Counter-rotation of the carried beam-sourced envelope into a cell.

        Parameters
        ----------
        coarse_grid_index
            Whole-turn coarse-grid index of the cell.

        Returns
        -------
        beam_step_rotation
            ``exp(-i step)`` for the phase-loop step between the previous
            cell and this one; exactly ``1 + 0j`` where the offset did not
            change, and beyond the per-cell arrays.
        """
        if coarse_grid_index < len(self._cell_beam_step_rotations):
            return self._cell_beam_step_rotations[coarse_grid_index]
        return 1.0 + 0.0j

    def _beam_step_rotation_into_readout_frame(
        self, forward_start: int
    ) -> complex:
        """
        Counter-rotation of the fine solve's seed into the readout frame.

        The seed is the carried beam-sourced envelope at the centre before
        the forward span, in the frame of the phase-loop offset in force
        there. The fine solve runs in the frame of the readout cell
        (``_readout_frame_cell``: the bunch's own cell with a clocked
        loop), and the coarse recursion reaches that frame through one
        counter-rotation per cell where the offset steps
        (:meth:`_beam_step_rotation_of_cell`). The seed therefore takes
        the product of those steps from the first forward cell up to and
        including the readout cell. A clocked loop can step inside the
        forward span before the bunch's cell -- a controller sample inside
        a profile window wider than one coarse cell -- and with only the
        step into the first forward cell the fine grid carried the field
        turned by the later steps into the kick.

        Parameters
        ----------
        forward_start
            Whole-turn coarse index of the first forward cell.

        Returns
        -------
        beam_step_rotation
            ``exp(-i (offset at the readout cell - offset before the
            span))``, composed from the per-cell rotations: exactly
            ``1 + 0j`` when no step lands in between, and exactly the one
            per-cell rotation when a single step does -- every passage
            whose readout cell is the first forward cell, i.e. every
            passage without a clocked loop and every one whose window is
            narrower than a coarse cell.
        """
        rotation = 1.0 + 0.0j
        last_cell = max(self._readout_frame_cell, forward_start)
        for cell in range(forward_start, last_cell + 1):
            step = self._beam_step_rotation_of_cell(cell)
            if step == 1.0:
                continue
            rotation = step if rotation == 1.0 else rotation * step
        return rotation

    def _frame_rotations_of_cells(
        self, start_index: int, end_index: int
    ) -> tuple[NumpyArray, NumpyArray]:
        """
        Generator and kick frame rotations of a span of coarse cells.

        The vectorised twin of :meth:`_frame_rotations_of_cell`, for the
        whole-grid readouts; the two must agree cell by cell.

        Parameters
        ----------
        start_index
            First whole-turn coarse-grid index of the span.
        end_index
            One past the last index of the span.

        Returns
        -------
        generator_frame_rotations
            Per-cell generator frame rotation (complex128, length
            ``end_index - start_index``).
        kick_frame_rotations
            Per-cell kick frame rotation (complex128, same length).
        """
        generator, kick, _, _ = self._calculate_coarse_frame_rotations(
            start_index, end_index
        )
        return generator, kick

    def _calculate_coarse_frame_rotations(
        self, start_index: int, end_index: int
    ) -> tuple[NumpyArray, NumpyArray, NumpyArray, NumpyArray]:
        """
        All four per-cell frame rotations of a span of coarse cells.

        The vectorised twin of the single-cell accessors, for the compiled
        scan; the two must agree cell by cell, or the kernel-vs-reference
        byte identity breaks.

        Parameters
        ----------
        start_index
            First whole-turn coarse-grid index of the span.
        end_index
            One past the last index of the span.

        Returns
        -------
        generator_frame_rotations
            Per-cell generator frame rotation (complex128).
        kick_frame_rotations
            Per-cell kick frame rotation (complex128).
        pi_error_frame_rotations
            Per-cell rotation of the PI error into the actuator frame.
        beam_step_rotations
            Per-cell counter-rotation of the carried beam-sourced envelope
            (unity where the phase-loop offset does not step).
        """
        n_cells = end_index - start_index

        def span_of(per_cell: NumpyArray, default: complex) -> NumpyArray:
            if end_index <= len(per_cell):
                # Read-only in every scan, and rebound (never written in
                # place) by the next passage, so a view is safe.
                return per_cell[start_index:end_index]
            values = np.full(n_cells, default, dtype=np.complex128)
            known_end = min(end_index, len(per_cell))
            if start_index < known_end:
                values[: known_end - start_index] = per_cell[
                    start_index:known_end
                ]
            return values

        return (
            span_of(
                self._cell_generator_frame_rotations,
                self._generator_frame_rotation,
            ),
            span_of(
                self._cell_kick_frame_rotations, self._kick_frame_rotation
            ),
            span_of(
                self._cell_pi_error_frame_rotations,
                self._pi_error_frame_rotation,
            ),
            span_of(self._cell_beam_step_rotations, 1.0 + 0.0j),
        )

    def cavity_response(
        self,
        omega_times_dt: float,
        coarse_grid_index_to_update: int,
        relative_detuning: float,
        no_beam: bool = False,
        update_controller: bool = True,
    ):
        """
        Calculate antenna voltage on the coarse grid for a specific index.

        Advances the two source-split components (the envelope ODE is
        linear, so running the same propagator once per source is exact
        superposition): the beam-sourced component with the generator
        current pinned to zero, the generator-sourced component with the
        beam current pinned to zero -- then composes the
        demodulation-frame sum via ``_compose_coarse_sum``.

        Parameters
        ----------
        omega_times_dt
            RF phase advanced in this step [rad], i.e. ``omega * dt``.
        coarse_grid_index_to_update
            Coarse grid index to update.
        relative_detuning
            Detuning normalized to the current RF frequency.
        no_beam
            If no beam is present, the beam current is set to 0.
        update_controller
            Whether this cell is a controller sample. False holds the
            previous command over the cell (zero order); see
            ``controller_update_interval``. The cell-loop passes the free-
            running clock's verdict; a direct caller regulating every cell
            leaves it True.
        """
        index = coarse_grid_index_to_update
        # A cell's beam current drives the step that ENDS at its own
        # centre, so it is read from THIS passage's grid at every index --
        # index 0 included, where that step crosses the passage boundary.
        # Nothing is carried from the previous passage: its last cell has
        # already driven its own step, and re-using it here counted the
        # same charge twice. The boundary step has no cell of its own,
        # which is why the demodulation refuses charge in the last cell
        # (``forbid_charge_in_last_coarse_cell``).
        if no_beam:
            beam_current = 0
        else:
            beam_current = self.beam_current_forward_coarse_grid[
                index - self.forward_offset
            ]
        if index != 0:
            voltage_gen_prev = self.antenna_voltage_gen_coarse_grid[index - 1]
            voltage_beam_prev = self.antenna_voltage_beam_coarse_grid[
                index - 1
            ]
            generator_current = self.generator_current_coarse_grid[index - 1]
        else:
            voltage_gen_prev = self._last_val_ant_voltage_gen
            voltage_beam_prev = self._last_val_ant_voltage_beam
            generator_current = self._last_val_generator_current
        # Beam-sourced component: the former recursion with the generator
        # current pinned to (0 + 0j) -- bit-identical to the old single
        # state for an undriven feedback (whose generator grid is zero).
        # A phase-loop step between the previous cell and this one: the
        # carried beam-sourced envelope stays where it is in the cavity,
        # so in the new demodulation frame it appears counter-rotated.
        beam_step_rotation = self._beam_step_rotation_of_cell(index)
        if beam_step_rotation != 1.0:
            voltage_beam_prev = voltage_beam_prev * beam_step_rotation
        self.antenna_voltage_beam_coarse_grid[index] = (
            self._advance_coarse_voltage(
                v_prev=voltage_beam_prev,
                generator_current=(0.0 + 0.0j),
                beam_current=beam_current,
                omega_times_dt=omega_times_dt,
                relative_detuning=relative_detuning,
            )
        )
        # Generator-sourced component: same propagator, beam current
        # pinned to (0 + 0j).
        self.antenna_voltage_gen_coarse_grid[index] = (
            self._advance_coarse_voltage(
                v_prev=voltage_gen_prev,
                generator_current=generator_current,
                beam_current=(0.0 + 0.0j),
                omega_times_dt=omega_times_dt,
                relative_detuning=relative_detuning,
            )
        )
        self.antenna_voltage_coarse_grid[index] = self._compose_coarse_sum(
            index
        )

        # With the PI control active, regulate the generator current of this
        # coarse-grid index from the antenna-voltage error just computed; it
        # then drives the next step. Inactive by default (constant current).
        # Stepped on EVERY tracked cell, the no_beam backfill reconstruction
        # segments included: a real LLRF regulates continuously, and a loop
        # confined to the forward passage would be open-loop for
        # (N - 1) / N of every turn on an N-section ring, merely holding the
        # current the forward pass last commanded. The error on a backfill
        # cell is formed in the frame of THAT cell: its rotations carry the
        # phase accumulated up to the cell (``_update_frame_rotations``
        # computes them per backfill cell before the replay), not the
        # passage's final phase, which would rotate the beam-induced part of
        # the carried voltage by the phase still to accumulate over the rest
        # of the span and make the regulated voltage jump by one passage's
        # increment where the previous forward span hands over. All of them
        # are exactly unity without a phase-loop offset and without
        # multi-section acceleration.
        if self._controller_active:
            if update_controller:
                self._update_generator_current(
                    omega_times_dt=omega_times_dt,
                    coarse_grid_index_to_update=coarse_grid_index_to_update,
                )
            else:
                # Between samples the loop holds its last command, which is
                # the one that drove this very step.
                self.generator_current_coarse_grid[index] = generator_current
            if self._controller.klystron_time_constant > 0.0:
                # With a klystron pole the grid carries what the klystron
                # delivers: its output relaxes from the one that drove this
                # step towards the command the controller now holds (the
                # compiled scans' ``klystron_cell``).
                self.generator_current_coarse_grid[index] = (
                    self._controller.klystron_output(
                        generator_current,
                        omega_times_dt / self._omega_input_for_pi,
                    )
                )

    def _kernel_beam_current(
        self,
        no_beam: bool,
        start_index: int,
        end_index: int,
        n_cells: int,
    ) -> NumpyArray:
        """
        Per-cell beam current for a kernel segment.

        Mirrors ``cavity_response``: zero for a no-beam segment, and this
        passage's own forward beam-current grid otherwise -- index 0
        included, since nothing is carried across the passage boundary.

        Parameters
        ----------
        no_beam
            Whether the segment carries no beam.
        start_index
            First ``rf_centers`` index of the segment.
        end_index
            One past the last ``rf_centers`` index of the segment.
        n_cells
            Number of cells in the segment.

        Returns
        -------
        beam_current
            Per-cell beam current (complex128, length ``n_cells``).
        """
        if no_beam:
            return np.zeros(n_cells, dtype=np.complex128)
        forward_start = start_index - self.forward_offset
        return self.beam_current_forward_coarse_grid[
            forward_start : forward_start + n_cells
        ].astype(np.complex128)

    def reset_arrays(self, n_backfill_cells: int = 0) -> None:
        """
        Reset the coarse grids for a new turn, carrying the last values over.

        The antenna voltage is carried as its two source-split components
        (``_last_val_ant_voltage_gen`` / ``_last_val_ant_voltage_beam``,
        the propagated state) plus the composed demodulation-frame sum
        (``_last_val_ant_voltage``, diagnostics and the coincident
        first-cell duplication). On the very first turn the initial (or
        pre-fill) voltage seeds the generator component: it is a
        generator-established, design-anchored field.

        The generator grid is seeded with the feedforward bias, except over
        the leading ``n_backfill_cells`` no-beam backfill-reconstruction
        cells,
        which are seeded with the last commanded generator current. That is
        the initial condition of the span the controller then regulates
        over: those cells replay an interval that began with the generator
        running at whatever it was last told, not snapped back to the
        feedforward value, and the loop steps on every one of them
        (:meth:`cavity_response`), overwriting the seed cell by cell.
        :meth:`cavity_response` drives the *first* backfill cell from
        ``_last_val_generator_current``; this seeds the rest of the span
        consistently. Without a controller nothing overwrites the seed and
        the held value *is* the bias, so the constant-current path is
        bit-unchanged.

        Parameters
        ----------
        n_backfill_cells
            Number of leading coarse cells belonging to this turn's no-beam
            backfill segments. 0 (the default) leaves the whole grid at the
            bias, which is what a grid without backfill segments gets.
        """
        if self.antenna_voltage_coarse_grid is None:
            # First turn: the initial (or pre-fill) voltage is a
            # generator-established field, so it seeds the design-anchored
            # generator component; the beam component starts empty.
            self._last_val_ant_voltage = self._init_voltage
            self._last_val_ant_voltage_gen = self._init_voltage
            self._last_val_ant_voltage_beam = 0.0 + 0.0j
        else:
            self._last_val_ant_voltage = self.antenna_voltage_coarse_grid[-1]
            self._last_val_ant_voltage_gen = (
                self.antenna_voltage_gen_coarse_grid[-1]
            )
            self._last_val_ant_voltage_beam = (
                self.antenna_voltage_beam_coarse_grid[-1]
            )
        # Sized, not initialised: the backfill replay and the forward span
        # write every cell of the three antenna grids before anything
        # reads them (pinned in ``test_coarse_grid_coverage.py``).
        self.antenna_voltage_coarse_grid = np.empty(
            len(self._rf_centers), dtype=np.complex128
        )
        self.antenna_voltage_gen_coarse_grid = np.empty(
            len(self._rf_centers), dtype=np.complex128
        )
        self.antenna_voltage_beam_coarse_grid = np.empty(
            len(self._rf_centers), dtype=np.complex128
        )
        if self.generator_current_coarse_grid is None:
            self._last_val_generator_current = self._generator_current_bias
        else:
            self._last_val_generator_current = (
                self.generator_current_coarse_grid[-1]
            )

        # Initialised: the open-loop scan reads this grid as its drive.
        self.generator_current_coarse_grid = np.full(
            len(self._rf_centers),
            self._generator_current_bias,
            dtype=np.complex128,
        )
        if n_backfill_cells > 0:
            self.generator_current_coarse_grid[:n_backfill_cells] = (
                self._last_val_generator_current
            )

    def _track(self, beam: BeamBaseClass) -> None:
        """
        Track the feedback for one turn.

        This method is the per-turn call-order declaration of this element
        (the idiom of
        :meth:`~blond.physics.rf_station.SingleHarmonicRFStation._track`): it
        does no work itself, it only names the phases in order. Where a
        phase depends on a value another phase produced, that value is
        *returned* and *passed*, not left on ``self`` -- so the argument
        lists below are the dependency graph, and the ordering cannot be
        broken by reshuffling the calls.

        The two constraints that cannot be expressed that way
        (:meth:`reset_arrays` sizing the coarse state before any
        :meth:`circuit_track`, and ``_forward_accumulated_phase`` being
        set before :meth:`calculate_rf_beam_current_partial` reads it off
        the instance) are stated in the docstrings of
        :meth:`_replay_backfill_span` and :meth:`_track_forward_span`, and
        the first of the two is additionally asserted.

        A change of the station's phase-loop offset (``phi_rf_loop``) is a
        step of the RF reference. It is placed on the grid cell where it
        happens by :meth:`_update_frame_rotations`, which counter-rotates
        the carried beam-sourced envelope into that cell and composes the
        generator component with the offset in force at every cell; no
        phase of this method handles it separately.

        Parameters
        ----------
        beam
            Beam to be tracked.

        Raises
        ------
        NotImplementedError
            When two counter-rotating beams pass this station simultaneously
            (the station sits at a meeting azimuth of the two beams), or
            when the parent station has an RF-frequency offset (see
            :meth:`_refuse_rf_frequency_offset`).
        """
        self._refuse_rf_frequency_offset()
        self._guard_simultaneous_passage(beam=beam)

        span = self._rebuild_per_turn_grid(beam=beam)
        # The forward segment stores the grid-vs-carrier phase accumulated
        # up to this passage (see RFCenterSegment.accumulated_phase).
        self._forward_accumulated_phase = self._segments[-1].accumulated_phase
        self._clock_phase_loop(beam=beam, span=span)
        self._update_frame_rotations()

        self._replay_backfill_span(n_backfill_centers=span.n_backfill_centers)

        self._track_forward_span(beam=beam, span=span)
        self._write_station_readout(
            accumulated_phase=self._forward_accumulated_phase
        )

    def _guard_simultaneous_passage(self, beam: BeamBaseClass) -> None:
        """
        Reject a coincident counter-rotating passage; record this one.

        Parameters
        ----------
        beam
            Beam passing this station now.

        Raises
        ------
        NotImplementedError
            When two counter-rotating beams pass this station simultaneously
            (the station sits at a meeting azimuth of the two beams).

        Notes
        -----
        ORDERING: the two ``_last_track_*`` writes at the end are the record
        the NEXT passage compares itself against, so they must follow the
        comparison -- they are the tail of this very method for that reason.
        Called first in :meth:`_track` so that a rejected passage cannot
        leave a half-rebuilt grid behind.
        """
        # Simultaneous counter-rotating passage guard. When the station sits
        # at a meeting azimuth of the two beams (e.g. the single mid-ring
        # station of a one-section layout), both beams arrive at the same
        # reference time and the per-passage grid machinery would silently
        # serialize the two arrivals one full projection window apart -- the
        # envelope then runs at twice the physical rate and the summed
        # loading is wrong (measured ~47 % L2 on the first turn). Interleaved
        # (offset-time) passages, e.g. any even section count with stations
        # away from the meeting points, are handled correctly and pass this
        # guard.
        if (
            self._last_track_is_counter_rotating is not None
            and beam.is_counter_rotating
            != self._last_track_is_counter_rotating
            and self._last_track_arrival_time is not None
            and self._last_forward_cell_width is not None
            and abs(beam.reference.time - self._last_track_arrival_time)
            < 0.5 * self._last_forward_cell_width
        ):
            raise NotImplementedError(
                "Two counter-rotating beams pass this RF station "
                "simultaneously (station at a meeting azimuth of the two "
                "beams). The cavity feedback cannot yet integrate two "
                "coincident beam currents; place the station away from the "
                "beams' meeting points (e.g. an even number of sections "
                "with the half-drift / station / half-drift layout). The "
                "MultiPassResonatorSolver wakefield with "
                "allow_delta_t_zero=True runs such a station, but its "
                "coincident kicks are wrong (0.5 and 1.5 times the "
                "correct mutual term, depending on track order), so it is "
                "not a substitute -- it warns about exactly this."
            )
        self._last_track_arrival_time = beam.reference.time
        self._last_track_is_counter_rotating = beam.is_counter_rotating

    def _rebuild_per_turn_grid(self, beam: BeamBaseClass) -> PerTurnGridSpan:
        """
        Rebuild this passage's coarse grid and size the coarse state.

        Parameters
        ----------
        beam
            Beam passing this station now; supplies the reference clock the
            grid is generated against.

        Returns
        -------
        span
            The per-turn span: the backfill / forward centre counts and the
            residual snapshot taken before the forward generation.

        Notes
        -----
        ORDERING: :meth:`reset_arrays` is the last statement before the
        return, so it can neither precede the grid generation it takes its
        size from (it also re-snapshots the previous turn's last antenna
        voltage / generator current) nor follow any :meth:`circuit_track`.
        """
        self._close_previous_turn_grid()

        self._generate_backfill_segments_if_due(beam=beam)

        n_backfill_centers = len(self._rf_centers)

        # ORDERING: snapshot the residual HERE, between the two generations.
        # The forward generation below overwrites the instance scalar, and
        # the demodulation needs the backfill-span value -- see
        # PerTurnGridSpan.residual_from_backfill_span.
        residual_from_backfill_span = (
            self._residual_time_last_rf_centers_calculation
        )

        self.calculate_rf_centers_for_forward_direction(beam=beam)

        # Coincidence tolerance for the simultaneous-passage guard above:
        # one coarse-cell width, taken from the last two grid centers.
        # CORRECTNESS RELIES on the >=2-centres-per-segment invariant
        # enforced in RFCenterSegment.__post_init__: rf_centers are
        # segment-LOCAL times, so only that invariant guarantees both
        # entries lie inside the forward segment -- a single-centre forward
        # segment would make this difference cross the segment boundary,
        # go negative and silently disarm the guard. Do not relax the
        # invariant without revisiting this computation.
        min_centers_for_cell_width = 2
        if len(self._rf_centers) >= min_centers_for_cell_width:
            self._last_forward_cell_width = float(
                self._rf_centers[-1] - self._rf_centers[-2]
            )

        self.reset_arrays(n_backfill_cells=n_backfill_centers)

        return PerTurnGridSpan(
            n_backfill_centers=n_backfill_centers,
            n_forward_centers=len(self._rf_centers) - n_backfill_centers,
            residual_from_backfill_span=residual_from_backfill_span,
        )

    def _replay_backfill_span(self, n_backfill_centers: int) -> None:
        """
        Re-run this passage's elapsed backfill segments with no beam.

        Parameters
        ----------
        n_backfill_centers
            ``PerTurnGridSpan.n_backfill_centers`` of this passage; ``0``
            makes the replay a no-op.

        Notes
        -----
        PRECONDITION: :meth:`reset_arrays` must have sized the coarse state
        to the freshly generated grid -- the very first thing a
        :meth:`circuit_track` does is index those arrays. That is what
        :meth:`_rebuild_per_turn_grid` guarantees by calling
        :meth:`reset_arrays` last, and what the ``assert`` below re-checks
        per turn (stripped by ``python -O``, the repo's validation idiom).

        The walk iterates the :attr:`_segments` records themselves, taking
        each segment's own frequency (``RFCenterSegment.omega``) and its own
        length. The grid is rebuilt from scratch every passage
        (``_close_previous_turn_grid`` clears it), the backfill generation
        appends exactly one segment per entry of
        ``_backfill_time_array`` -- whose companion
        ``_backfill_segment_omega_design_list`` is masked with it under the
        single mask of ``_unify_same_frequency_time_points_backfill`` -- and the
        forward generation then appends exactly one more. So the backfill
        segments are ``_segments[:-1]``, and their frequencies and lengths
        are the ones the flat parallel arrays used to be sliced for.

        FRAME: every replayed cell is composed, and regulated, in the frame
        of the phase accumulated up to THAT cell -- its entries of the
        per-cell ``_cell_generator_frame_rotations`` and
        ``_cell_kick_frame_rotations`` -- rather than in the passage's
        final frame, which the forward span keeps except where the
        phase-loop offset steps inside it. So
        :meth:`_update_frame_rotations` must have run for this passage
        first.
        """
        assert (
            self.antenna_voltage_coarse_grid is not None
            and self.generator_current_coarse_grid is not None
            and len(self.antenna_voltage_coarse_grid) == len(self._rf_centers)
            and len(self.generator_current_coarse_grid)
            == len(self._rf_centers)
        ), "reset_arrays() must size the coarse state before circuit_track"

        # Only walk the backfill segments when this turn actually generated
        # centres for them (n_backfill_centers > 0). Historically this loop
        # ran off a *stale* backfill omega list: for a single section the
        # list from turn 0 is never refreshed, so without the gate the loop
        # re-ran the ENTIRE forward grid every turn at the frozen turn-0
        # frequency (no_beam) before the demodulation and the real forward
        # pass. The envelope overwrite was recomputed identically by the
        # real pass, but under a ramp the spurious pass corrupted the
        # sub-stepped demodulation frame by -(turn+1) * 2 pi S per turn and
        # stepped an attached controller once per turn on garbage errors.
        # Walking the segment list cannot go stale that way (it is rebuilt
        # every passage), and with the >=2-centres-per-segment invariant
        # (RFCenterSegment.__post_init__) n_backfill_centers == 0 means
        # there are no backfill segments at all, so the gate merely skips
        # an empty loop.
        if n_backfill_centers > 0:
            start_index = 0
            for segment in self._segments[:-1]:
                end_index = start_index + len(segment)

                self.circuit_track(
                    omega_input=segment.omega,
                    start_index=start_index,
                    end_index=end_index,
                    no_beam=True,
                )
                start_index = end_index

    def _update_frame_rotations(self) -> None:
        r"""
        Compute this passage's component frame rotations.

        The coarse state is source-split (the envelope ODE is linear, so
        superposition is exact): the BEAM component lives in the
        demodulation frame, the GENERATOR component is natively anchored
        to the piecewise design clock (its current is injected as a
        constant per segment at each segment's own design frequency --
        samples of the design program). Composing the demodulation-frame
        sum therefore rotates the generator component by

        .. math::
            e^{-i(\phi_\mathsf{clock} + \phi_\mathsf{acc})}

        (the station clock + the accumulated grid-vs-carrier phase
        ``phi_acc``). The station clock ``phi_clock = phi_rf_loop`` is
        the per-station phase-loop offset the station adds to the design
        phase through ``phi_rf`` (the feedback refuses an RF-frequency
        offset, so no frequency slip enters it). The readout later adds
        ``phi_acc`` back and the station adds the clock, so the generator
        component nets to its design-clock phase -- it appears at MINUS
        the station clock relative to the RF, the walk-off of a
        design-locked drive under a phase-loop step (see
        :meth:`_write_station_readout`; the step itself is carried per
        cell, see :meth:`_clock_phase_loop`).

        The kick-frame rotation ``exp(+i phi_acc)`` rotates the
        demodulation-frame sum into the frame of the applied kick; the PI
        error is formed there, so the loop regulates the voltage the
        station actually applies.

        The PI-error rotation ``exp(+i phi_clock)`` then takes that
        error into the ACTUATOR frame. The controller returns a generator
        current, which drives the design-anchored generator component, so
        ``d(V_kick) / d(I_gen)`` carries the composition's
        ``exp(-i phi_clock)``; rotating the error back cancels it, and
        the open-loop gain stays real instead of turning with the station
        clock. Note ``phi_acc`` cancels between the two rotations, which
        is why this third one uses the station clock alone.

        **Which** ``phi_acc``. The forward span, the fine grid and the
        readout use the forward segment's accumulated phase: the scalars
        ``_generator_frame_rotation`` and ``_kick_frame_rotation``. The
        backfill span replays the interval since this station's previous
        passage, over which the phase is still accumulating, so every
        backfill cell takes the phase accumulated up to THAT cell
        (:meth:`~blond.physics.feedbacks.rf_center_grid.RFCenterGridMixin._backfill_center_phases`),
        running from the previous passage's phase to this one's: the
        backfill entries of ``_cell_generator_frame_rotations`` and
        ``_cell_kick_frame_rotations``, one per backfill centre.
        With the passage's final phase there instead, the beam-induced part
        of the carried voltage would be rotated by the phase still to
        accumulate, and the kick-frame voltage would jump by one passage's
        increment where the previous forward span hands over to this
        backfill span. Both rotations of a cell use the same phase, so the
        generator component still nets to its design-clock phase on every
        cell. Every cell also composes with the phase-loop offset in
        force at it (:meth:`_phase_loop_offsets_of_grid`), and where that
        offset steps from one cell to the next the carried beam-sourced
        envelope is counter-rotated into the new frame by a per-cell beam
        step rotation -- the field stays put in the cavity while the RF
        reference moves. The fine solve, seeded before the forward span
        and run in the readout cell's frame, takes the product of the
        steps up to that cell (:meth:`_beam_step_rotation_into_readout_frame`).

        The first two are exactly ``1 + 0j`` without a phase-loop offset
        and without multi-section acceleration, on every backfill cell too;
        the third is exactly ``1 + 0j`` whenever the station clock is
        zero, independently of ``phi_acc`` (the zero short-circuits keep
        the unrotated path free of ``exp`` sign dust).

        Notes
        -----
        ORDERING: needs the per-passage station clock (the phase-loop
        offsets, whose first step is taken from ``_phi_rf_loop_seen`` as
        the previous passage left it), this passage's
        ``_forward_accumulated_phase`` and its complete grid (the backfill segments are
        ``_segments[:-1]``); must precede every :meth:`circuit_track` of the
        passage, whose per-cell sum composition and PI error read the
        rotations off the instance.
        """
        backfill_center_phases = self._backfill_center_phases()
        n_backfill_cells = len(backfill_center_phases)
        n_cells = max(len(self._rf_centers), n_backfill_cells)
        n_forward_cells = n_cells - n_backfill_cells
        # The phase-loop offset of every cell of this grid: what a clocked
        # loop wrote, or -- without one -- the offset in force before this
        # passage on the backfill cells and the station's current offset
        # on the forward span (a step at the first forward cell).
        offsets = self._phase_loop_offsets_of_grid(
            n_backfill_cells=n_backfill_cells, n_forward_cells=n_forward_cells
        )
        # The offset the readout, the fine grid and the kick run in: the
        # station's, which a clocked loop set to the bunch cell's.
        forward_offset = self.phi_rf_loop
        # The station clock: the phase-loop offset, applied by the station
        # through ``phi_rf`` and walking the design-anchored generator
        # component off the RF. The per-passage scalars are the forward
        # span's, which the fine grid and the readout run in.
        station_clock = forward_offset
        accumulated_phase = self._forward_accumulated_phase
        generator_phase = station_clock + accumulated_phase
        self._generator_frame_rotation = (
            1.0 + 0.0j
            if generator_phase == 0.0
            else complex(np.exp(-1j * generator_phase))
        )
        self._kick_frame_rotation = (
            1.0 + 0.0j
            if accumulated_phase == 0.0
            else complex(np.exp(1j * accumulated_phase))
        )
        # Actuator frame of the PI error. The error is read out in the
        # KICK frame, but the controller's output is a generator
        # current, which drives the DESIGN-anchored generator
        # component: the composition multiplies it by the generator
        # frame rotation, so ``d(V_kick) / d(I_gen)`` carries
        # ``exp(-i station clock)``. Handing the kick-frame error
        # straight to the controller would therefore rotate the
        # open-loop gain by that factor (the proportional path's sign
        # inverts past a phase-loop offset of pi/2). Rotating the error
        # back cancels it exactly. Unity, so bit-identical,
        # whenever the clock is zero.
        self._pi_error_frame_rotation = (
            1.0 + 0.0j
            if station_clock == 0.0
            else complex(np.exp(1j * station_clock))
        )
        # The same rotations per cell. Backfill cells take the phase
        # accumulated up to them and the offset in force at them; the
        # forward cells take the forward span's scalars (filled from the
        # scalars, so the two agree to the bit), with the exact-zero
        # short-circuit everywhere: an unrotated passage composes and
        # regulates every cell with exactly 1 + 0j.
        backfill_clocks = offsets[:n_backfill_cells]
        backfill_generator_phases = backfill_clocks + backfill_center_phases
        generator = np.full(
            n_cells, self._generator_frame_rotation, dtype=np.complex128
        )
        # ``unit_phasors`` is ``np.where(phase == 0, 1, exp(+-1j phase))``
        # to the bit, compiled and without the ``exp`` of a zero phase.
        generator[:n_backfill_cells] = unit_phasors(
            backfill_generator_phases, -1.0
        )
        kick = np.full(n_cells, self._kick_frame_rotation, dtype=np.complex128)
        kick[:n_backfill_cells] = unit_phasors(backfill_center_phases, 1.0)
        pi_error = np.full(
            n_cells, self._pi_error_frame_rotation, dtype=np.complex128
        )
        pi_error[:n_backfill_cells] = unit_phasors(backfill_clocks, 1.0)
        # A clocked loop may step the offset inside the forward span too
        # (in the empty tail of a profile window). Forward cells at the
        # bunch cell's offset keep the scalars, to the bit; the others get
        # their own rotations, so the generator walk-off and the PI error
        # are consistent with the beam step rotation on every cell.
        forward_offsets = offsets[n_backfill_cells:]
        stepped = forward_offsets != forward_offset
        if np.any(stepped):
            forward_clocks = forward_offsets
            forward_generator_phases = forward_clocks + accumulated_phase
            generator[n_backfill_cells:] = np.where(
                stepped,
                np.where(
                    forward_generator_phases == 0.0,
                    1.0 + 0.0j,
                    np.exp(-1j * forward_generator_phases),
                ),
                self._generator_frame_rotation,
            )
            pi_error[n_backfill_cells:] = np.where(
                stepped,
                np.where(
                    forward_clocks == 0.0,
                    1.0 + 0.0j,
                    np.exp(1j * forward_clocks),
                ),
                self._pi_error_frame_rotation,
            )
        # Where the offset steps from one cell to the next (the first cell
        # steps from the offset the previous passage ended on), the carried
        # beam-sourced envelope -- which stays put in the cavity -- is
        # counter-rotated into the new frame. Exactly unity elsewhere.
        steps = np.diff(offsets, prepend=self._phi_rf_loop_seen)
        # A change of the design phase since the previous passage moves
        # the RF reference just as a phase-loop step does (the station
        # kicks with phi_rf_design + phi_rf_loop, and the
        # demodulation follows that sum), so the carried beam-sourced
        # envelope is counter-rotated by it too, at this passage -- the
        # first forward cell. The generator component is anchored to the
        # design clock and follows the design phase by construction.
        design_phase = self.phi_rf_design
        if self._phi_rf_design_seen is not None and n_forward_cells > 0:
            steps[n_backfill_cells] += design_phase - self._phi_rf_design_seen
        self._phi_rf_design_seen = float(design_phase)
        beam_step = unit_phasors(steps, -1.0)
        self._cell_generator_frame_rotations = generator
        self._cell_kick_frame_rotations = kick
        self._cell_pi_error_frame_rotations = pi_error
        self._cell_beam_step_rotations = beam_step
        self._cell_phase_loop_offsets = offsets
        if n_cells > 0:
            self._phi_rf_loop_seen = float(offsets[-1])

    def _phase_loop_offsets_of_grid(
        self, n_backfill_cells: int, n_forward_cells: int
    ) -> NumpyArray:
        """
        The phase-loop offset of every cell of this passage's grid [rad].

        With a clocked loop (:meth:`_clock_phase_loop`) every cell takes
        the loop's output sample by sample. Without one the offset the previous
        passage ended on holds over the backfill cells and the station's
        current ``phi_rf_loop`` over the forward span: a written offset is
        a step at the first forward cell, i.e. at this passage.

        Parameters
        ----------
        n_backfill_cells
            Backfill cells of the grid.
        n_forward_cells
            Forward cells of the grid.

        Returns
        -------
        offsets
            One offset per cell, backfill cells first.
        """
        offsets = np.empty(n_backfill_cells + n_forward_cells)
        clocked = self._clocked_phase_loop_offsets
        if clocked is not None and len(clocked) == len(offsets):
            return clocked
        offsets[:n_backfill_cells] = self._phi_rf_loop_seen
        offsets[n_backfill_cells:] = self.phi_rf_loop
        return offsets

    def _clock_phase_loop(
        self, beam: BeamBaseClass, span: PerTurnGridSpan
    ) -> None:
        """
        Run the station's phase loop over this passage's backfill cells.

        Nothing happens without a loop on the parent station. With one,
        the passing bunch's centroid phase is recorded first, stamped with
        the cell of its passage (the first forward cell), then the loop's
        output is sampled on every controller sample of the whole grid
        (:meth:`~blond.physics.feedbacks.station_phase_loop.StationPhaseLoop.offsets_for_n_coarse_cells`),
        backfill and forward span alike, and the offset in force at the
        bunch's cell is written into the station's ``phi_rf_loop`` for this
        passage's kick. A write can therefore land anywhere between
        passages, also inside the empty tail of a profile window; the
        readout and the demodulation of this passage's deposit run in the
        frame of the bunch's own cell, which is recorded as
        ``_readout_frame_cell`` so the fine solve's seed can be brought
        into that frame (:meth:`_beam_step_rotation_into_readout_frame`).

        Parameters
        ----------
        beam
            Beam passing this station now.
        span
            The span :meth:`_rebuild_per_turn_grid` returned.

        Notes
        -----
        ORDERING: must precede :meth:`_update_frame_rotations`, which
        reads the offsets, and follow the grid rebuild, whose cell counts
        it needs. Recording the measurement first lets a zero-latency
        write land on the very next sample; it cannot reach this passage's
        kick either way, since the field has no time to move.
        """
        loop = self.phase_loop
        if loop is None:
            self._clocked_phase_loop_offsets = None
            # Without a loop a written offset is a step at the first
            # forward cell, whose frame the readout then runs in.
            self._readout_frame_cell = span.n_backfill_centers
            return
        # What a pickup over the profile window sees: the centroid of the
        # particles inside it. Particles that left the window -- escapees
        # drifting away from the bucket -- would otherwise pull the mean
        # with an unbounded lever arm.
        centroid = (
            self._bunch_centroid_in_profile_window(beam)
            if beam.common_array_size > 0
            else None
        )
        measured = centroid is not None
        # The bunch's own cell of the forward span: the forward cell the
        # demodulation bins the centroid's charge into
        # (``rf_beam_current``: ``round((t + dT - T / 2) / T)``), so that
        # the readout and the deposit share one frame.
        bunch_cell = span.n_backfill_centers
        if measured and span.n_forward_centers > 0:
            sampling_time, dT = self._forward_binning(
                n_points=span.n_forward_centers,
                remaining_delta_t_from_backfill=span.residual_from_backfill_span,
            )
            forward_cell = np.round(
                (centroid + dT - sampling_time / 2) / sampling_time
            )
            bunch_cell += int(
                np.clip(forward_cell, 0, span.n_forward_centers - 1)
            )
        self._readout_frame_cell = bunch_cell
        passage_cell = self._cells_tracked + bunch_cell
        if measured:
            error = loop.measure(
                float(self.omega_rf_design) * centroid,
                time=float(beam.reference.time),
                cell=passage_cell,
                applied=0.0,
            )
        offsets = loop.offsets_for_n_coarse_cells(
            self._cells_tracked,
            span.n_backfill_centers + span.n_forward_centers,
            controller_update_interval=self._controller_update_interval,
            carried=self._phi_rf_loop_seen,
        )
        at_bunch = (
            float(offsets[bunch_cell])
            if span.n_forward_centers > 0
            else (
                float(offsets[-1]) if len(offsets) else self._phi_rf_loop_seen
            )
        )
        self._clocked_phase_loop_offsets = offsets
        self._parent_rf_station.phi_rf_loop = at_bunch
        if measured:
            loop.record.corrections[-1] = at_bunch
            del error

    def _bunch_centroid_in_profile_window(
        self, beam: BeamBaseClass
    ) -> float | None:
        """
        Mean ``dt`` of the particles inside this feedback's profile window.

        Parameters
        ----------
        beam
            Beam passing this station now.

        Returns
        -------
        centroid
            Mean arrival time [s] over the particles between the outer
            bin edges of ``profile``, over all processes when the beam is
            distributed; ``None`` if none is inside.

        Notes
        -----
        Once per passage: one masked reduction over the beam and two
        scalars to the host -- the same cost as the mean over all
        particles it replaces.
        """
        hist_x = self.profile.hist_x
        half_bin = 0.5 * float(self.profile.hist_step)
        window_start = float(hist_x[0]) - half_bin
        window_stop = float(hist_x[-1]) + half_bin
        distributed_dt = beam._dt
        dt = distributed_dt.array_local
        inside = dt[(dt >= window_start) & (dt < window_stop)]
        dt_sum = float(backend.sum(inside))
        count = int(inside.size)
        if getattr(distributed_dt, "_is_distributed", False):
            from mpi4py import MPI

            communicator = distributed_dt._comm
            dt_sum = communicator.allreduce(dt_sum, op=MPI.SUM)
            count = communicator.allreduce(count, op=MPI.SUM)
        return dt_sum / count if count > 0 else None

    def _forward_binning(
        self, n_points: int, remaining_delta_t_from_backfill: float
    ) -> tuple[float, float]:
        """
        Coarse cell length and time shift that bin the forward span's charge.

        The one place both are formed, so the phase loop's bunch cell and
        the demodulation (:meth:`calculate_rf_beam_current_partial`) map a
        time to the same coarse cell, ``round((t + dT - T / 2) / T)``.

        Parameters
        ----------
        n_points
            Number of forward-span coarse cells.
        remaining_delta_t_from_backfill
            The tail the backfill span leaves before the first forward
            centre [s] (``PerTurnGridSpan.residual_from_backfill_span``).

        Returns
        -------
        sampling_time
            Coarse cell length ``T`` of the forward span [s].
        dT
            Binning time shift [s]; see the demodulation frame notes in
            :meth:`calculate_rf_beam_current_partial`.
        """
        sampling_time = (
            self.n_rf_periods_per_coarse_grid
            * 2
            * np.pi
            / self._forward_segment_omega_design
        )
        if self.n_rf_periods_per_coarse_grid < 1:
            dT = (
                self._rf_centers[len(self._rf_centers) - n_points]
                + remaining_delta_t_from_backfill
            )
        else:
            dT = remaining_delta_t_from_backfill
        return sampling_time, dT

    def _track_forward_span(
        self, beam: BeamBaseClass, span: PerTurnGridSpan
    ) -> None:
        """
        Demodulate the beam current and advance the forward segment.

        Parameters
        ----------
        beam
            Beam passing this station now.
        span
            The span :meth:`_rebuild_per_turn_grid` returned for this
            passage. Its ``residual_from_backfill_span`` is the demodulation
            frame; re-reading
            ``_residual_time_last_rf_centers_calculation`` off the instance
            instead would yield the forward-overwritten value and silently
            shift that frame.

        Notes
        -----
        PRECONDITION: ``self._forward_accumulated_phase`` must already be
        this passage's -- :meth:`calculate_rf_beam_current_partial` reads
        the attribute directly (``carrier_phase_offset = -(phi_rf +
        _forward_accumulated_phase)``) and :meth:`_write_station_readout`
        adds it back on top of the ``phi_rf`` the station itself applies
        -- the identical total -- or the demodulation/readout chain no
        longer closes.
        """
        # default behavior
        self.calculate_rf_beam_current_partial(
            beam=beam,
            n_points=span.n_forward_centers,
            remaining_delta_t_from_backfill=span.residual_from_backfill_span,
        )

        self.circuit_track(
            omega_input=self._forward_segment_omega_design,
            no_beam=False,
            start_index=len(self._rf_centers) - span.n_forward_centers,
            end_index=len(self._rf_centers),
        )  # for all rf_centers

    def _write_station_readout(self, accumulated_phase: float) -> None:
        r"""
        Write ``relative_voltage_correction`` and ``phase_correction``.

        Parameters
        ----------
        accumulated_phase
            The forward segment's accumulated grid-vs-carrier phase [rad]
            the demodulation of this passage subtracted, i.e.
            ``self._forward_accumulated_phase``. Passed in rather than
            re-read so the readout provably adds back the very same total
            (see :meth:`_track_forward_span`).

        Notes
        -----
        ORDERING: must run after :meth:`_track_forward_span`, which fills
        the fine-grid antenna voltage this readout converts.

        **Readout composition (per-component anchoring).** The fine-grid
        envelope this readout converts is the demodulation-frame sum

        .. math::
            V = V_\mathrm{beam}
                + V_\mathrm{gen}\,
                  e^{-i(\phi_\mathsf{loop} + \phi_\mathsf{acc})},

        with ``phi_acc`` the forward segment's accumulated phase and
        ``phi_loop`` the station's phase-loop offset. The station applies
        ``sin(omega_rf ts + phi_rf + phase_correction)``, ``phi_rf =
        phi_rf_design + phi_rf_loop``, with ``phase_correction = angle(V) +
        phi_acc``, so each component nets, relative to the design RF wave
        ``omega_rf ts + phi_rf_design``:

        - beam component: ``angle(V_beam) + phi_rf_loop + phi_acc``
          against that wave, i.e. ``angle(V_beam) + phi_rf + phi_acc``
          in absolute phase -- exactly the total its demodulation
          subtracted (``carrier_phase_offset = -(phi_rf +
          _forward_accumulated_phase)``; see
          :meth:`calculate_rf_beam_current_partial`); the station
          supplies the ``phi_rf`` half and this readout the ``phi_acc``
          half, so the chain closes for every carried deposit;
        - generator component: ``angle(V_gen) + 0`` -- design-locked, as
          the klystron drive follows the design programme. Relative to the
          RF the station kicks with, the driven field therefore appears at
          minus the phase-loop offset. Without a phase-loop offset and
          without multi-section acceleration ``phi_loop`` and ``phi_acc``
          are both zero, and a driven, beam-free cavity on its setpoint
          reads out ``phase_correction == 0`` -- the feedback is a no-op.
        """
        # Convert to amplitude and phase
        self.relative_voltage_correction, alpha_sum = cartesian_to_polar(
            IQ_vector=self.antenna_voltage_fine_grid,
        )

        # Calculate OTFB correction w.r.t. RF voltage and phase in RFStation
        # Guard the zero: with no programmed voltage at this harmonic there
        # is nothing to correct RELATIVE to, and the division would make the
        # correction inf/NaN. calc_gap_voltage_with_feedbacks multiplies the
        # same zero back in, so the harmonic's contribution should simply be
        # zero -- a correction factor of 0 reproduces that exactly, whereas
        # NaN poisons the whole summed gap voltage and every particle kick
        # taken from it.
        parent_voltage = self.get_voltage_from_parent_rf_station()
        if parent_voltage == 0.0:
            self.relative_voltage_correction = np.zeros_like(
                self.relative_voltage_correction
            )
        else:
            self.relative_voltage_correction /= parent_voltage
        # The station applies phi_rf; adding the accumulated phase here
        # completes the readout to the same total the demodulation
        # subtracted (see calculate_rf_beam_current_partial). Exactly +0.0
        # without multi-section acceleration.
        #
        # The reference is the phase of the station voltage, one number
        # (0 or pi), not the mean over ``station_voltage_coarse_grid`` --
        # a whole-grid array of copies of it, whose mean is pi only up to
        # the rounding of the sum, and which cost a grid-sized pass per
        # passage.
        self.phase_correction = (
            alpha_sum - float(np.angle(parent_voltage)) + accumulated_phase
        )

    def _state_before_forward_span(
        self, forward_start: int
    ) -> tuple[complex, complex]:
        """
        Coarse state at the centre preceding the forward segment.

        The fine solve is seeded there rather than at the first forward
        centre, so that no deposit of this passage sits inside its own
        initial condition. With backfill cells that centre is the last
        backfill one; without them it is the state carried across the
        passage boundary.

        The two source-split components are composed with the FORWARD
        passage's generator rotation -- the frame the fine grid, and the
        forward span it continues, run in -- rather than with the rotation
        of the backfill cell the state is taken from; the beam-sourced one
        is first counter-rotated by every phase-loop step from the first
        forward cell up to the readout cell
        (:meth:`_beam_step_rotation_into_readout_frame`), which is where
        the forward recursion itself has taken it by the bunch's cell.

        Parameters
        ----------
        forward_start
            Whole-turn coarse index of the first forward cell.

        Returns
        -------
        seed_voltage
            Demodulation-frame antenna voltage at that centre [V].
        held_generator_current
            Generator current driving the step into the first forward
            cell [A] -- the held command, or the klystron's output with a
            klystron pole -- in the design frame the grid is recorded in.
        """
        if forward_start > 0:
            voltage_beam = self.antenna_voltage_beam_coarse_grid[
                forward_start - 1
            ]
            voltage_gen = self.antenna_voltage_gen_coarse_grid[
                forward_start - 1
            ]
            held_generator_current = self.generator_current_coarse_grid[
                forward_start - 1
            ]
        else:
            voltage_beam = self._last_val_ant_voltage_beam
            voltage_gen = self._last_val_ant_voltage_gen
            held_generator_current = self._last_val_generator_current
        beam_step_rotation = self._beam_step_rotation_into_readout_frame(
            forward_start
        )
        if beam_step_rotation != 1.0:
            voltage_beam = voltage_beam * beam_step_rotation
        return (
            complex(
                voltage_beam + voltage_gen * self._generator_frame_rotation
            ),
            complex(held_generator_current),
        )

    def _resolve_fine_grid_voltage(self, omega_input: float) -> None:
        """
        Resolve this passage's forward segment onto the fine (profile) grid.

        The second half of :meth:`circuit_track`, run only when the
        segment carries beam. The coarse recursion has just filled the
        forward segment; the fine solve is seeded from the coarse state at
        the centre BEFORE its first cell
        (:meth:`_state_before_forward_span`), propagated to
        ``profile.cut_left`` with the recorded generator drive, and the
        beam-loaded fine response is then integrated at histogram centres.

        Seeding before the span rather than at the first forward centre is
        what lets that first cell carry charge: its deposit drives the
        coarse step into its own centre once, and the fine solve
        integrates the same charge once. A seed taken AT that centre would
        already contain the cell's own deposit, which is why the window
        used to be constrained to start at or after it with a charge-free
        first cell. The seed centre is never later than ``cut_left`` -- it
        lies at or before the passage origin, which ``cut_left`` is
        asserted to be at or past -- so the propagation never runs backwards, and
        no later coarse voltage enters the seed.

        Writes ``generator_current_fine_grid`` (the interpolation) and, via
        :meth:`cavity_response_fine`, ``antenna_voltage_fine_grid``.

        Parameters
        ----------
        omega_input
            Frequency of the segment just tracked [rad/s]; sets both the
            fine-grid step phase ``omega * profile.hist_step`` and the
            normalisation of the cavity detuning.
        """
        # The seed centre lies at or before the passage origin (time 0),
        # so the profile window may start exactly there: the propagation
        # to ``cut_left`` is then of zero length, never backwards.
        init_beam_time = self.profile.cut_left
        assert init_beam_time >= 0, (
            f"{init_beam_time=} has to be >= 0, shift profile."
        )

        forward_start = len(self._rf_centers) - self._rf_centers_lengths[-1]
        # Coarse command i drives the interval AFTER centre i, so the
        # command held over the step into the first forward cell is the
        # one of the seed centre: prepending both makes the two arrays
        # cover the whole interval the fine window may start in.
        # Reconstructing that interval with these already-computed
        # commands is what keeps the PI from being stepped a second time,
        # which would advance its delay and integral twice.
        rf_centers = np.concatenate(
            (
                [
                    self._rf_centers[forward_start]
                    - self._step_into_first_cell(
                        omega_input, forward_start, len(self._rf_centers)
                    )
                ],
                self._rf_centers[forward_start:],
            )
        )
        seed_voltage, held_generator_current = self._state_before_forward_span(
            forward_start
        )
        generator_current = np.concatenate(
            (
                [held_generator_current],
                self.generator_current_coarse_grid[forward_start:],
            )
        )
        if self._controller is not None:
            generator_current = self._controller.limit(generator_current)

        generator_current_in_frame = (
            generator_current * self._generator_frame_rotation
        )
        antenna_voltage_init = propagate_beam_free_voltage(
            initial_voltage=seed_voltage,
            generator_current=generator_current_in_frame,
            rf_centers=rf_centers,
            end_time=init_beam_time,
            omega=omega_input,
            R_over_Q=self.R_over_Q,
            Q_L=self.Q_L,
            delta_omega_cavity_resonance=self.delta_omega_cavity_resonance,
        )
        initial_current_index = np.clip(
            np.searchsorted(rf_centers, init_beam_time, side="right") - 1,
            0,
            len(rf_centers) - 1,
        )
        generator_current_init = generator_current[initial_current_index]

        omega_times_dt_fine_grid = omega_input * self.profile.hist_step
        # copy_to_cpu: the feedback signal processing is host-side
        # (scipy), so a GPU-backend profile grid must be brought to host.
        self.generator_current_fine_grid = np.interp(
            copy_to_cpu(self.profile.hist_x),
            rf_centers,
            generator_current,
        )

        relative_detuning = self.delta_omega_cavity_resonance / omega_input
        self.cavity_response_fine(
            initial_voltage_fine_grid=antenna_voltage_init,
            initial_generator_current_fine_grid=generator_current_init,
            omega_times_dt_fine_grid=omega_times_dt_fine_grid,
            relative_detuning=relative_detuning,
            initial_at_bin_edge=True,
        )

    def cavity_response_fine(
        self,
        initial_voltage_fine_grid: float,  # TODO: these should all also be complex
        initial_generator_current_fine_grid: float,
        omega_times_dt_fine_grid: float,
        relative_detuning: float,
        *,
        initial_at_bin_edge: bool = False,
    ):
        r"""
        ACS cavity response model in matrix form on the fine-grid.

        Parameters
        ----------
        initial_voltage_fine_grid : float
            Initial condition of the voltage on the fine grid.
        initial_generator_current_fine_grid : float
            Initial condition of the generator current on the fine grid.
        omega_times_dt_fine_grid
            RF phase advanced in one fine-grid step [rad], i.e.
            ``omega * profile.hist_step``.
        relative_detuning
            Cavity detuning relative to the center frequency.
        initial_at_bin_edge
            True when the initial state is at ``profile.cut_left`` and
            returned voltages must lie at histogram centres. False keeps
            the direct-call convention: the seed precedes the first
            output sample by one full fine step.
        """
        # No actuator clamp here. The controller clamps every coarse command
        # it returns, and the fine-grid current and its initial value are
        # linear interpolations of those commands: a straight line between
        # two points inside the limit circle cannot leave it. A second clamp
        # measured as a no-op (changes of ~1e-17 A on a 0.05 A current, with
        # 98 % of the coarse cells at the limit).

        # The fine solve runs in the DEMODULATION frame of the readout
        # cell: its seed (the state propagated from before the forward
        # span) carries the generator component rotated by the generator
        # frame rotation and the beam-sourced component counter-rotated
        # by the phase-loop steps up to that cell
        # (``_state_before_forward_span``), and its beam current was
        # demodulated in that frame. The raw
        # (design-frame) generator current is rotated the same way into
        # LOCAL inputs -- the solve is linear, so this reproduces the
        # superposition of the two per-component fine solutions exactly.
        # The public ``generator_current_fine_grid`` stays the raw
        # (klystron-limited) design-frame current.
        generator_current_fine_grid = (
            self.generator_current_fine_grid * self._generator_frame_rotation
        )
        initial_generator_current_fine_grid = (
            initial_generator_current_fine_grid
            * self._generator_frame_rotation
        )

        cavity_response_solver = (
            cavity_response_sparse_matrix_second_order
            if self._second_order_fine_grid_solver_enable
            else cavity_response_sparse_matrix
        )
        self.antenna_voltage_fine_grid = cavity_response_solver(
            I_beam=self.beam_current_fine_grid,
            I_gen=generator_current_fine_grid,
            V_ant_init=initial_voltage_fine_grid,
            I_gen_init=initial_generator_current_fine_grid,
            omega_times_dt=omega_times_dt_fine_grid,
            R_over_Q=self.R_over_Q,
            Q_L=self.Q_L,
            relative_detuning=relative_detuning,
            initial_at_bin_edge=initial_at_bin_edge,
        )

        self.antenna_voltage_fine_grid *= self.n_cavities

    def _assert_demodulation_frame_aligned(self, dT: float) -> None:
        r"""
        Reject a demodulation frame that would invert the beam loading.

        Parameters
        ----------
        dT
            The demodulation frame handed to :func:`rf_beam_current` for
            the forward coarse grid.

        Raises
        ------
        ValueError
            If ``omega_c * dT`` is not an odd multiple of ``pi`` while the
            demodulation can actually reach the beam.

        Notes
        -----
        Working the full phase chain through (the ``-e`` charge gauge, the
        ``-i omega_c t`` mixing, the ``+pi/2`` axis alignment, the solver's
        ``-I_beam`` sign, and the station kick ``sin(omega_rf t + phi_rf +
        phase_correction)``), the energy a bunch gives its own wake reduces
        to

        .. math:: \Delta E \propto (R/Q)\,\omega\,q\,\cos(\omega_c\,dT)

        because ``carrier_phase_offset = -(phi_rf +
        _forward_accumulated_phase)`` cancels the station phase and the
        readout phase identically. ``phi_rf_design`` does not survive --
        the grid geometry is design-clock only -- so ``omega_c * dT`` is the
        ONLY free phase left in the implemented beam-loading expression.
        Its energy-loss sign requires ``cos(omega_c * dT) < 0``; recovering
        the full magnitude and phase in this convention requires
        ``omega_c * dT == pi`` (mod ``2 pi``) -- the value the segment
        tiling delivers on every passage, turn 0 included (see
        :meth:`~blond.physics.feedbacks.rf_center_grid.RFCenterGridMixin._close_previous_turn_grid`).
        The physical theorem itself does not prescribe this grid offset.

        The demodulation does not consume this product: the frame is
        stated as exactly ``pi`` (``demodulation_phase`` of
        :func:`~blond.physics.feedbacks.beam_current.rf_beam_current`), so
        the residual's frequency lag under a ramp never reaches the beam
        current. This check is what keeps the two consistent -- a grid
        whose own frame is not ``pi`` does not sit where the stated frame
        assumes, and its deposit lands at the wrong phase in the bucket.

        Half an RF period off and the induced voltage is sign-inverted: the
        bunch is ACCELERATED by its own wake, and the wrongly signed deposit
        then decays only over ``2 Q_L / omega``, i.e. over many turns. This
        is reachable from ordinary inputs -- a segment that does not span a
        whole number of RF periods leaves ``residual = t_rf / 2 + frac *
        t_rf`` -- and no comparison in the suite covers it, hence the check.

        Gated on the demodulation being observable at all: with
        ``R_over_Q == 0`` the beam current cannot produce any antenna
        voltage, and with an empty profile histogram the demodulated charge
        is identically zero. Both are common in pure grid-geometry fixtures,
        whose off-``pi`` frames are inert and must not be rejected.

        The tolerance is ``1e-3 pi``: the worst float noise measured over
        the well-formed feedback suite is ``3.5e-6 pi`` (~290x margin),
        while the smallest reachable real defect is ``0.2 pi``
        (``n_rf_periods_per_coarse_grid = 0.6``), ~200x above it. The
        outcome is unchanged for any tolerance in ``[1e-5, 1e-2] pi``.
        """
        omega_c = self._forward_segment_omega_design
        if omega_c is None:
            return

        theta = omega_c * dT
        # Signed distance from the nearest ODD multiple of pi.
        deviation = (theta % (2 * np.pi)) - np.pi
        if abs(deviation) <= 1e-3 * np.pi:
            return

        # Only complain when the frame can actually reach the beam.
        if not self.R_over_Q:
            return
        if self.profile.hist_y is None:
            return
        if not np.any(copy_to_cpu(self.profile.hist_y)):
            return

        raise ValueError(
            "The coarse grid is not aligned with the RF bucket. The "
            "beam current is demodulated at the convention value pi, and "
            "the grid must sit there too: omega_c * dT == pi (mod 2 pi). "
            f"Here omega_c * dT = {theta / np.pi:.9f} pi, off by "
            f"{deviation / np.pi:.9f} pi, so the deposit lands at that "
            "angle in the bucket -- and beyond 0.5 pi of offset "
            f"(cos(omega_c * dT) = {np.cos(theta):+.6f}) the beam-induced "
            "voltage is sign-inverted, so the bunch would be ACCELERATED "
            "by its own wake instead of losing energy to it. Usual causes: "
            "the harmonic is not a whole number of RF periods per segment "
            "(not divisible by the number of reference-altering elements); "
            "n_rf_periods_per_coarse_grid < 1 with n != 0.5 (the "
            "sub-stepped grid tiles at omega_c * dT = 2 pi n, which is an "
            "odd multiple of pi only for n = 0.5); or a per-turn "
            "design-frequency change so large that the residual carried "
            "from the previous segment is stale. "
            f"[section_index={self.section_index}, "
            f"n_rf_periods_per_coarse_grid="
            f"{self.n_rf_periods_per_coarse_grid}, dT={dT!r}, "
            f"omega_c={omega_c!r}]"
        )

    def calculate_rf_beam_current_partial(
        self,
        beam: BeamBaseClass,
        n_points: int,
        remaining_delta_t_from_backfill: float,
    ) -> None:
        r"""
        Calculate the IQ beam current for the coarse and fine grid.

        Parameters
        ----------
        beam
            Simulation `Beam` object.
        n_points
            Number of points in the resulting coarse grid.
        remaining_delta_t_from_backfill
            Remaining time from the last rf_centers calculation, causes phase shift in beam current calculation.
        """
        if self.profile.active:
            self.profile.track(beam=beam)

        # Beam current from profile. The cell length and binning shift come
        # from _forward_binning, which the phase loop's bunch cell uses too.
        sampling_time_frwrd, dT_demodulation = self._forward_binning(
            n_points=n_points,
            remaining_delta_t_from_backfill=remaining_delta_t_from_backfill,
        )
        # The demodulated current must be rotated into the frame of the
        # coarse-grid envelope recursion. Where that phase lives depends on
        # the grid convention of _generate_rf_centers:
        #
        # * n >= 1 (grid re-seeded at the design bucket phase every turn):
        #   the residual measures the grid against the design buckets and
        #   therefore already contains the *accumulated* acceleration frame
        #   slip (mod t_rf) plus the half-period bucket-centre offset -- the
        #   former residual-only demodulation term, validated by the n = 1
        #   acceleration tests. (The grid geometry is design-clock only.)
        # * n < 1 (sub-stepped grid, tiling continuously across turns): the
        #   demod frame is the gap from the previous turn's last centre to
        #   the first forward centre, which by the tiling construction is
        #   exactly one previous-frequency step: first-centre offset plus
        #   the carried residual (complementary by construction in
        #   _generate_rf_centers, so the sum is immune to the float-bistable
        #   residual landing flip and, being a pure time, to any mod-2*pi
        #   wrap). Constant frame turn over turn to O((n/h) * 2*pi*S) under
        #   a ramp with frame slip S; for n = 0.5 it evaluates to half an RF
        #   period (a pi rotation), the value validated by the static
        #   sub-stepped convolution comparison.

        # omega_c * dT is the only phase left in the beam-loading sign
        # after carrier_phase_offset cancels the station and readout
        # phases; it must be an odd multiple of pi or the bunch gains
        # energy from its own wake. Checked here, at the coarse-grid
        # call site, NOT inside rf_beam_current: the fine-grid-only
        # reference calls anchor on the profile's own hist_x and pass
        # dT = 0.0, for which 0 is the correct frame.
        self._assert_demodulation_frame_aligned(dT_demodulation)

        (
            self.beam_current_fine_grid,
            self.beam_current_forward_coarse_grid,
        ) = rf_beam_current(
            beam=beam,
            profile=self.profile,
            # The demodulation carrier is the *design* RF frequency; the grid
            # geometry stays on the design clock too (the feedback refuses
            # an RF-frequency offset, so the design RF is the RF).
            omega_c=self._forward_segment_omega_design,
            sampling_time=sampling_time_frwrd,
            n_points=n_points,
            # The binning shift only: a physical time, the tail this
            # passage's grid leaves before its first forward centre.
            dT=dT_demodulation,
            # The frame is STATED, not taken from that tail. The
            # convention admits exactly one value, ``pi`` (mod 2 pi), and
            # the grid is built to land on it -- but ``dT_demodulation``
            # is the tail left by the PRECEDING segment while ``omega_c``
            # is THIS segment's carrier, so under a ramp their product is
            # short/long by the fractional per-segment frequency change,
            #     frame lag [pi]  ~  (omega_fwd - omega_prod) / omega ,
            # measured 7.9e-8 pi on RCS1 (the fastest shipped ramp) and up
            # to 3.5e-6 pi on the 4 GeV single-section test ramp. Stating
            # the frame keeps that lag out of the beam-loading phase;
            # ``_assert_demodulation_frame_aligned`` above checks the grid
            # against it, so a grid that does not sit at ``pi`` -- a
            # sub-step other than 0.5, a harmonic that is not a whole
            # number of RF periods per segment -- still raises rather than
            # being silently demodulated at the stated value.
            demodulation_phase=np.pi,
            # Anchor the demodulation to the phase the BEAM actually
            # sees: minus the total that the station and the readout
            # add back on top of ``angle(V_ant)``. That total is the
            # station's RF phase ``phi_rf = phi_rf_design + phi_rf_loop``
            # (applied by the kick, cavities.py) plus the registration
            # phase ``_forward_accumulated_phase`` (applied via
            # ``phase_correction``), so the chain closes for every
            # deposit however long it is carried.
            #
            # Subtracting exactly that total is what makes a bunch LOSE
            # energy to its own wake: in this implementation's mixing and
            # kick convention the stated frame ``pi`` cancels the
            # ``-elementary_charge`` sign of the demodulated charge
            # (``rf_beam_current``), so the beam-loading sign is right
            # when ``demodulation phase + carrier_phase_offset + total ==
            # pi``, which holds only when the DESIGN RF phase is
            # subtracted too. (A convention of this grid, not a statement
            # of the fundamental theorem of beam loading; the alignment
            # guard checks frame continuity, each segment a whole number
            # of RF periods.) Omitting ``phi_rf_design`` rotates the beam-induced
            # voltage by ``-phi_rf_design``, and at
            # ``phi_rf_design = pi`` -- the ordinary above-transition
            # idiom -- it inverts the beam loading outright: the bunch
            # is accelerated by its own wake.
            #
            # The generator component deliberately does NOT carry
            # ``phi_rf_design``: the klystron drive is locked to the
            # design RF wave, which the station itself supplies through
            # ``phi_rf``, so ``_generator_frame_rotation`` stays as it
            # is (see :meth:`_update_frame_rotations`). Exactly -0.0,
            # hence a bit-identical demodulation, for the shipped
            # ``phi_rf_design = 0`` runs without multi-section
            # acceleration or a phase-loop offset.
            carrier_phase_offset=-(
                self.phi_rf + self._forward_accumulated_phase
            ),
            # The step from this passage's last centre into the next
            # passage's grid has no cell of its own, so it carries no beam
            # current, and charge past that centre is rejected outright:
            # the window must stay clear of the end of the coarse grid.
            forbid_charge_in_last_coarse_cell=True,
        )

        # Convert RF beam currents to be in units of Amperes
        self.beam_current_fine_grid = (
            self.beam_current_fine_grid / self.profile.hist_step
        )
        self.beam_current_forward_coarse_grid = (
            self.beam_current_forward_coarse_grid / sampling_time_frwrd
        )
