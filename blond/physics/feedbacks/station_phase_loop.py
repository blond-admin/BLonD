# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""
Station-attached beam phase loop, clocked by the station's cavity feedback.

A loop attached to one RF station, the way its cavity feedback is, and run
on that feedback's controller clock. At every passage of a bunch -- either
bunch of a counter-rotating pair, the loop does not know which -- the
feedback hands the loop the bunch's centroid RF phase, which the loop
measures against a reference and appends to the station's record, stamped
with the coarse-grid cell of the passage and the bunch's reference time.
On every controller sample the loop's output is::

    phi_rf_loop = -gain * error(newest entry >= n_delay samples old)
                  + integral(after that same entry)

held between samples, and the feedback carries it cell by cell over its
whole grid, the empty tail of a profile window included: the RF reference
steps at the sample where a measurement becomes old enough, wherever that
falls between passages, and the cavity feedback keeps the field in place
across each step (its per-cell beam step rotations). The station's
:attr:`~blond.physics.rf_station.RFStationBaseClass.phi_rf_loop` is the
offset in force at the bunch's own cell, which its kick, readout and
demodulation run in. A measurement cannot reach its own kick: the field
has no time to move. Nothing old enough writes ``0``.

Why per station and not once per turn: on a ring whose synchrotron tune is
of order one per turn (the muon-collider RCS advance 1.25 synchrotron
periods per turn at injection) a once-per-turn record of the bunch phase is
aliased and a once-per-turn correction is more than a synchrotron period
late; the stations sample the oscillation many times per period instead.
The global loops of :mod:`blond.physics.feedbacks.beam_feedback` stay what
they are -- their coupling to a cavity feedback is a deliberate non-goal --
while this loop writes the station's own RF phase.

What the bunch is kicked with is the station's *field*, which the LLRF
settles on the written reference after the reference moved: a bunch's own
command reaches it when it returns, a turn later, and a counter-rotating
bunch's command in between. On a ring symmetric for the two bunches both
carry the same dipole, so a beam-blind loop acts on one oscillation sampled
at every passage. The linear model of that (the muon-collider example's
``phase_loop_analysis``) says which gain and latency damp on which ring.

The same sign that damps the oscillation is positive feedback on a static
error: a static RF phase offset moves the bunch's fixed point by minus
itself, so the proportional loop alone holds the bunch ``1 / (1 - gain)``
times as far off its reference. The optional integral term (``0`` by
default) sums the measured errors and enters with the opposite sign,
which drives the static error to zero; see
:attr:`StationPhaseLoop.integral`.

The optional ``per_direction`` rule (off by default) builds every sample's
output from the newest measurement of the bunch that passes next instead,
so each bunch is corrected with its own error of a turn earlier. This is
necessary when the bunches do not carry the same dipole error.

A station without a cavity feedback never clocks its loop.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from numpy.typing import NumpyArray

    from blond.physics.feedbacks.cavity_feedback import IQCavityFeedbackBase
    from blond.physics.feedbacks.feedforward_table import FeedforwardTable
    from blond.physics.rf_station import RFStationBaseClass


def wrap_phase(phase: float) -> float:
    """
    Fold an RF phase into ``[-pi, pi)``.

    Parameters
    ----------
    phase
        Phase [rad].

    Returns
    -------
    wrapped
        The same angle in ``[-pi, pi)``: ``pi`` itself maps to ``-pi``.
    """
    return float((phase + np.pi) % (2.0 * np.pi) - np.pi)


@dataclass(frozen=True)
class GainSchedule:
    """
    A piecewise-constant loop gain, looked up on the feedback's cell clock.

    The hardware equivalent of a function generator driving the loop's
    gain register along the cycle: one entry per run of ``cells_per_entry``
    coarse cells, read out on the cell clock rather than held for a whole
    passage.  Reading it per cell is what keeps a passage's *backfill*
    span honest -- those cells have already elapsed when the loop
    reconstructs them, and each takes the entry that covered it rather
    than whichever entry is current at the reconstruction.

    On a ramping machine the natural entry is one RF section of one turn,
    the step the energy programme itself is written on, so a whole ramp is
    ``n_sections * n_turns`` entries.  A per-turn table is the same object
    with ``cells_per_entry`` a turn's worth of cells.

    Raises
    ------
    ValueError
        If the table is empty or ``cells_per_entry`` is not positive.
    """

    gains: tuple[float, ...]
    """The table [1], in cell order; one RF phase offset per radian of
    measured error, as :attr:`StationPhaseLoop.gain`."""
    cells_per_entry: int
    """Cells each entry spans."""
    first_cell: int = 0
    """Cell clock the table starts at; earlier cells take the first entry."""

    def __post_init__(self) -> None:
        """Freeze the table into plain floats and validate its span."""
        object.__setattr__(
            self, "gains", tuple(float(gain) for gain in self.gains)
        )
        object.__setattr__(self, "cells_per_entry", int(self.cells_per_entry))
        object.__setattr__(self, "first_cell", int(self.first_cell))
        if not self.gains:
            raise ValueError("a gain schedule needs at least one entry")
        if self.cells_per_entry < 1:
            raise ValueError(
                f"cells_per_entry={self.cells_per_entry} must be >= 1"
            )

    @classmethod
    def per_entry(
        cls, gains: Sequence[float], *, cells_per_entry: int, **changes: int
    ) -> GainSchedule:
        """
        The table with its entries spanning ``cells_per_entry`` cells each.

        Parameters
        ----------
        gains
            The table [1].
        cells_per_entry
            Cells each entry spans.
        **changes
            Further fields, e.g. ``first_cell``.

        Returns
        -------
        schedule
            The schedule.
        """
        return cls(
            gains=tuple(gains), cells_per_entry=cells_per_entry, **changes
        )

    @property
    def n_entries(self) -> int:
        """
        Count the entries of the table.

        Returns
        -------
        n_entries
            Length of :attr:`gains`.
        """
        return len(self.gains)

    @property
    def n_cells(self) -> int:
        """
        Count the cells spanned before the last entry starts to hold.

        Returns
        -------
        n_cells
            ``n_entries * cells_per_entry``.
        """
        return self.n_entries * self.cells_per_entry

    def gain_at(self, cell: int) -> float:
        """
        The gain in force at a cell [1].

        Parameters
        ----------
        cell
            Cell clock value.

        Returns
        -------
        gain
            The entry covering ``cell``; the first one before the table
            starts and the last one past its end, so a run longer than the
            table coasts on its final value rather than dropping to zero.
        """
        index = (int(cell) - self.first_cell) // self.cells_per_entry
        if index < 0:
            index = 0
        elif index >= self.n_entries:
            index = self.n_entries - 1
        return self.gains[index]


@dataclass
class StationPhaseLoopRecord:
    """
    What one station's loop measured and applied, in the order it happened.

    One record per station by default; several loops may share one, in
    which case ``as_arrays`` interleaves them by time and the integral is
    pooled. Each loop still acts only on the passages its own feedback
    measured (``owners``), because the cells of different feedbacks are
    counted on different clocks.
    """

    times: list[float] = field(default_factory=list)
    """Reference time of each passage [s], as the passing bunch carries it."""
    cells: list[int] = field(default_factory=list)
    """Coarse-grid cell of each passage, on the feedback's cell clock."""
    errors: list[float] = field(default_factory=list)
    """Centroid phase error at each passage [rad]."""
    corrections: list[float] = field(default_factory=list)
    """RF phase offset in force at each passage's kick [rad]."""
    integrals: list[float] = field(default_factory=list)
    """Integral term after each passage [rad], the running sum, in the order
    the passages were measured, of each error times the integral gain in
    force at its cell. A record shared by several loops sums over all of
    them, which pools their integral."""
    owners: list[int] = field(default_factory=list)
    """Identity (``id``) of the loop that measured each passage, so a loop
    sharing the record selects only its own entries by cell."""
    counter_rotating: list[bool] = field(default_factory=list)
    """Whether each passage was the counter-rotating bunch's. Read only by
    a ``per_direction`` loop, to tell the two bunches' measurements apart."""

    def as_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Times, errors and corrections as arrays sorted by time.

        Returns
        -------
        times, errors, corrections
            Time-ordered copies.
        """
        order = np.argsort(self.times, kind="stable")
        return (
            np.asarray(self.times, dtype=float)[order],
            np.asarray(self.errors, dtype=float)[order],
            np.asarray(self.corrections, dtype=float)[order],
        )

    def newest_at_or_before(
        self, cell: int, owner: int | None = None
    ) -> int | None:
        """
        Index of the newest entry stamped at or before ``cell``.

        Parameters
        ----------
        cell
            Cell on the feedback's cell clock.
        owner
            Only entries measured by this loop (``id`` of the loop); all
            entries if ``None``. Cells of different feedbacks are counted
            on different clocks, so only one owner's stamps compare.

        Returns
        -------
        index
            Position in the lists, or ``None`` if no entry is that old.
            Entries are scanned from the newest, so a record appended out
            of order still yields the newest old-enough one.
        """
        best: int | None = None
        for index in range(len(self.cells) - 1, -1, -1):
            if owner is not None and (
                index >= len(self.owners) or self.owners[index] != owner
            ):
                continue
            stamp = self.cells[index]
            if stamp <= cell and (best is None or stamp > self.cells[best]):
                best = index
        return best

    def is_counter_rotating_entry(self, index: int) -> bool:
        """
        Whether entry ``index`` was left by the counter-rotating bunch.

        Parameters
        ----------
        index
            Position in the lists.

        Returns
        -------
        is_counter_rotating
            The recorded direction; ``False`` for an entry appended
            without one.
        """
        return index < len(self.counter_rotating) and bool(
            self.counter_rotating[index]
        )

    def newest_entry_of_next_bunch(
        self, cell: int, owner: int | None = None
    ) -> int | None:
        """
        Index of the newest entry of the bunch that passes next.

        Two counter-rotating bunches pass a station in turn. The bunch
        that passes next is therefore taken to be the one that did NOT
        leave the newest entry stamped at or before ``cell``, and its own
        newest entry stamped at or before ``cell`` is returned: its
        passage of a turn earlier.

        Parameters
        ----------
        cell
            Cell on the feedback's cell clock.
        owner
            Only entries measured by this loop (``id`` of the loop); all
            entries if ``None``.

        Returns
        -------
        index
            Position in the lists, or ``None`` if no entry is that old or
            the other bunch has left none that old.
        """
        last = self.newest_at_or_before(cell, owner=owner)
        if last is None:
            return None
        passed_last = self.is_counter_rotating_entry(last)
        best: int | None = None
        for index in range(len(self.cells) - 1, -1, -1):
            if owner is not None and (
                index >= len(self.owners) or self.owners[index] != owner
            ):
                continue
            if self.is_counter_rotating_entry(index) == passed_last:
                continue
            stamp = self.cells[index]
            if stamp <= cell and (best is None or stamp > self.cells[best]):
                best = index
        return best


class StationPhaseLoop:
    """
    A beam phase loop attached to one cavity feedback, which clocks it.

    Parameters
    ----------
    feedback
        The cavity feedback that clocks this loop; its ``phase_loop``
        attribute is set to this loop, and it writes its parent station's
        ``phi_rf_loop`` from this loop's output. A feedback carries at
        most one. Attaching here rather than to the station is what makes
        a loop nothing can run unrepresentable: the clock and the
        actuator come from the same object.
    reference_phase
        Centroid RF phase the loop regulates to [rad], e.g. the launch
        phase of the matched bunch; may be set later through the attribute
        of the same name.
    gain
        RF phase offset per radian of measured error [1]; ``0`` records
        without acting.  Not what acts where ``gain_schedule`` is given.
    gain_schedule
        A :class:`GainSchedule` to read the gain off the cell clock
        instead, for a machine whose optimum moves along the cycle -- on
        a fast ramp the synchrotron tune does, and with it the gain that
        damps.  ``None`` (the default) holds ``gain`` for the whole run.
    n_delay
        Latency in controller samples: on a sample the output is built
        from the newest measurement of this loop's feedback at least this
        many samples old, whichever bunch left it (a record shared with
        other loops contributes only their integral). ``0`` acts from the
        first sample after the passage's cell: never at that cell itself,
        whose offset is the one the measured bunch is kicked with.
    offset_programme
        A precomputed RF phase programme [rad] on the feedback's cell
        clock, added to the loop's own output on every controller sample
        and held with it; see :attr:`offset_programme`. ``None`` (the
        default) is none, and changes nothing.
    integral_gain
        RF phase offset added to the loop's integral per radian of error
        per measured passage [1]; ``0`` (the default) has no integral
        term and changes nothing. See :attr:`integral`. Not what acts
        where ``integral_gain_schedule`` is given.
    integral_gain_schedule
        A :class:`GainSchedule` to read the integral gain off the cell
        clock instead, at each passage's cell -- e.g. to hold its time
        constant at a fixed number of synchrotron periods while the tune
        moves along a ramp. ``None`` (the default) holds
        ``integral_gain``.
    per_direction
        ``True`` builds every sample's output from the newest old-enough
        measurement of the bunch that passes next, and needs one bunch
        per direction passing in turn. ``False`` (the default) is the
        beam-blind rule above.
    record
        Record to append to; a fresh one of its own if ``None``.
    name
        Loop name, for messages.

    Raises
    ------
    ValueError
        If ``n_delay`` is negative, the feedback already carries a loop,
        or the programme has an imaginary part.
    NotImplementedError
        If the feedback sits on a ``MultiHarmonicRFStation``. The station
        has one scalar ``phi_rf_loop``, which the feedback tracked last
        would write after the feedbacks of the other harmonics have
        formed their corrections in the previous frame; attaching a
        feedback that already carries a loop to such a station is refused
        for the same reason.
    """

    def __init__(
        self,
        *,
        feedback: IQCavityFeedbackBase,
        reference_phase: float,
        gain: float,
        gain_schedule: GainSchedule | None = None,
        n_delay: int = 1,
        offset_programme: FeedforwardTable | None = None,
        integral_gain: float = 0.0,
        integral_gain_schedule: GainSchedule | None = None,
        per_direction: bool = False,
        record: StationPhaseLoopRecord | None = None,
        name: str | None = None,
    ) -> None:
        if n_delay < 0:
            raise ValueError(f"n_delay={n_delay} must be >= 0")
        if getattr(feedback, "phase_loop", None) is not None:
            raise ValueError(
                f"{feedback} already carries a phase loop; it clocks one"
            )
        self._refuse_multi_harmonic_station(feedback)
        self._feedback = feedback
        #: Centroid RF phase the loop regulates to [rad].
        self.reference_phase = float(reference_phase)
        self._gain = float(gain)
        self._gain_schedule = gain_schedule
        self._integral_gain = float(integral_gain)
        self._integral_gain_schedule = integral_gain_schedule
        self._n_delay = int(n_delay)
        #: Build each output from the next bunch's own measurement.
        self.per_direction = bool(per_direction)
        self._record = StationPhaseLoopRecord() if record is None else record
        self.name = name
        self._offset_programme: FeedforwardTable | None = None
        self.offset_programme = offset_programme
        feedback.phase_loop = self

    @staticmethod
    def _refuse_multi_harmonic_station(feedback: IQCavityFeedbackBase) -> None:
        """
        Refuse a feedback that sits on a multi-harmonic station.

        Parameters
        ----------
        feedback
            The cavity feedback the loop is about to attach to.

        Raises
        ------
        NotImplementedError
            If the feedback's parent station is a
            ``MultiHarmonicRFStation``.
        """
        from blond.physics.rf_station import (  # no cyclic import
            MultiHarmonicRFStation,
        )

        station = getattr(feedback, "parent_rf_station", None)
        if isinstance(station, MultiHarmonicRFStation):
            raise NotImplementedError(
                "A StationPhaseLoop is not supported on a "
                "MultiHarmonicRFStation: the station has one scalar "
                "phi_rf_loop, so the feedbacks of the harmonics tracked "
                "before the loop's own would be reconstructed in the "
                "wrong frame, and with several loops the last one "
                "tracked would win. Use a SingleHarmonicRFStation."
            )

    @property
    def feedback(self) -> IQCavityFeedbackBase:
        """
        The cavity feedback that clocks this loop.

        Returns
        -------
        feedback
            The feedback this loop is attached to.
        """
        return self._feedback

    @property
    def station(self) -> RFStationBaseClass:
        """
        The RF station this loop regulates.

        Returns
        -------
        station
            Parent station of :attr:`feedback`, whose ``phi_rf_loop`` that
            feedback writes from this loop's output.
        """
        return self._feedback.parent_rf_station

    @property
    def gain(self) -> float:
        """
        RF phase offset per radian of measured error [1].

        Returns
        -------
        gain
            The constant loop gain.  With a :attr:`gain_schedule` this is
            not what acts -- :meth:`gain_at` is.
        """
        return self._gain

    @property
    def gain_schedule(self) -> GainSchedule | None:
        """
        The gain table this loop reads, if it has one.

        Returns
        -------
        schedule
            The schedule, or ``None`` for a constant gain.
        """
        return self._gain_schedule

    def gain_at(self, cell: int) -> float:
        """
        The gain in force at a cell [1].

        Parameters
        ----------
        cell
            Cell clock value of the feedback that clocks this loop.

        Returns
        -------
        gain
            The schedule's entry for that cell, or the constant
            :attr:`gain` without a schedule.
        """
        if self._gain_schedule is None:
            return self._gain
        return self._gain_schedule.gain_at(cell)

    @property
    def integral_gain(self) -> float:
        """
        Integral added per radian of error per measured passage [1].

        Returns
        -------
        integral_gain
            The constant integral gain; ``0`` is no integral term. With an
            :attr:`integral_gain_schedule` this is not what acts --
            :meth:`integral_gain_at` is.
        """
        return self._integral_gain

    @property
    def integral_gain_schedule(self) -> GainSchedule | None:
        """
        The integral gain table this loop reads, if it has one.

        Returns
        -------
        schedule
            The schedule, or ``None`` for a constant integral gain.
        """
        return self._integral_gain_schedule

    def integral_gain_at(self, cell: int) -> float:
        """
        The integral gain in force at a cell [1].

        Parameters
        ----------
        cell
            Cell clock value of the feedback that clocks this loop.

        Returns
        -------
        integral_gain
            The schedule's entry for that cell, or the constant
            :attr:`integral_gain` without a schedule.
        """
        if self._integral_gain_schedule is None:
            return self._integral_gain
        return self._integral_gain_schedule.gain_at(cell)

    @property
    def integral(self) -> float:
        """
        The loop's integral term after the newest passage [rad].

        The proportional output ``-gain * error`` damps the synchrotron
        oscillation because its kick lands about a quarter period late,
        but on a *static* error it is positive feedback: a static RF phase
        offset moves the bunch's fixed point by minus itself, so the loop
        holds the bunch ``1 / (1 - gain)`` times as far off its reference.
        The integral -- each passage's error times the integral gain in
        force at its cell, summed -- enters the output with the opposite
        sign, ``+integral``, and drives that static error to zero.  It
        sums every passage alike, whichever bunch it was and however long
        the gap before it, so a slow enough integral averages the
        synchrotron oscillation away; faster than about a synchrotron
        period it fights the oscillation instead.  Like the proportional
        term it acts through the entry at least :attr:`n_delay` samples
        old.

        Returns
        -------
        integral
            The newest entry of the record's
            :attr:`StationPhaseLoopRecord.integrals`, ``0`` before any.
        """
        integrals = self._record.integrals
        return integrals[-1] if integrals else 0.0

    @property
    def offset_programme(self) -> FeedforwardTable | None:
        """
        The feedforward half of the station's RF phase offset [rad].

        The loop's output is feedback: ``-gain`` times what it measured.
        This is the other half, a table computed elsewhere -- by a model,
        or by a learner looking at the previous shot -- and only
        *received* here: read on the same controller samples, on the same
        cell clock, and held the same way, the two simply add. With a gain
        of zero the loop records and the programme alone acts, which is a
        phase feedforward with the measurement its author needs thrown in.
        Like the loop's own output it moves the RF *reference*; the bunch
        is kicked with the field, which the generator loop settles on it.

        A :class:`~blond.physics.feedbacks.feedforward_table.FeedforwardTable`
        holds complex values; a phase is its real part, and a table with
        an imaginary part is refused rather than silently halved.

        Returns
        -------
        offset_programme
            The programme, or ``None`` for none.
        """
        return self._offset_programme

    @offset_programme.setter
    def offset_programme(self, programme: FeedforwardTable | None) -> None:
        if programme is not None and np.any(programme.values.imag != 0.0):
            raise ValueError(
                "an RF phase programme is real [rad]; the table handed to "
                f"{self.name or 'the phase loop'} has an imaginary part"
            )
        self._offset_programme = programme

    @property
    def n_delay(self) -> int:
        """
        Latency of the loop in controller samples.

        Returns
        -------
        n_delay
            Minimum age, in samples, of the measurement an output is built
            from.
        """
        return self._n_delay

    @property
    def record(self) -> StationPhaseLoopRecord:
        """
        The record of this station's measurements and applied offsets.

        Returns
        -------
        record
            The record this loop appends to.
        """
        return self._record

    def measure(
        self,
        phase: float,
        *,
        time: float,
        cell: int,
        applied: float,
        counter_rotating: bool = False,
    ) -> float:
        """
        Record one passage: its centroid phase error and the offset it saw.

        Called by the station's cavity feedback once per passage, after it
        has fixed the offset that passage is kicked with.

        Parameters
        ----------
        phase
            Centroid RF phase of the passing bunch [rad].
        time
            The bunch's reference time at the passage [s].
        cell
            Coarse-grid cell of the passage on the feedback's cell clock.
        applied
            ``phi_rf_loop`` in force at the passage's kick [rad].
        counter_rotating
            Whether the passing bunch is the counter-rotating one. Only a
            :attr:`per_direction` loop reads it.

        Returns
        -------
        error
            The wrapped centroid phase error [rad].

        Raises
        ------
        NotImplementedError
            With :attr:`per_direction`, if this loop's previous passage
            had the same direction. The passage is then not recorded.
        """
        if self.per_direction:
            self._refuse_repeated_direction(bool(counter_rotating))
        error = wrap_phase(phase - self.reference_phase)
        record = self._record
        record.times.append(float(time))
        record.cells.append(int(cell))
        record.errors.append(error)
        record.corrections.append(float(applied))
        record.integrals.append(
            self.integral + self.integral_gain_at(cell) * error
        )
        record.owners.append(id(self))
        record.counter_rotating.append(bool(counter_rotating))
        return error

    def _refuse_repeated_direction(self, counter_rotating: bool) -> None:
        """
        Refuse a passage of the direction this loop measured last.

        The :attr:`per_direction` rule takes the bunch that passes next to
        be of the other direction than the last one. Two passages of one
        direction in a row break that: the output would be built from the
        wrong measurement.

        Parameters
        ----------
        counter_rotating
            Direction of the passage about to be recorded.

        Raises
        ------
        NotImplementedError
            If this loop's previous passage had the same direction.
        """
        record = self._record
        owner = id(self)
        # The loop's own previous passage: a shared record also holds the
        # passages of the other stations' loops.
        for index in range(len(record.owners) - 1, -1, -1):
            if record.owners[index] != owner:
                continue
            if record.is_counter_rotating_entry(index) != counter_rotating:
                return
            direction = (
                "counter-rotating" if counter_rotating else "co-rotating"
            )
            raise NotImplementedError(
                f"The per_direction rule of {self.name or 'the phase loop'} "
                "needs one bunch per direction passing in turn, but two "
                f"passages in a row were {direction}: a bunch train, a "
                "single bunch, or a bunch that was not measured because it "
                "left the profile window. Use per_direction=False."
            )

    def offsets_for_n_coarse_cells(
        self,
        first_cell: int,
        n_cells: int,
        *,
        controller_update_interval: int,
        carried: float,
    ) -> NumpyArray:
        """
        The loop's output over a run of coarse cells, held between samples.

        Parameters
        ----------
        first_cell
            Cell clock value of the first cell of the run.
        n_cells
            Coarse grid cells in the run.
        controller_update_interval
            Cells per controller sample; a cell is a sample when its cell
            clock value is a multiple of it.
        carried
            Offset in force before the run [rad], held until the first
            sample.

        Returns
        -------
        offsets
            One offset per cell [rad]: on a sample cell
            ``-gain_at(cell)`` times the error of the newest measurement
            at least ``n_delay`` samples old (``0`` if there is none; with
            :attr:`per_direction` the newest such one of the bunch that passes
            next),
            plus the :attr:`integral` after that same measurement for a
            loop with an integral term, plus the :attr:`offset_programme`
            at that cell, otherwise the previous cell's.  The gain is read
            per sample and not once per call, so a run spanning a step of
            the schedule -- a backfill span reconstructed after the step
            fell due included -- carries the entry each cell is covered by.
        """
        offsets = np.empty(n_cells)
        value = float(carried)
        record = self._record
        schedule = self._gain_schedule
        programme = self._offset_programme
        gain = self._gain
        integrating = (
            self._integral_gain != 0.0
            or self._integral_gain_schedule is not None
        )
        # A measurement never acts at its own cell, whatever the latency:
        # the feedback reads the offset at the bunch's cell for that very
        # bunch's kick, and a passage cannot be kicked with its own
        # measurement. With ``n_delay = 0`` it acts from the next sample.
        delay_cells = max(self._n_delay * controller_update_interval, 1)
        for local in range(n_cells):
            cell = first_cell + local
            if cell % controller_update_interval == 0:
                select = (
                    record.newest_entry_of_next_bunch
                    if self.per_direction
                    else record.newest_at_or_before
                )
                index = select(cell - delay_cells, owner=id(self))
                used = record.errors[index] if index is not None else 0.0
                if schedule is not None:
                    gain = schedule.gain_at(cell)
                value = -gain * used
                if integrating and index is not None:
                    value += record.integrals[index]
                if programme is not None:
                    value += programme.value_at(cell).real
            offsets[local] = value
        return offsets
