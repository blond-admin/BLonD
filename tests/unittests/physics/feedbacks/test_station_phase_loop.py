# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""
Unit tests of the clocked, station-attached beam phase loop.

The tracked physics -- a phase step leaving the beam-induced field in
place, walking the design-locked drive off, and the loop damping a launch
error -- lives in
``tests/unittests/physics/feedbacks/accelerators/mucol/test_pi_feedback_full_tracking.py``.
"""

import unittest
from unittest.mock import Mock

import numpy as np

from blond import (
    MultiHarmonicRFStation,
    SingleHarmonicRFStation,
    StaticProfile,
)
from blond.physics.feedbacks.cavity_feedback import IQCavityFeedbackCoarseGrid
from blond.physics.feedbacks.feedforward_table import FeedforwardTable
from blond.physics.feedbacks.station_phase_loop import (
    GainSchedule,
    StationPhaseLoop,
    StationPhaseLoopRecord,
    wrap_phase,
)
from blond.testing.backend_testing import BLonDTestCase


class TestPhiRfLoopEntersTheStationPhase(BLonDTestCase):
    """``phi_rf_loop`` is the third term of the station's actual RF phase."""

    def _station(self):
        return SingleHarmonicRFStation(voltage=1.0e6, phi_rf=0.3, harmonic=100)

    def test_default_is_zero_and_bit_neutral(self):
        """A station without a loop reads exactly design plus kick clock."""
        station = self._station()
        self.assertEqual(station.phi_rf_loop, 0.0)
        self.assertEqual(
            station.phi_rf, station.phi_rf_design + station.delta_phi_rf
        )

    def test_the_station_does_not_carry_the_loop(self):
        """The loop hangs off the cavity feedback that clocks it.

        The station holds only the offset the feedback writes; nothing
        reaches back from the station to the loop.
        """
        self.assertFalse(hasattr(self._station(), "phase_loop"))

    def test_offset_adds_to_the_actual_phase(self):
        """The loop's offset moves ``phi_rf``, not the design phase."""
        station = self._station()
        station.phi_rf_loop = 0.1
        self.assertAlmostEqual(station.phi_rf, 0.4, places=15)
        self.assertEqual(station.phi_rf_design, 0.3)


class TestStationPhaseLoop(BLonDTestCase):
    """The loop attaches to a station, records passages, samples in cells."""

    REFERENCE = 0.5
    INTERVAL = 4

    def _feedback(self, station=None):
        """A stand-in for the cavity feedback the loop attaches to.

        The loop is attached to, and clocked by, one cavity feedback, and
        never touches the feedback itself.  These tests exercise its own
        sample-and-hold arithmetic, so a stand-in carrying a free
        ``phase_loop`` slot and a parent station is enough.
        """
        return Mock(phase_loop=None, parent_rf_station=station)

    def _loop(self, gain=0.2, n_delay=1, record=None):
        feedback = self._feedback()
        loop = StationPhaseLoop(
            feedback=feedback,
            reference_phase=self.REFERENCE,
            gain=gain,
            n_delay=n_delay,
            record=record,
        )
        return loop, feedback

    def _offsets(self, loop, first_cell, n_cells, carried=0.0):
        return loop.offsets_for_n_coarse_cells(
            first_cell,
            n_cells,
            controller_update_interval=self.INTERVAL,
            carried=carried,
        )

    def test_attaches_to_its_feedback_once(self):
        loop, feedback = self._loop()
        self.assertIs(feedback.phase_loop, loop)
        self.assertIs(loop.feedback, feedback)
        with self.assertRaises(ValueError):
            StationPhaseLoop(feedback=feedback, reference_phase=0.0, gain=0.1)

    def test_the_station_is_the_feedbacks_own(self):
        """A loop regulates the station its own feedback drives.

        Attaching to the feedback makes a loop on a station that has none
        unrepresentable, rather than an error to raise: there is nothing
        to attach it to.
        """
        station = SingleHarmonicRFStation(
            voltage=1.0e6, phi_rf=0.0, harmonic=100
        )
        feedback = self._feedback(station=station)
        loop = StationPhaseLoop(
            feedback=feedback, reference_phase=self.REFERENCE, gain=0.2
        )
        self.assertIs(loop.station, station)

    def test_negative_latency_is_refused(self):
        with self.assertRaises(ValueError):
            self._loop(n_delay=-1)

    def test_measure_records_the_passage(self):
        loop, _ = self._loop()
        error = loop.measure(
            self.REFERENCE + 0.1, time=1.0e-6, cell=7, applied=-0.02
        )
        self.assertAlmostEqual(error, 0.1, places=12)
        self.assertEqual(loop.record.times, [1.0e-6])
        self.assertEqual(loop.record.cells, [7])
        self.assertAlmostEqual(loop.record.errors[0], 0.1, places=12)
        self.assertEqual(loop.record.corrections, [-0.02])

    def test_error_is_wrapped_into_the_principal_range(self):
        loop, _ = self._loop()
        loop.measure(
            self.REFERENCE + 2.0 * np.pi + 0.1, time=0.0, cell=0, applied=0.0
        )
        self.assertAlmostEqual(loop.record.errors[0], 0.1, places=9)
        self.assertAlmostEqual(
            wrap_phase(np.pi + 0.1), -np.pi + 0.1, places=12
        )

    def test_output_steps_on_samples_and_holds_between(self):
        """Cells 0..11 at interval 4: samples at 0, 4, 8; held elsewhere."""
        loop, _ = self._loop(gain=0.5, n_delay=1)
        loop.measure(self.REFERENCE + 0.2, time=0.0, cell=1, applied=0.0)
        offsets = self._offsets(loop, 0, 12, carried=0.3)
        # Sample 0: nothing at least 4 cells old -> 0.  Cells 1-3 hold it.
        # Sample 4: the measurement at cell 1 is 3 cells old -> not yet.
        # Sample 8: 7 cells old -> -0.5 * 0.2.
        np.testing.assert_allclose(offsets, [0.0] * 8 + [-0.1] * 4, atol=1e-15)
        # The carried value holds only until the first sample.
        offsets = self._offsets(loop, 1, 3, carried=0.3)
        np.testing.assert_allclose(offsets, [0.3, 0.3, 0.3])

    def test_latency_counts_controller_samples(self):
        loop, _ = self._loop(gain=1.0, n_delay=2)
        loop.measure(self.REFERENCE + 0.1, time=0.0, cell=0, applied=0.0)
        loop.measure(self.REFERENCE - 0.3, time=1.0, cell=6, applied=0.0)
        # Delay 2 samples = 8 cells: at cell 8 the first measurement (age
        # 8) qualifies, the second (age 2) does not; at cell 16 the second.
        offsets = self._offsets(loop, 0, 20)
        np.testing.assert_allclose(offsets[:8], 0.0)
        np.testing.assert_allclose(offsets[8:16], -0.1)
        np.testing.assert_allclose(offsets[16:], 0.3)

    def test_zero_latency_acts_from_the_next_sample(self):
        loop, _ = self._loop(gain=0.5, n_delay=0)
        loop.measure(self.REFERENCE + 0.2, time=0.0, cell=2, applied=0.0)
        offsets = self._offsets(loop, 0, 8)
        np.testing.assert_allclose(offsets, [0.0] * 4 + [-0.1] * 4)

    def test_zero_latency_never_acts_at_its_own_cell(self):
        """A passage stamped on a sample cell acts from the next sample.

        The feedback reads the offset at the bunch's own cell for that
        bunch's kick. If the passage's own measurement were used there,
        the bunch would be kicked with its own measurement -- zero time
        from pickup to cavity. Whether that happened depended only on
        whether the bunch's cell fell on a controller sample.
        """
        loop, _ = self._loop(gain=0.5, n_delay=0)
        loop.measure(self.REFERENCE + 0.2, time=0.0, cell=4, applied=0.0)
        offsets = self._offsets(loop, 0, 12)
        np.testing.assert_allclose(offsets, [0.0] * 8 + [-0.1] * 4)

    def test_any_bunch_is_a_passage(self):
        """Beam-blind: the record is the station's, whoever passed."""
        loop, _ = self._loop(gain=1.0, n_delay=0)
        loop.measure(self.REFERENCE + 0.1, time=0.0, cell=0, applied=0.0)
        loop.measure(self.REFERENCE + 0.2, time=0.5, cell=2, applied=0.0)
        self.assertEqual(len(loop.record.errors), 2)
        offsets = self._offsets(loop, 0, 8)
        # At sample 4 the newest entry is the second passage.
        np.testing.assert_allclose(offsets[4:], -0.2)

    def test_record_arrays_are_time_ordered(self):
        record = StationPhaseLoopRecord()
        loop, _ = self._loop(record=record)
        self.assertIs(loop.record, record)
        for error, time, cell in ((0.1, 0.0, 0), (0.3, 2.0, 8), (0.2, 1.0, 4)):
            loop.measure(
                self.REFERENCE + error, time=time, cell=cell, applied=-error
            )
        times, errors, corrections = record.as_arrays()
        np.testing.assert_allclose(times, [0.0, 1.0, 2.0])
        np.testing.assert_allclose(errors, [0.1, 0.2, 0.3])
        np.testing.assert_allclose(corrections, [-0.1, -0.2, -0.3])
        self.assertEqual(record.newest_at_or_before(5), 2)
        self.assertEqual(record.newest_at_or_before(8), 1)
        self.assertIsNone(record.newest_at_or_before(-1))

    def test_a_shared_record_keeps_each_loops_delay_on_its_own_clock(self):
        """Loops sharing a record act on their own feedback's passages.

        Each feedback stamps its passages on its own cell clock, which
        starts at 0 for every feedback, so the same-turn passages of two
        stations carry nearly equal stamps although they are a section
        transit apart. Selecting "the newest entry at least ``n_delay``
        samples old" across both clocks made loop A act on loop B's later
        measurement and never on its own.
        """
        record = StationPhaseLoopRecord()
        loop_a, _ = self._loop(n_delay=3, record=record)
        loop_b, _ = self._loop(n_delay=3, record=record)
        loop_a.measure(self.REFERENCE + 0.1, time=0.0, cell=100, applied=0.0)
        loop_b.measure(self.REFERENCE + 0.2, time=0.5, cell=100, applied=0.0)

        offsets_a = loop_a.offsets_for_n_coarse_cells(
            100, 16, controller_update_interval=1, carried=0.0
        )
        offsets_b = loop_b.offsets_for_n_coarse_cells(
            100, 16, controller_update_interval=1, carried=0.0
        )
        np.testing.assert_allclose(offsets_a[:3], 0.0)
        np.testing.assert_allclose(offsets_a[3:], -0.2 * 0.1)
        np.testing.assert_allclose(offsets_b[3:], -0.2 * 0.2)
        # The log stays shared: both passages, interleaved by time.
        _, errors, _ = record.as_arrays()
        np.testing.assert_allclose(errors, [0.1, 0.2])


class TestPerDirection(BLonDTestCase):
    """The optional rule that corrects each bunch with its own measurement.

    Two counter-rotating bunches pass a station in turn. The beam-blind
    loop kicks each with the other's error; a ``per_direction`` loop builds
    its output from the newest measurement of the bunch that passes next.
    """

    REFERENCE = 0.5
    INTERVAL = 4

    def _loop(self, n_delay=0, **options):
        return StationPhaseLoop(
            feedback=Mock(phase_loop=None, parent_rf_station=None),
            reference_phase=self.REFERENCE,
            gain=1.0,
            n_delay=n_delay,
            **options,
        )

    def _offsets(self, loop, n_cells):
        return loop.offsets_for_n_coarse_cells(
            0, n_cells, controller_update_interval=self.INTERVAL, carried=0.0
        )

    def _two_bunches(self, loop):
        """Co-rotating at cells 0 and 16, counter-rotating at cell 8."""
        for error, cell, counter in (
            (0.1, 0, False),
            (0.2, 8, True),
            (0.3, 16, False),
        ):
            loop.measure(
                self.REFERENCE + error,
                time=float(cell),
                cell=cell,
                applied=0.0,
                counter_rotating=counter,
            )

    def test_it_is_off_by_default(self):
        loop = self._loop()
        self.assertFalse(loop.per_direction)
        self._two_bunches(loop)
        # Beam-blind: every sample takes the newest measurement.
        np.testing.assert_allclose(
            self._offsets(loop, 24),
            [0.0] * 4 + [-0.1] * 8 + [-0.2] * 8 + [-0.3] * 4,
        )

    def test_the_passage_records_which_bunch_it_was(self):
        loop = self._loop()
        self._two_bunches(loop)
        self.assertEqual(loop.record.counter_rotating, [False, True, False])

    def test_each_bunch_is_corrected_with_its_own_measurement(self):
        loop = self._loop(per_direction=True)
        self._two_bunches(loop)
        offsets = self._offsets(loop, 24)
        # Until both bunches have passed nothing is known about the one
        # that passes next.
        np.testing.assert_allclose(offsets[:12], 0.0)
        # After the counter-rotating bunch (cell 8) the co-rotating one
        # is next: its own error of cell 0.
        np.testing.assert_allclose(offsets[12:20], -0.1)
        # After the co-rotating bunch (cell 16) the counter-rotating one
        # is next: its own error of cell 8, not the newer 0.3.
        np.testing.assert_allclose(offsets[20:], -0.2)

    def test_the_latency_delays_the_step_to_the_next_bunch(self):
        loop = self._loop(n_delay=2, per_direction=True)
        self._two_bunches(loop)
        offsets = self._offsets(loop, 28)
        # Two samples of four cells: the passage of cell 8 is acted on
        # from cell 16, the one of cell 16 from cell 24.
        np.testing.assert_allclose(offsets[:16], 0.0)
        np.testing.assert_allclose(offsets[16:24], -0.1)
        np.testing.assert_allclose(offsets[24:], -0.2)

    def _pass(self, loop, cell, counter_rotating):
        loop.measure(
            self.REFERENCE + 0.1,
            time=float(cell),
            cell=cell,
            applied=0.0,
            counter_rotating=counter_rotating,
        )

    def test_two_passages_of_one_direction_in_a_row_are_refused(self):
        """The rule takes the other direction to pass next.

        After two passages of one direction it would build the output
        from the wrong measurement, so the second one is refused, and it
        is not recorded.
        """
        loop = self._loop(per_direction=True)
        self._two_bunches(loop)
        with self.assertRaisesRegex(
            NotImplementedError, "one bunch per direction"
        ):
            self._pass(loop, cell=24, counter_rotating=False)
        self.assertEqual(loop.record.counter_rotating, [False, True, False])
        # The other direction is still accepted afterwards.
        self._pass(loop, cell=24, counter_rotating=True)
        self.assertEqual(len(loop.record.cells), 4)

    def test_a_single_bunch_is_refused_at_its_second_passage(self):
        loop = self._loop(per_direction=True)
        self._pass(loop, cell=0, counter_rotating=False)
        with self.assertRaises(NotImplementedError):
            self._pass(loop, cell=8, counter_rotating=False)

    def test_the_beam_blind_loop_takes_passages_in_any_order(self):
        loop = self._loop()
        for cell in (0, 8, 16):
            self._pass(loop, cell=cell, counter_rotating=False)
        self.assertEqual(loop.record.counter_rotating, [False] * 3)
        np.testing.assert_allclose(
            self._offsets(loop, 24), [0.0] * 4 + [-0.1] * 20
        )

    def test_only_the_loops_own_passages_are_compared(self):
        """Loops sharing a record each see their own two bunches in turn.

        The same bunch passes station A and then station B, so entries of
        one direction lie next to each other in a shared record.
        """
        record = StationPhaseLoopRecord()
        loop_a = self._loop(per_direction=True, record=record)
        loop_b = self._loop(per_direction=True, record=record)
        for counter_rotating in (False, True, False):
            self._pass(loop_a, cell=0, counter_rotating=counter_rotating)
            self._pass(loop_b, cell=0, counter_rotating=counter_rotating)
        self.assertEqual(
            record.counter_rotating,
            [False, False, True, True, False, False],
        )
        # Loop B's last passage was co-rotating, like loop A's.
        with self.assertRaises(NotImplementedError):
            self._pass(loop_b, cell=8, counter_rotating=False)

    def test_it_can_be_switched_on_later(self):
        loop = self._loop()
        self._two_bunches(loop)
        loop.per_direction = True
        np.testing.assert_allclose(self._offsets(loop, 24)[20:], -0.2)


class TestGainSchedule(BLonDTestCase):
    """A piecewise-constant gain table read on the cell clock."""

    def _schedule(self, **changes):
        fields = dict(gains=(0.2, 0.5, 0.9), cells_per_entry=8)
        fields.update(changes)
        return GainSchedule(**fields)

    def test_each_entry_spans_its_own_run_of_cells(self):
        schedule = self._schedule()
        self.assertEqual(schedule.gain_at(0), 0.2)
        self.assertEqual(schedule.gain_at(7), 0.2)
        self.assertEqual(schedule.gain_at(8), 0.5)
        self.assertEqual(schedule.gain_at(15), 0.5)
        self.assertEqual(schedule.gain_at(16), 0.9)

    def test_it_holds_its_ends(self):
        """Before the table the first entry, past it the last.

        A hardware function generator stops advancing at the end of its
        table rather than wrapping or dropping to zero.
        """
        schedule = self._schedule(first_cell=8)
        self.assertEqual(schedule.gain_at(0), 0.2)
        self.assertEqual(schedule.gain_at(8), 0.2)
        self.assertEqual(schedule.gain_at(10_000), 0.9)

    def test_it_starts_where_it_is_told(self):
        schedule = self._schedule(first_cell=100)
        self.assertEqual(schedule.gain_at(99), 0.2)
        self.assertEqual(schedule.gain_at(108), 0.5)

    def test_an_empty_or_unspanned_table_is_refused(self):
        with self.assertRaises(ValueError):
            self._schedule(gains=())
        with self.assertRaises(ValueError):
            self._schedule(cells_per_entry=0)

    def test_it_is_built_from_a_sequence_of_any_kind(self):
        schedule = GainSchedule(gains=np.array([0.1, 0.4]), cells_per_entry=2)
        self.assertEqual(schedule.gains, (0.1, 0.4))
        self.assertEqual(schedule.n_entries, 2)


class TestScheduledGain(BLonDTestCase):
    """With a schedule the loop's gain is read per cell, not per passage."""

    REFERENCE = 0.5
    INTERVAL = 4

    def _loop(self, schedule, gain=0.2):
        return StationPhaseLoop(
            feedback=Mock(phase_loop=None, parent_rf_station=None),
            reference_phase=self.REFERENCE,
            gain=gain,
            n_delay=0,
            gain_schedule=schedule,
        )

    def _offsets(self, loop, first_cell, n_cells):
        return loop.offsets_for_n_coarse_cells(
            first_cell,
            n_cells,
            controller_update_interval=self.INTERVAL,
            carried=0.0,
        )

    def test_the_schedule_overrides_the_constant_gain(self):
        schedule = GainSchedule(gains=(0.5, 1.0), cells_per_entry=8)
        loop = self._loop(schedule, gain=0.2)
        # Just before the run: a passage acts from the next sample.
        loop.measure(self.REFERENCE + 0.2, time=0.0, cell=-1, applied=0.0)
        np.testing.assert_allclose(
            self._offsets(loop, 0, 16), [-0.1] * 8 + [-0.2] * 8
        )

    def test_one_span_steps_the_gain_cell_by_cell(self):
        """The whole grid is walked, so a backfill cell keeps its own gain.

        A passage reconstructs the cells elapsed since the station's
        previous one.  Reading the gain once per passage would apply the
        newest table entry to all of them; reading it per cell gives each
        the entry that genuinely covered it.
        """
        schedule = GainSchedule(gains=(0.0, 0.5, 1.0), cells_per_entry=4)
        loop = self._loop(schedule)
        loop.measure(self.REFERENCE + 0.4, time=0.0, cell=0, applied=0.0)
        np.testing.assert_allclose(
            self._offsets(loop, 0, 12), [0.0] * 4 + [-0.2] * 4 + [-0.4] * 4
        )

    def test_gain_at_reports_what_acts(self):
        schedule = GainSchedule(gains=(0.3, 0.7), cells_per_entry=5)
        loop = self._loop(schedule, gain=0.2)
        self.assertEqual(loop.gain, 0.2)
        self.assertEqual(loop.gain_at(0), 0.3)
        self.assertEqual(loop.gain_at(5), 0.7)
        self.assertIs(loop.gain_schedule, schedule)

    def test_without_a_schedule_the_constant_gain_acts(self):
        loop = StationPhaseLoop(
            feedback=Mock(phase_loop=None, parent_rf_station=None),
            reference_phase=self.REFERENCE,
            gain=0.25,
            n_delay=0,
        )
        self.assertIsNone(loop.gain_schedule)
        self.assertEqual(loop.gain_at(1_000), 0.25)
        # Just before the run: a passage acts from the next sample.
        loop.measure(self.REFERENCE + 0.4, time=0.0, cell=-1, applied=0.0)
        np.testing.assert_allclose(self._offsets(loop, 0, 8), [-0.1] * 8)


class TestOffsetProgramme(BLonDTestCase):
    """A precomputed RF phase programme, added to whatever the loop says.

    The loop is feedback: its output is built from what it measured. The
    programme is feedforward: a table on the feedback's cell clock,
    computed elsewhere, read on the same controller samples and held the
    same way. With a gain of zero the loop records and the programme alone
    acts, which is a phase feedforward with the measurement a learner
    needs thrown in.
    """

    INTERVAL = 4

    def _loop(self, gain, programme):
        return StationPhaseLoop(
            feedback=Mock(phase_loop=None),
            reference_phase=0.5,
            gain=gain,
            n_delay=0,
            offset_programme=programme,
        )

    def _offsets(self, loop, first_cell=0, n_cells=16, carried=0.0):
        return loop.offsets_for_n_coarse_cells(
            first_cell,
            n_cells,
            controller_update_interval=self.INTERVAL,
            carried=carried,
        )

    def _programme(self):
        return FeedforwardTable(
            values=[0.01, -0.02, 0.03], cells_per_entry=self.INTERVAL
        )

    def test_it_is_off_by_default(self):
        loop = self._loop(0.2, None)
        self.assertIsNone(loop.offset_programme)
        np.testing.assert_array_equal(self._offsets(loop), np.zeros(16))

    def test_alone_it_is_the_output_sample_by_sample(self):
        loop = self._loop(0.0, self._programme())
        np.testing.assert_array_equal(
            self._offsets(loop),
            np.repeat([0.01, -0.02, 0.03, 0.0], self.INTERVAL),
        )

    def test_it_is_read_on_samples_and_held_between(self):
        """A span starting off the clock carries until its first sample."""
        loop = self._loop(0.0, self._programme())
        offsets = self._offsets(loop, first_cell=2, n_cells=8, carried=0.7)
        np.testing.assert_array_equal(
            offsets, [0.7, 0.7, -0.02, -0.02, -0.02, -0.02, 0.03, 0.03]
        )

    def test_it_adds_to_the_loops_own_output(self):
        loop = self._loop(0.2, self._programme())
        loop.measure(0.5 + 0.1, time=0.0, cell=0, applied=0.0)
        fed = self._offsets(loop)
        unfed_loop = self._loop(0.2, None)
        unfed_loop.measure(0.5 + 0.1, time=0.0, cell=0, applied=0.0)
        np.testing.assert_allclose(
            fed - self._offsets(unfed_loop),
            np.repeat([0.01, -0.02, 0.03, 0.0], self.INTERVAL),
            atol=1e-16,
        )

    def test_it_can_be_attached_later(self):
        loop = self._loop(0.0, None)
        loop.offset_programme = self._programme()
        self.assertEqual(self._offsets(loop)[0], 0.01)

    def test_a_phase_is_real(self):
        with self.assertRaises(ValueError):
            self._loop(
                0.0, FeedforwardTable(values=[0.01 + 0.01j], cells_per_entry=4)
            )


class TestIntegral(BLonDTestCase):
    """The loop's integral term: the DC error the proportional one drags.

    A static RF phase offset moves the bunch's fixed point by minus itself,
    so a proportional loop ``-gain * error`` -- whose sign damps the
    oscillation, the kick landing a quarter period late -- is positive
    feedback on a static error: it holds the bunch ``1 / (1 - gain)``
    times as far off its reference.  The integral term adds the running
    sum of the measured errors with the opposite sign, which drives that
    static error to zero.
    """

    REFERENCE = 0.5
    INTERVAL = 4

    def _loop(self, *, gain=0.0, n_delay=0, **integral):
        return StationPhaseLoop(
            feedback=Mock(phase_loop=None, parent_rf_station=None),
            reference_phase=self.REFERENCE,
            gain=gain,
            n_delay=n_delay,
            **integral,
        )

    def _offsets(self, loop, first_cell, n_cells, carried=0.0):
        return loop.offsets_for_n_coarse_cells(
            first_cell,
            n_cells,
            controller_update_interval=self.INTERVAL,
            carried=carried,
        )

    def test_it_is_off_by_default(self):
        loop = self._loop(gain=0.5)
        self.assertEqual(loop.integral_gain, 0.0)
        self.assertIsNone(loop.integral_gain_schedule)
        # Just before the run: a passage acts from the next sample.
        loop.measure(self.REFERENCE + 0.2, time=0.0, cell=-1, applied=0.0)
        self.assertEqual(loop.integral, 0.0)
        np.testing.assert_allclose(self._offsets(loop, 0, 8), [-0.1] * 8)

    def test_each_passage_adds_its_error_times_the_integral_gain(self):
        loop = self._loop(integral_gain=0.25)
        loop.measure(self.REFERENCE + 0.2, time=0.0, cell=0, applied=0.0)
        loop.measure(self.REFERENCE - 0.1, time=1.0, cell=2, applied=0.0)
        np.testing.assert_allclose(loop.record.integrals, [0.05, 0.025])
        self.assertAlmostEqual(loop.integral, 0.025, places=15)

    def test_it_enters_with_the_opposite_sign_to_the_proportional_term(self):
        loop = self._loop(gain=0.5, integral_gain=0.25)
        loop.measure(self.REFERENCE + 0.2, time=0.0, cell=2, applied=0.0)
        # From sample 4: -0.5 * 0.2 + 0.25 * 0.2.
        np.testing.assert_allclose(
            self._offsets(loop, 0, 8), [0.0] * 4 + [-0.05] * 4, atol=1e-15
        )

    def test_it_obeys_the_latency(self):
        """The sum in force is the one after the measurement that acts."""
        loop = self._loop(integral_gain=1.0, n_delay=2)
        loop.measure(self.REFERENCE + 0.1, time=0.0, cell=0, applied=0.0)
        loop.measure(self.REFERENCE + 0.3, time=1.0, cell=6, applied=0.0)
        offsets = self._offsets(loop, 0, 20)
        np.testing.assert_allclose(offsets[:8], 0.0)
        np.testing.assert_allclose(offsets[8:16], 0.1)
        np.testing.assert_allclose(offsets[16:], 0.4)

    def test_a_schedule_is_read_at_the_passage(self):
        schedule = GainSchedule(gains=(0.5, 1.0), cells_per_entry=8)
        loop = self._loop(integral_gain=0.1, integral_gain_schedule=schedule)
        loop.measure(self.REFERENCE + 0.2, time=0.0, cell=3, applied=0.0)
        loop.measure(self.REFERENCE + 0.2, time=1.0, cell=9, applied=0.0)
        np.testing.assert_allclose(loop.record.integrals, [0.1, 0.3])
        self.assertEqual(loop.integral_gain_at(3), 0.5)
        self.assertEqual(loop.integral_gain_at(9), 1.0)

    def test_every_passage_leaves_its_sum_in_the_record(self):
        """The sum so far, one entry per passage, also when it stands still.

        The second passage has no error and must repeat the first sum; a
        loop without an integral gain records zeros, so that the lists of
        the record stay aligned.
        """
        errors = (0.2, 0.0, -0.1)
        for integral_gain, sums in (
            (0.25, [0.05, 0.05, 0.025]),
            (0.0, [0.0, 0.0, 0.0]),
        ):
            with self.subTest(integral_gain=integral_gain):
                loop = self._loop(gain=0.3, integral_gain=integral_gain)
                for cell, error in enumerate(errors):
                    loop.measure(
                        self.REFERENCE + error,
                        time=float(cell),
                        cell=cell,
                        applied=0.0,
                    )
                np.testing.assert_allclose(
                    loop.record.errors, errors, atol=1e-15
                )
                np.testing.assert_allclose(
                    loop.record.integrals, sums, atol=1e-15
                )

    def _settle(self, loop, static_error, n_passages=400):
        """Close the loop on a bunch that follows the RF phase.

        A static RF phase offset ``phi`` moves the fixed point by ``-phi``,
        so the bunch sits at ``reference + static_error - phi``.
        """
        applied = 0.0
        error = static_error
        for passage in range(n_passages):
            cell = passage * self.INTERVAL
            applied = self._offsets(loop, cell, 1, carried=applied)[0]
            error = loop.measure(
                self.REFERENCE + static_error - applied,
                time=float(passage),
                cell=cell,
                applied=applied,
            )
        return error

    def test_the_proportional_term_alone_drags_a_static_error(self):
        error = self._settle(self._loop(gain=0.3), static_error=0.1)
        self.assertAlmostEqual(error, 0.1 / (1.0 - 0.3), places=9)

    def test_the_integral_term_removes_the_static_error(self):
        loop = self._loop(gain=0.3, integral_gain=0.05)
        error = self._settle(loop, static_error=0.1)
        self.assertAlmostEqual(error, 0.0, places=6)
        self.assertAlmostEqual(loop.integral, 0.1, places=6)


class TestMultiHarmonicStationIsRefused(BLonDTestCase):
    """
    A phase loop on a multi-harmonic station is refused, in either order.

    The station has one scalar ``phi_rf_loop``, written by whichever
    feedback is tracked last, while the feedbacks of the earlier harmonics
    have already formed their corrections in the previous frame. Until a
    station-level clock exists the combination is not supported, and it
    must fail where it is set up, not give wrong physics in a run.
    """

    def _multi_harmonic_station(self):
        return MultiHarmonicRFStation(
            n_harmonics=2,
            main_harmonic_idx=0,
            voltage=np.array([1.0e6, 1.0e5]),
            harmonic=np.array([100, 200]),
            phi_rf=np.array([0.0, 0.0]),
        )

    def _real_feedback(self):
        profile = StaticProfile.from_rad(0.0, 2.0 * np.pi, 64, 1.0e-9)
        return IQCavityFeedbackCoarseGrid(
            profile=profile,
            R_over_Q=518.0,
            Q_L=1.29e4,
            generator_current_bias=0.0,
            n_cavities=1,
            initial_voltage=1.0e6,
            n_rf_periods_per_coarse_grid=1,
            delta_omega_cavity_resonance=0.0,
        )

    def test_a_loop_on_a_multi_harmonic_stations_feedback_is_refused(self):
        feedback = Mock(
            phase_loop=None, parent_rf_station=self._multi_harmonic_station()
        )
        with self.assertRaises(NotImplementedError):
            StationPhaseLoop(feedback=feedback, reference_phase=0.0, gain=0.1)
        # Nothing was attached on the way out.
        self.assertIsNone(feedback.phase_loop)

    def test_a_feedback_with_a_loop_cannot_join_a_multi_harmonic_station(
        self,
    ):
        feedback = self._real_feedback()
        StationPhaseLoop(feedback=feedback, reference_phase=0.0, gain=0.1)
        station = self._multi_harmonic_station()
        with self.assertRaises(NotImplementedError):
            station.attach_cavity_feedback(feedback, harmonic_index=0)

    def test_a_single_harmonic_station_takes_the_loop_in_either_order(self):
        first = self._real_feedback()
        StationPhaseLoop(feedback=first, reference_phase=0.0, gain=0.1)
        SingleHarmonicRFStation(
            voltage=1.0e6, phi_rf=0.0, harmonic=100, cavity_feedback=first
        )
        second = self._real_feedback()
        station = SingleHarmonicRFStation(
            voltage=1.0e6, phi_rf=0.0, harmonic=100, cavity_feedback=second
        )
        loop = StationPhaseLoop(feedback=second, reference_phase=0.0, gain=0.1)
        self.assertIs(loop.station, station)

    def test_a_multi_harmonic_station_without_a_loop_is_unaffected(self):
        feedback = self._real_feedback()
        station = self._multi_harmonic_station()
        station.attach_cavity_feedback(feedback, harmonic_index=0)
        self.assertIs(feedback.parent_rf_station, station)


if __name__ == "__main__":
    unittest.main()
