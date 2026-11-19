import numpy as np

from blond.physics.feedbacks.buffers import TwoTurnArray
from blond.testing.backend_testing import BLonDTestCase


class TestTwoTurnArray(BLonDTestCase):
    @staticmethod
    def get_expected_array(start_slice, end_slice, n_points):
        expected_array = np.zeros(2 * n_points, dtype=float)
        expected_array[n_points : n_points + n_points // 2] = 1

        return expected_array[start_slice + n_points : end_slice + n_points]

    def test_getitem(self):
        n_points = 20
        two_turn_array = TwoTurnArray(n_samples=n_points, dtype=float)

        two_turn_array[: n_points // 2] = 1

        start_slice = -10
        end_slice = -5
        expected_array = self.get_expected_array(
            start_slice, end_slice, n_points
        )

        np.testing.assert_array_equal(
            expected_array, two_turn_array[start_slice:end_slice]
        )

        self.assertEqual(0, np.sum(two_turn_array[start_slice:end_slice]))

        start_slice = -10
        end_slice = 5
        expected_array = self.get_expected_array(
            start_slice, end_slice, n_points
        )

        np.testing.assert_array_equal(
            expected_array, two_turn_array[start_slice:end_slice]
        )

        self.assertEqual(5, np.sum(two_turn_array[start_slice:end_slice]))

        start_slice = 5
        end_slice = 15
        expected_array = self.get_expected_array(
            start_slice, end_slice, n_points
        )

        np.testing.assert_array_equal(
            expected_array, two_turn_array[start_slice:end_slice]
        )

        self.assertEqual(5, np.sum(two_turn_array[start_slice:end_slice]))

    def test_incorrect_getitem(self):
        n_points = 20
        two_turn_array = TwoTurnArray(n_samples=n_points, dtype=float)

        with self.assertRaises(IndexError):
            _ = two_turn_array[-30]

        with self.assertRaises(TypeError):
            _ = two_turn_array[1.0]

    def test_incorrect_setitem(self):
        n_points = 20
        two_turn_array = TwoTurnArray(n_samples=n_points, dtype=float)

        with self.assertRaises(IndexError):
            two_turn_array[-1] = 1

    @staticmethod
    def get_filled_array():
        two_turn_array = TwoTurnArray(n_samples=4, dtype=float)
        two_turn_array.prev = [0.0, 1.0, 2.0, 3.0]
        two_turn_array.curr = [4.0, 5.0, 6.0, 7.0]
        return two_turn_array

    def test_getitem_slice_within_current_turn(self):
        two_turn_array = self.get_filled_array()
        np.testing.assert_array_equal([5.0, 6.0], two_turn_array[1:3])

    def test_getitem_slice_within_previous_turn(self):
        two_turn_array = self.get_filled_array()
        np.testing.assert_array_equal([1.0, 2.0], two_turn_array[-3:-1])

    def test_getitem_slice_across_turns(self):
        two_turn_array = self.get_filled_array()
        np.testing.assert_array_equal(
            [2.0, 3.0, 4.0, 5.0], two_turn_array[-2:2]
        )

    def test_getitem_slice_full_two_turns(self):
        two_turn_array = self.get_filled_array()
        np.testing.assert_array_equal(
            two_turn_array.full, two_turn_array[-4:4]
        )

    def test_getitem_slice_stop_before_start_is_empty(self):
        two_turn_array = self.get_filled_array()
        self.assertEqual(0, len(two_turn_array[2:1]))
        self.assertEqual(0, len(two_turn_array[0:-1]))
        self.assertEqual(0, len(two_turn_array[-1:-3]))

    def test_getitem_slice_beyond_history_raises(self):
        two_turn_array = self.get_filled_array()
        with self.assertRaises(IndexError):
            _ = two_turn_array[-6:]
        with self.assertRaises(IndexError):
            _ = two_turn_array[0:5]

    def test_getitem_slice_with_step_raises(self):
        two_turn_array = self.get_filled_array()
        with self.assertRaises(IndexError):
            _ = two_turn_array[::-1]
        with self.assertRaises(IndexError):
            _ = two_turn_array[::2]

    def test_setitem_slice_into_previous_turn_raises(self):
        two_turn_array = self.get_filled_array()
        with self.assertRaises(IndexError):
            two_turn_array[-1:] = 99.0
        with self.assertRaises(IndexError):
            two_turn_array[0:-1] = 99.0
        np.testing.assert_array_equal(
            [0.0, 1.0, 2.0, 3.0], two_turn_array.prev
        )
        np.testing.assert_array_equal(
            [4.0, 5.0, 6.0, 7.0], two_turn_array.curr
        )

    def test_setitem_slice_within_current_turn(self):
        two_turn_array = self.get_filled_array()
        two_turn_array[1:3] = 99.0
        np.testing.assert_array_equal(
            [4.0, 99.0, 99.0, 7.0], two_turn_array.curr
        )

    def test_length(self):
        n_points = 20
        two_turn_array = TwoTurnArray(n_samples=n_points, dtype=float)

        self.assertEqual(n_points, len(two_turn_array))

    def test_repr(self):
        two_turn_array = TwoTurnArray(n_samples=3, dtype=float)
        two_turn_array[:] = [1.0, 2.0, 3.0]
        two_turn_array.shift()
        two_turn_array[:] = [4.0, 5.0, 6.0]

        self.assertEqual(
            "TwoTurnArray(prev=array([1., 2., 3.]), curr=array([4., 5., 6.]))",
            repr(two_turn_array),
        )
