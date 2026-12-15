import unittest

import numpy as np

from blond import Beam, backend
from blond.core.beam.beams import ProbeBeam
from blond.core.beam.particle_types import lead_82, mu_minus, mu_plus
from blond.experimental import PooledInterpolationKick
from blond.experimental.physics.kick_pooling import (
    SupportsPooledInterpolationKickMixIn,
)
from blond.handle_results.helpers import callers_relative_path
from blond.testing.backend_testing import BLonDTestCase


class TestPooledInterpolationKick(BLonDTestCase):
    def setUp(self):
        self.pooled_kick = PooledInterpolationKick(maxsize=3)

    def test___init__(self):
        pass  # calls `setUp()`

    def test_clear_buffer(self):
        self.pooled_kick.register(
            time_axis=np.ones(1),
            voltage=np.ones(1),
        )
        self.pooled_kick.clear_buffer()

        self.assertEqual(len(self.pooled_kick._buffer_voltage), 0)
        self.assertEqual(len(self.pooled_kick._buffer_time_axis), 0)

    def test_register(self):
        for i in range(self.pooled_kick._maxsize + 1):  # intentional overflow
            self.pooled_kick.register(
                time_axis=np.ones(1) * i + 1,
                voltage=np.ones(1),
            )
        vals = [v[0] for v in self.pooled_kick._buffer_time_axis.values()]
        assert 0 not in vals

    def test__track(self):
        time_axis = backend.linspace(
            0,
            1,
            100,
        )
        self.pooled_kick.register(
            time_axis=time_axis,
            voltage=np.sin(time_axis),
        )
        beam = ProbeBeam(
            particle_type=lead_82,
            dt=time_axis.copy(),
            reference_total_energy=1e12,
        )
        self.pooled_kick._track(beam=beam)
        beam_dt_copy_as_numpy_pinned = np.loadtxt(
            callers_relative_path(
                "resources/beam_dt_copy_as_numpy_pinned.npy", stacklevel=1
            )
        )

        if backend.float == np.float32:
            raise TypeError("32 bit backends have been removed.")

        np.testing.assert_allclose(
            beam.dt.copy_as_numpy()[:-1],
            beam_dt_copy_as_numpy_pinned,
            rtol=1e-12,
        )

    def test__track_uses_direction_signed_charge(self):
        """The kick has the sign of charge x direction, as in `WakeField`."""
        time_axis = backend.linspace(0, 1, 100)
        voltage = backend.ones(100)
        for particle_type, is_cr, kick in (
            (mu_plus, False, 1.0),
            (mu_minus, True, 1.0),
            (mu_minus, False, -1.0),
            (mu_plus, True, -1.0),
        ):
            with self.subTest(charge=particle_type.charge, is_cr=is_cr):
                beam = Beam(
                    intensity=1.0,
                    particle_type=particle_type,
                    is_counter_rotating=is_cr,
                )
                beam.setup_beam(dt=np.array([0.25, 0.5]), dE=np.zeros(2))
                self.pooled_kick.register(time_axis=time_axis, voltage=voltage)
                self.pooled_kick._track(beam=beam)
                np.testing.assert_allclose(
                    beam.dE.copy_as_numpy(), kick, rtol=1e-12
                )

    def test_register_and_track_with_sparse_metadata(self):
        # minimal 2-bucket sparse layout, bucket 0 and 1 both filled
        #
        # `register()` converts `time_axis`/`voltage` to the active
        # backend itself, but `sparse_metadata`'s arrays are stored
        # and forwarded as-is, so they must already be on the active
        # backend here - a plain `np.array` would fail e.g. under a
        # CUDA-active backend (leaked from another `backend_mutation`
        # test, see project convention on backend-agnostic tests).
        time_axis = backend.array([0.125, 0.375, 0.625, 0.875])
        voltage = backend.array([1.0, 2.0, 3.0, 4.0])
        sparse_metadata = {
            "first_left_cut": 0.0,
            "left_cut_distance": 0.5,
            "cut_width": 0.5,
            "bins_per_profile": 2,
            "filling_pattern": backend.array([True, True]),
            "bucket_index_to_memory_index": backend.array(
                [0, 2], dtype=np.int32
            ),
        }
        self.pooled_kick.register(
            time_axis=time_axis,
            voltage=voltage,
            sparse_metadata=sparse_metadata,
        )
        beam = ProbeBeam(
            particle_type=lead_82,
            dt=backend.array([0.125]),
            reference_total_energy=1e12,
        )
        self.pooled_kick._track(beam=beam)
        self.assertNotEqual(beam.dE.copy_as_numpy()[0], 0.0)

    def test_register_twice_overwrites_sparse_metadata(self):
        # `voltage` accumulates across repeat `register()` calls for
        # the same `time_axis`, but `sparse_metadata` describes fixed
        # geometry and should instead be overwritten by the latest
        # call, not silently retain the first call's value.
        time_axis = np.array([0.125, 0.375, 0.625, 0.875])
        voltage = np.array([1.0, 2.0, 3.0, 4.0])
        first_sparse_metadata = {
            "first_left_cut": 0.0,
            "left_cut_distance": 0.5,
            "cut_width": 0.5,
            "bins_per_profile": 2,
            "filling_pattern": np.array([True, True]),
            "bucket_index_to_memory_index": np.array([0, 2], dtype=np.int32),
        }
        second_sparse_metadata = {
            "first_left_cut": 1.0,
            "left_cut_distance": 0.5,
            "cut_width": 0.5,
            "bins_per_profile": 2,
            "filling_pattern": np.array([True, True]),
            "bucket_index_to_memory_index": np.array([0, 2], dtype=np.int32),
        }
        self.pooled_kick.register(
            time_axis=time_axis,
            voltage=voltage,
            sparse_metadata=first_sparse_metadata,
        )
        self.pooled_kick.register(
            time_axis=time_axis,
            voltage=voltage,
            sparse_metadata=second_sparse_metadata,
        )
        key = id(time_axis)
        self.assertIs(
            self.pooled_kick._buffer_sparse_metadata[key],
            second_sparse_metadata,
        )


class TestSupportsPooledInterpolationKickMixIn(BLonDTestCase):
    def test___init___rejects_unknown_kwargs(self):
        # Unconsumed kwargs must travel up the MRO to `object.__init__`,
        # which rejects them, instead of being silently dropped here.
        with self.assertRaises(TypeError):
            SupportsPooledInterpolationKickMixIn(not_a_parameter=0)


class TestPooledInterpolationKickUnknownKwargs(BLonDTestCase):
    def test___init___rejects_unknown_kwargs(self):
        with self.assertRaises(TypeError):
            PooledInterpolationKick(max_size=5)  # typo of `maxsize`


if __name__ == "__main__":
    unittest.main()
