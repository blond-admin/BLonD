import unittest

import numpy as np
from scipy.constants import speed_of_light as c0

from blond import uranium_29
from blond.core.reference_clock.reference_clock import ReferenceCoordinates
from blond.testing.backend_testing import BLonDTestCase


class TestReferenceCoordinates(BLonDTestCase):
    def setUp(self):
        # https://fr.wikipedia.org/wiki/Facteur_de_Lorentz

        gamma = 1.25  # from wikipedia

        beta = 0.6  # from wikipedia

        # gamma m c ** 2, but mass is  already in eV

        self.reference_coorinates = ReferenceCoordinates(
            time=1.2,
            total_energy=gamma * uranium_29.mass,
            particle_type=uranium_29,
        )

    def test_shallow_copy_keeps_the_pending_design_gain(self):
        """``copy`` keeps the RF energy-gain ledger, as ``deepcopy`` does.

        A copy tracked through the ring (``Simulation``'s revolution-time
        walk) must hand its stations the gain a substepped drift left
        pending, or it reports a different energy change than the real
        reference would.
        """
        from copy import copy

        self.reference_coorinates.add_pending_rf_energy_gain(1.5e3, turn_i=3)
        copied = copy(self.reference_coorinates)
        self.assertEqual(copied.pending_rf_energy_gain, 1.5e3)
        # Same turn scope: a further gain of turn 3 adds, it does not reset.
        copied.add_pending_rf_energy_gain(0.5e3, turn_i=3)
        self.assertEqual(copied.pending_rf_energy_gain, 2.0e3)
        # And the copy is independent of the original.
        self.assertEqual(
            self.reference_coorinates.pending_rf_energy_gain, 1.5e3
        )

    def test___init__(self):
        # self.reference_coorinates.__init__()
        pass  # done implicitly by setUp

    def test_particle_type(self):
        self.assertEqual(self.reference_coorinates.particle_type, uranium_29)

    def test_total_energy_setter(self):
        self.assertEqual(
            self.reference_coorinates.total_energy, 1.25 * uranium_29.mass
        )

    def test_total_energy_getter(self):
        self.reference_coorinates.total_energy = 1.5 * uranium_29.mass
        self.assertEqual(
            self.reference_coorinates.total_energy, 1.5 * uranium_29.mass
        )

    def test_gamma(self):
        self.assertAlmostEqual(1.25, self.reference_coorinates.gamma)

    def test_beta(self):
        self.assertAlmostEqual(0.6, self.reference_coorinates.beta)

    def test_velocity(self):
        np.testing.assert_allclose(
            0.6 * c0, self.reference_coorinates.velocity
        )
