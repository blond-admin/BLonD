import unittest

import numpy as np
from scipy.constants import (
    c,
    e,
    electron_mass,
    epsilon_0,
    hbar,
    m_e,
    m_p,
    proton_mass,
)

from blond import proton
from blond.core.base import BeamPhysicsRelevant
from blond.core.beam.particle_types import (
    ParticleType,
    electron,
    mu_minus,
    mu_plus,
)
from blond.generals.exceptions_ import InvalidParticleAttributeError
from blond.testing.backend_testing import BLonDTestCase


class TestParticleType(BLonDTestCase):
    def setUp(self):
        self.mass = 1e-10
        self.user_decay_rate = 1e-5
        self.particle_type = ParticleType(
            mass=self.mass,
            charge=+1,
            user_decay_rate=1e-5,
        )

    def test_inputs(self):
        self.assertEqual(self.particle_type.charge, 1)
        self.assertEqual(self.particle_type.mass, self.mass)
        self.assertEqual(
            self.particle_type.user_decay_rate, self.user_decay_rate
        )
        self.assertEqual(self.particle_type.mass_inv, 1 / self.mass)

        expected_classical_radius = (
            0.25 / (np.pi * epsilon_0) * e**2 * 1**2 / (self.mass * e)
        )
        self.assertEqual(
            self.particle_type.classical_particle_radius,
            expected_classical_radius,
        )
        self.assertEqual(
            self.particle_type.sands_radiation_constant,
            4 * np.pi / 3 * expected_classical_radius / self.mass**3,
        )
        self.assertEqual(
            self.particle_type.quantum_radiation_constant,
            55.0 / (32.0 * np.sqrt(3.0)) * hbar * c / (self.mass * e),
        )

    def test_invalid_inputs(self):
        invalid_inputs = (
            ({"mass": 0, "charge": 1}, "mass must be greater than 0"),
            ({"mass": -1, "charge": 1}, "mass must be greater than 0"),
            ({"mass": 1, "charge": 0}, "charge must not be 0"),
            (
                {"mass": 1, "charge": 1, "user_decay_rate": -1},
                "decay rate must not be negative",
            ),
        )
        for kwargs, message in invalid_inputs:
            with self.assertRaisesRegex(
                InvalidParticleAttributeError, message
            ):
                ParticleType(**kwargs)

    def test_particle_library(self):
        # Electron
        self.assertTrue(electron.mass == electron_mass * c**2 / e)
        self.assertTrue(electron.mass == m_e * c**2 / e)
        self.assertTrue(electron.charge == -1)
        self.assertAlmostEqual(
            electron.classical_particle_radius, 2.8179403205e-15, places=9
        )

        # Proton
        self.assertTrue(proton.mass == proton_mass * c**2 / e)
        self.assertTrue(proton.mass == m_p * c**2 / e)
        self.assertTrue(proton.charge == 1)

        # Muon
        self.assertAlmostEqual(
            mu_plus.mass,
            105658375.5,  # eV
            places=1,
        )
        self.assertTrue(mu_plus.charge == 1)

    def test__eq__(self):
        element = BeamPhysicsRelevant
        with self.assertRaisesRegex(
            expected_exception=TypeError,
            expected_regex=f"Cannot compare {type(self.particle_type)} "
            f"to {type(element)}",
        ):
            self.particle_type.__eq__(element)

        self.assertFalse(self.particle_type.__eq__(proton))
        self.assertFalse(self.particle_type.__eq__(electron))
        self.assertTrue(self.particle_type.__eq__(self.particle_type))


class TestDecayToggle(BLonDTestCase):
    def test_decay_is_off_by_default(self):
        for muon in (mu_plus, mu_minus):
            self.assertFalse(muon.decay_active)
            self.assertGreater(muon.user_decay_rate, 0.0)
            self.assertEqual(muon.decay_rate, 0.0)

    def test_with_decay_active_returns_a_copy(self):
        active = mu_plus.with_decay_active()
        self.assertTrue(active.decay_active)
        self.assertEqual(active.decay_rate, mu_plus.user_decay_rate)
        self.assertEqual(active.mass, mu_plus.mass)
        self.assertEqual(active.charge, mu_plus.charge)
        self.assertFalse(mu_plus.decay_active)  # shared by all its users

    def test_toggle_is_part_of_the_identity(self):
        active = mu_plus.with_decay_active()
        self.assertNotEqual(active, mu_plus)
        self.assertNotEqual(hash(active), hash(mu_plus))
        self.assertEqual(active.with_decay_active(False), mu_plus)
        self.assertEqual(hash(active.with_decay_active(False)), hash(mu_plus))

    def test_repr_states_the_toggle(self):
        self.assertIn("(inactive)", repr(mu_plus))
        self.assertIn("(active)", repr(mu_plus.with_decay_active()))
