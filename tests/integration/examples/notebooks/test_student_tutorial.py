"""Run the student tutorial and check the physics it claims to show.

Each step of the tutorial compares a simulation against an analytic
expectation. These tests make sure the claims printed in the notebook stay
true when BLonD changes.
"""

import unittest

import matplotlib
import numpy as np
import pytest

from blond.testing.backend_testing import BLonDTestCase

matplotlib.use("agg")


@pytest.mark.integration
class TestStudentTutorial(BLonDTestCase):
    defs: dict

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from blond.examples.notebooks import student_tutorial

        _, cls.defs = student_tutorial.app.run()

    def test_one_turn_kick_matches_formula(self):
        np.testing.assert_allclose(
            self.defs["dE_after_one_turn"],
            self.defs["dE_kick_formula"],
            rtol=1e-9,
        )

    def test_one_turn_drift_matches_formula(self):
        np.testing.assert_allclose(
            self.defs["dt_after_one_turn"],
            self.defs["dt_drift_formula"],
            rtol=1e-9,
        )

    def test_small_amplitude_synchrotron_tune(self):
        np.testing.assert_allclose(
            self.defs["Q_s_measured"],
            self.defs["Q_s_analytic"],
            rtol=0.01,
        )

    def test_synchrotron_tune_scales_with_sqrt_voltage(self):
        np.testing.assert_allclose(
            self.defs["Q_s_ratio_double_voltage"],
            np.sqrt(2),
            rtol=0.01,
        )

    def test_large_amplitude_oscillates_slower(self):
        self.assertLess(
            self.defs["Q_s_large_amplitude"],
            0.9 * self.defs["Q_s_measured"],
        )

    def test_single_harmonic_stable_fixed_point_is_phi_s(self):
        stable, unstable = self.defs["fixed_points_single_harmonic"]
        self.assertEqual(len(stable), 1)
        self.assertEqual(len(unstable), 1)
        rf_station = self.defs["rf_station"]
        energy_gain = self.defs["energy_gain_per_turn"]
        voltage = self.defs["RF_VOLTAGE"]
        # above transition: phi_s = pi - arcsin(dE / qV)
        phi_s = np.pi - np.arcsin(energy_gain / voltage)
        phase = rf_station.omega_rf * stable[0] + rf_station.phi_rf
        self.assertAlmostEqual(
            np.angle(np.exp(1j * (phase - phi_s))), 0.0, places=3
        )

    def test_double_harmonic_has_two_stable_fixed_points(self):
        stable, unstable = self.defs["fixed_points_double_harmonic"]
        self.assertEqual(len(stable), 2)
        self.assertEqual(len(unstable), 2)

    def test_stable_and_unstable_exchange_at_transition(self):
        find_fixed_points = self.defs["find_fixed_points"]
        dt = self.defs["dt_one_rf_period"]
        energy_kick = self.defs["energy_kick_double_harmonic"]
        energy_gain = self.defs["energy_gain_per_turn"]
        eta = self.defs["eta"]
        stable_above, unstable_above = find_fixed_points(
            dt, energy_kick, energy_gain, eta
        )
        stable_below, unstable_below = find_fixed_points(
            dt, energy_kick, energy_gain, -eta
        )
        np.testing.assert_array_equal(stable_below, unstable_above)
        np.testing.assert_array_equal(unstable_below, stable_above)

    def test_phi_rf_design_moves_the_bucket(self):
        t_rf = self.defs["t_rf"]
        for measured, expected in self.defs["bucket_centres"]:
            self.assertAlmostEqual(measured / t_rf, expected / t_rf, places=2)

    def test_below_transition_phi_s_is_zero(self):
        self.assertAlmostEqual(self.defs["phi_s_below_transition"], 0.0)
        self.assertAlmostEqual(self.defs["phi_s_above_transition"], np.pi)

    def test_bucket_height(self):
        self.assertTrue(self.defs["inside_bucket_stays"])
        self.assertTrue(self.defs["outside_bucket_escapes"])

    def test_matched_bunch_keeps_its_emittance(self):
        self.assertLess(
            abs(self.defs["emittance_growth_centred_bunch"] - 1), 0.05
        )
        self.assertEqual(self.defs["n_escaped"]["centred"], 0)

    def test_mismatched_bunch_filaments(self):
        self.assertGreater(self.defs["emittance_growth_offset_bunch"], 1.2)
        self.assertEqual(self.defs["n_escaped"]["offset"], 0)

    def test_few_escaping_particles_dominate_rms_emittance(self):
        n_escaped = self.defs["n_escaped"]["long"]
        n_macroparticles = self.defs["n_macroparticles"]
        self.assertGreater(n_escaped, 0)
        self.assertLess(n_escaped / n_macroparticles, 0.01)
        self.assertGreater(self.defs["emittance_growth_long_bunch"], 1.2)


if __name__ == "__main__":
    unittest.main()
