import unittest
from unittest.mock import Mock

import numpy as np

from blond import (
    Beam,
    BiGaussian,
    ConstantMagneticCycle,
    DriftSimple,
    MultiHarmonicRFStation,
    Ring,
    Simulation,
    StaticProfile,
    backend,
    proton,
)
from blond.core.backends.backend import Numpy64Bit
from blond.experimental.physics.feedbacks.base import (
    LocalFeedback,
)
from blond.physics.feedbacks.accelerators.sps import (
    SPSBeamControl,
    SPSCavityFeedback,
)
from blond.testing.backend_testing import BLonDTestCase

circumference = 2 * np.pi * 1100.009  # [m]
momentum = 25.92e9
intensity = 1.6e11
n_turns = 2_000
h = 4620
gamma_t = 17.95
alpha = 1 / gamma_t / gamma_t

n_macroparticles = 100_000
tau_bunch = 1.2e-9
injection_offset_phase = 20
reference = -20

voltage_200 = 4.4788e6
voltage_800 = 0.1 * voltage_200
phase_200 = 0.0
phase_800 = np.pi

k_phi_n = 8810.900275164733
k_phi_nm1 = 70.59968917093718
k_eps_n = 278.1481404221182
k_z_n = 0.8881084849451452
k_a_n = 70.59968917093718
k_b_n = 0.0
action_delay = 0


class TestSPSBeamFeedback(BLonDTestCase):
    def create_scenario(
        self,
        k_phi_n,
        k_phi_nm1,
        k_eps_n,
        k_z_n,
        k_a_n,
        k_b_n,
        phi_sync,
        pl_gain,
        mock_cavity_feedback: bool = False,
        invert_main_harmonic: bool = False,
        current_thres: float | None = None,
    ):
        backend.change_backend(Numpy64Bit)
        backend.set_specials("cpp")

        energy = np.sqrt(momentum**2 + proton.mass**2)
        rel_gamma = energy / proton.mass
        rel_beta = np.sqrt(1 - 1 / rel_gamma**2)

        beam = Beam(
            intensity,
            proton,
        )

        cycle = ConstantMagneticCycle(proton, momentum, in_unit="momentum")

        lattice = DriftSimple(
            orbit_length=circumference, momentum_compaction_factor=alpha
        )

        if mock_cavity_feedback:
            self.cavity_feedback = Mock(spec=LocalFeedback)

            n_coarse = h
            self.cavity_feedback.n_coarse = n_coarse
            _i_coarse = np.zeros(n_coarse, dtype=complex)
            _i_coarse[0] = 1.5 + 0 * 1j
            self.cavity_feedback.coarse_beam_current = _i_coarse

            # The cavity sum phase is measured relative to the setpoint,
            # so give the setpoint a non-zero phase of its own
            _setpoint_phase = 30 / 180 * np.pi
            self.cavity_feedback.coarse_setpoint_voltage = (
                voltage_200 * np.exp(1j * _setpoint_phase) * np.ones(n_coarse)
            )
            self.cavity_feedback.coarse_cavity_voltage = (
                self.cavity_feedback.coarse_setpoint_voltage
                * np.exp(1j * 10 / 180 * np.pi)
            )
            self.cavity_feedback.relative_amplitude_correction = None
        else:
            self.cavity_feedback = None

        if not invert_main_harmonic:
            self.cavity = MultiHarmonicRFStation(
                voltage=np.array([voltage_200, voltage_800]),
                phi_rf=np.array([phase_200, phase_800]),
                harmonic=np.array([h, 4 * h]),
                n_harmonics=2,
                main_harmonic_idx=0,
                cavity_feedback=self.cavity_feedback,
            )
        else:
            self.cavity = MultiHarmonicRFStation(
                voltage=np.array([voltage_800, voltage_200]),
                phi_rf=np.array([phase_800, phase_200]),
                harmonic=np.array([4 * h, h]),
                n_harmonics=2,
                main_harmonic_idx=1,
                cavity_feedback=self.cavity_feedback,
            )

        f_rf = self.cavity.calc_main_harmonic_omega_rf_design(
            rel_beta, lattice.orbit_length
        ) / (2 * np.pi)
        f_rev = f_rf / h
        t_rf = 1 / f_rf
        t_rev = 1 / f_rev

        self.profile = StaticProfile(
            cut_left=-1.5 * t_rf,
            cut_right=2.5 * t_rf,
            n_bins=4 * 2**6,
        )

        bigaussian = BiGaussian(
            n_macroparticles, sigma_dt=tau_bunch / 4, seed=1234
        )
        if isinstance(k_phi_n, float):
            self.beam_control = SPSBeamControl(
                profile=self.profile,
                k_phi_n=k_phi_n,
                k_phi_nm1=k_phi_nm1,
                k_eps_n=k_eps_n,
                k_z_n=k_z_n,
                k_a_n=k_a_n,
                k_b_n=k_b_n,
                phi_sync=phi_sync,
                pl_gain=pl_gain,
                action_delay=action_delay,
                current_thres=current_thres,
            )
        else:
            self.beam_control = SPSBeamControl(
                profile=self.profile,
                k_phi_n=k_phi_n[0],
                k_phi_nm1=k_phi_nm1[0],
                k_eps_n=k_eps_n[0],
                k_z_n=k_z_n[0],
                k_a_n=k_a_n[0],
                k_b_n=k_b_n[0],
                phi_sync=phi_sync[0],
                pl_gain=pl_gain[0],
                action_delay=action_delay,
                current_thres=current_thres,
            )
            self.beam_control.schedule("k_phi_n", k_phi_n)
            self.beam_control.schedule("k_phi_nm1", k_phi_nm1)
            self.beam_control.schedule("k_eps_n", k_eps_n)
            self.beam_control.schedule("k_z_n", k_z_n)
            self.beam_control.schedule("k_a_n", k_a_n)
            self.beam_control.schedule("k_b_n", k_b_n)
            self.beam_control.schedule("phi_sync", phi_sync)
            self.beam_control.schedule("pl_gain", pl_gain)

        self.cavity.attach_beam_feedback(self.beam_control)

        ring = Ring(
            circumference,
        )

        ring.add_elements(
            [self.profile, self.cavity, self.beam_control, lattice],
        )

        simulation = Simulation(
            ring,
            cycle,
        )

        simulation.prepare_beam(beam, bigaussian)

        beam._dt.array_local += injection_offset_phase * t_rf / 360

        self.profile.track(beam)

        simulation.finalize(
            (beam,),
            n_turns,
        )
        self.beam_control.reference = reference * np.pi / 180

        self.beam_control.track(beam)

    def test_sps_beam_control_with_single_values(self):
        self.create_scenario(
            k_phi_n=k_phi_n,
            k_phi_nm1=k_phi_nm1,
            k_eps_n=k_eps_n,
            k_z_n=k_z_n,
            k_a_n=k_a_n,
            k_b_n=k_b_n,
            phi_sync=reference * np.pi / 180,
            pl_gain=1.0,
        )

        # Checks the correction calculation of the recursion parameters for the synchronization loop
        np.testing.assert_array_equal(
            self.beam_control.k_phi_n, k_phi_n * np.ones(n_turns + 1)
        )

        np.testing.assert_array_equal(
            self.beam_control.k_phi_nm1, k_phi_nm1 * np.ones(n_turns + 1)
        )

        np.testing.assert_array_equal(
            self.beam_control.k_eps_n, k_eps_n * np.ones(n_turns + 1)
        )

        np.testing.assert_array_equal(
            self.beam_control.k_z_n, k_z_n * np.ones(n_turns + 1)
        )

        np.testing.assert_array_equal(
            self.beam_control.k_a_n, k_a_n * np.ones(n_turns + 1)
        )

        np.testing.assert_array_equal(
            self.beam_control.k_b_n, k_b_n * np.ones(n_turns + 1)
        )

        # Beam-phase loop output
        self.assertAlmostEqual(
            self.beam_control.domega_phi, -3073.547859760765
        )

        # Synchro loop output
        self.assertAlmostEqual(
            self.beam_control.domega_sync, -97.09201717330986
        )

        # Frequency loop output
        self.assertAlmostEqual(self.beam_control.domega_freq, -0.0)

        # Total correction from beam control
        self.assertAlmostEqual(self.beam_control.delta_omega_rf, 0.0)

        np.testing.assert_almost_equal(
            self.beam_control._domega_rf_corr,
            [-3170.639876934075, 0.0],
            decimal=10,
        )

    def test_sps_beam_control_with_arrays(self):
        self.create_scenario(
            k_phi_n=k_phi_n * np.ones(n_turns + 1),
            k_phi_nm1=k_phi_nm1 * np.ones(n_turns + 1),
            k_eps_n=k_eps_n * np.ones(n_turns + 1),
            k_z_n=k_z_n * np.ones(n_turns + 1),
            k_a_n=k_a_n * np.ones(n_turns + 1),
            k_b_n=k_b_n * np.ones(n_turns + 1),
            phi_sync=reference * np.pi / 180 * np.ones(n_turns + 1),
            pl_gain=1.0 * np.ones(n_turns + 1),
        )

        # Checks the correction calculation of the recursion parameters for the synchronization loop
        np.testing.assert_array_equal(
            self.beam_control.k_phi_n, k_phi_n * np.ones(n_turns + 1)
        )

        np.testing.assert_array_equal(
            self.beam_control.k_phi_nm1, k_phi_nm1 * np.ones(n_turns + 1)
        )

        np.testing.assert_array_equal(
            self.beam_control.k_eps_n, k_eps_n * np.ones(n_turns + 1)
        )

        np.testing.assert_array_equal(
            self.beam_control.k_z_n, k_z_n * np.ones(n_turns + 1)
        )

        np.testing.assert_array_equal(
            self.beam_control.k_a_n, k_a_n * np.ones(n_turns + 1)
        )

        np.testing.assert_array_equal(
            self.beam_control.k_b_n, k_b_n * np.ones(n_turns + 1)
        )

        # Beam-phase loop output
        self.assertAlmostEqual(
            self.beam_control.domega_phi, -3073.547859760765
        )

        # Synchro loop output
        self.assertAlmostEqual(
            self.beam_control.domega_sync, -97.09201717330986
        )

        # Frequency loop output
        self.assertAlmostEqual(self.beam_control.domega_freq, -0.0)

        # Total correction from beam control
        self.assertAlmostEqual(self.beam_control.delta_omega_rf, 0.0)

        np.testing.assert_almost_equal(
            self.beam_control._domega_rf_corr,
            [-3170.639876934075, 0.0],
            decimal=10,
        )

    def test_sps_beam_control_current_threshold(self):
        with self.assertRaises(RuntimeError):
            self.create_scenario(
                k_phi_n=k_phi_n,
                k_phi_nm1=k_phi_nm1,
                k_eps_n=k_eps_n,
                k_z_n=k_z_n,
                k_a_n=k_a_n,
                k_b_n=k_b_n,
                phi_sync=reference * np.pi / 180,
                pl_gain=1.0,
                mock_cavity_feedback=True,
            )

    def test_sps_beam_control_current_thres_out_of_range(self):
        profile = StaticProfile(cut_left=0.0, cut_right=1e-9, n_bins=16)
        for current_thres in (-0.1, 1.0, 1.5):
            with self.subTest(current_thres=current_thres):
                with self.assertRaises(ValueError):
                    SPSBeamControl(
                        profile=profile,
                        k_phi_n=k_phi_n,
                        k_phi_nm1=k_phi_nm1,
                        k_eps_n=k_eps_n,
                        k_z_n=k_z_n,
                        k_a_n=k_a_n,
                        k_b_n=k_b_n,
                        phi_sync=0.0,
                        pl_gain=1.0,
                        current_thres=current_thres,
                    )

    def test_sps_beam_control_changing_main_harmonic(self):
        self.create_scenario(
            k_phi_n=k_phi_n,
            k_phi_nm1=k_phi_nm1,
            k_eps_n=k_eps_n,
            k_z_n=k_z_n,
            k_a_n=k_a_n,
            k_b_n=k_b_n,
            phi_sync=reference * np.pi / 180,
            pl_gain=1.0,
            mock_cavity_feedback=True,
            invert_main_harmonic=False,
            current_thres=0.2,
        )

        self.assertEqual(
            self.cavity.cavity_feedback_list[0], self.cavity_feedback
        )

        self.create_scenario(
            k_phi_n=k_phi_n,
            k_phi_nm1=k_phi_nm1,
            k_eps_n=k_eps_n,
            k_z_n=k_z_n,
            k_a_n=k_a_n,
            k_b_n=k_b_n,
            phi_sync=reference * np.pi / 180,
            pl_gain=1.0,
            mock_cavity_feedback=True,
            invert_main_harmonic=True,
            current_thres=0.2,
        )

        self.assertEqual(
            self.cavity.cavity_feedback_list[1], self.cavity_feedback
        )


class TestSPSBeamControlWithCavityFeedback(BLonDTestCase):
    """SPSBeamControl reading the cavity sum from a real SPSCavityFeedback."""

    current_thres = 1e-3

    def setUp(self):
        energy = np.sqrt(momentum**2 + proton.mass**2)
        rel_beta = np.sqrt(1 - 1 / (energy / proton.mass) ** 2)

        # Low intensity so that beam loading barely moves the gap phase
        self.beam = Beam(1e10, proton)
        cycle = ConstantMagneticCycle(proton, momentum, in_unit="momentum")
        lattice = DriftSimple(
            orbit_length=circumference, momentum_compaction_factor=alpha
        )
        cavity = MultiHarmonicRFStation(
            voltage=np.array([voltage_200, voltage_800]),
            phi_rf=np.array([phase_200, phase_800]),
            harmonic=np.array([h, 4 * h]),
            n_harmonics=2,
            main_harmonic_idx=0,
        )
        t_rf = (
            2
            * np.pi
            / cavity.calc_main_harmonic_omega_rf_design(
                rel_beta, lattice.orbit_length
            )
        )
        self.profile = StaticProfile(
            cut_left=0.0, cut_right=4 * t_rf, n_bins=4 * 2**5
        )

        # Enough pre-tracking for the antenna voltage to settle on the
        # setpoint, so the cavity sum phase without beam loading is ~0
        self.cavity_feedback = SPSCavityFeedback(
            profile=self.profile,
            g_llrf=20,
            g_tx=1,
            a_comb=63 / 64,
            n_pretrack=20,
        )
        cavity.attach_cavity_feedback(self.cavity_feedback, harmonic_index=0)

        self.beam_control = SPSBeamControl(
            profile=self.profile,
            k_phi_n=k_phi_n,
            k_phi_nm1=k_phi_nm1,
            k_eps_n=k_eps_n,
            k_z_n=k_z_n,
            k_a_n=k_a_n,
            k_b_n=k_b_n,
            phi_sync=0.0,
            pl_gain=1.0,
            action_delay=action_delay,
            current_thres=self.current_thres,
        )
        cavity.attach_beam_feedback(self.beam_control)

        ring = Ring(circumference)
        ring.add_elements([self.profile, cavity, self.beam_control, lattice])
        simulation = Simulation(ring, cycle)
        simulation.prepare_beam(
            self.beam,
            BiGaussian(1000, sigma_dt=tau_bunch / 4, seed=1234),
        )
        # Put the bunch in the middle of the profile
        self.beam._dt.array_local += 1.5 * t_rf
        simulation.finalize((self.beam,), 2)

        self.profile.track(self.beam)
        self.cavity_feedback.track(self.beam)

    def test_cavity_sum_phase_relative_to_setpoint(self):
        self.beam_control.dphi = 0.0
        self.beam_control.cavity_sum_phase(self.current_thres)

        # The absolute antenna-voltage phase is about -90 degrees here,
        # because the SPS setpoint is rotated by -pi/2 in I/Q
        self.assertLess(abs(np.degrees(self.beam_control.dphi)), 3.0)
