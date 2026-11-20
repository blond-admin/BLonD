import unittest
import warnings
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
    SingleHarmonicRFStation,
    StaticProfile,
    proton,
)
from blond.physics.feedbacks.buffers import OneTurnBufferBase
from blond.physics.feedbacks.cavity_feedback import IQCavityFeedback
from blond.testing.backend_testing import BLonDTestCase

circumference = 26658.8832  # [m]
momentum = 450e9
intensity = 1.6e11
n_turns = 1
voltage = 5e6
h = 35640
gamma_t = 53.8
alpha = 1 / gamma_t / gamma_t

n_macroparticles = 100_000
tau_bunch = 1.2e-9


class DummyFeedback(IQCavityFeedback[OneTurnBufferBase, OneTurnBufferBase]):
    buffer_cls_coarse = OneTurnBufferBase
    buffer_cls_fine = OneTurnBufferBase

    def __init__(
        self,
        profile: StaticProfile,
        n_cavities: int = 4,
        n_periods_coarse=1,
    ):
        super().__init__(
            profile=profile,
            n_cavities=n_cavities,
            n_periods_coarse=n_periods_coarse,
        )

    def update_fb_variables(self):
        pass

    def circuit_track(self, no_beam: bool = False) -> None:
        pass


class TestIQCavityFeedback(unittest.TestCase):
    def test_n_periods_coarse_as_float(self):
        profile = StaticProfile(cut_left=0.0, cut_right=2.5e-9, n_bins=64)

        self.assertWarns(
            UserWarning, DummyFeedback, profile, n_periods_coarse=0.5
        )

    def test_n_periods_coarse_below_one(self):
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

        cavity = SingleHarmonicRFStation(
            voltage=voltage,
            phi_rf=0.0,
            harmonic=h,
        )

        f_rf = cavity.calc_main_harmonic_omega_rf_design(
            rel_beta, lattice.orbit_length
        ) / (2 * np.pi)
        f_rev = f_rf / h
        t_rf = 1 / f_rf
        t_rev = 1 / f_rev

        profile = StaticProfile(
            cut_left=-1.5 * t_rf,
            cut_right=2.5 * t_rf,
            n_bins=4 * 2**6,
        )

        cavity_feedback = DummyFeedback(profile=profile, n_periods_coarse=0.5)

        cavity.attach_cavity_feedback(cavity_feedback)

        bigaussian = BiGaussian(
            n_macroparticles, sigma_dt=tau_bunch / 4, seed=1234
        )

        ring = Ring(
            circumference,
        )
        ring_elements = [profile, cavity, lattice]
        ring.add_elements(
            ring_elements,
        )

        simulation = Simulation(
            ring,
            cycle,
        )

        simulation.prepare_beam(beam, bigaussian)

        simulation.finalize(
            (beam,),
            n_turns,
        )

        expected_rf_centers = (
            np.arange(cavity_feedback.n_coarse) * cavity_feedback.T_s
            + 0.5 * t_rf * cavity_feedback.n_periods_coarse
        )

        np.testing.assert_allclose(
            expected_rf_centers,
            cavity_feedback.rf_centers,
        )

    @staticmethod
    def create_rf_parameter_tests(single_harmonic: bool = False):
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

        if single_harmonic:
            cavity = SingleHarmonicRFStation(
                voltage=voltage,
                phi_rf=0.0,
                harmonic=h,
            )
        else:
            cavity = MultiHarmonicRFStation(
                n_harmonics=2,
                main_harmonic_idx=0,
                voltage=np.array([voltage, voltage * 0.2]),
                phi_rf=np.array([0.0, np.pi]),
                harmonic=np.array([h, 4 * h]),
            )

        f_rf = cavity.calc_main_harmonic_omega_rf_design(
            rel_beta, lattice.orbit_length
        ) / (2 * np.pi)
        f_rev = f_rf / h
        t_rf = 1 / f_rf
        t_rev = 1 / f_rev

        profile = StaticProfile(
            cut_left=-1.5 * t_rf,
            cut_right=2.5 * t_rf,
            n_bins=4 * 2**6,
        )

        cavity_feedback = DummyFeedback(profile=profile, n_periods_coarse=0.5)

        cavity.attach_cavity_feedback(cavity_feedback, harmonic_index=0)

        bigaussian = BiGaussian(
            n_macroparticles, sigma_dt=tau_bunch / 4, seed=1234
        )

        ring = Ring(
            circumference,
        )
        ring_elements = [profile, cavity, lattice]
        ring.add_elements(
            ring_elements,
        )

        simulation = Simulation(
            ring,
            cycle,
        )

        simulation.prepare_beam(beam, bigaussian)

        simulation.finalize(
            (beam,),
            n_turns,
        )

        return cavity_feedback, cavity

    def test_get_design_rf_parameters_multi_harmonic(self):
        cavity_feedback, cavity = self.create_rf_parameter_tests()

        harm, omega_rf_d, phi_rf_d = (
            cavity_feedback.get_harmonic_and_omega_rf_phi_rf_design()
        )

        self.assertEqual(harm, cavity.harmonic[cavity_feedback.harmonic_index])
        self.assertEqual(
            omega_rf_d, cavity.omega_rf_design[cavity_feedback.harmonic_index]
        )
        self.assertEqual(
            phi_rf_d, cavity.phi_rf_design[cavity_feedback.harmonic_index]
        )

    def test_get_design_rf_parameters_single_harmonic(self):
        cavity_feedback, cavity = self.create_rf_parameter_tests(
            single_harmonic=True
        )

        harm, omega_rf_d, phi_rf_d = (
            cavity_feedback.get_harmonic_and_omega_rf_phi_rf_design()
        )

        self.assertEqual(harm, cavity.harmonic)
        self.assertEqual(omega_rf_d, cavity.omega_rf_design)
        self.assertEqual(phi_rf_d, cavity.phi_rf_design)

    def test_get_rf_parameters_incorrect_rf_station(self):
        cavity_feedback, cavity = self.create_rf_parameter_tests(
            single_harmonic=True
        )
        wrong_rf_station = Mock(spec=DriftSimple)

        cavity_feedback._parent_rf_station = wrong_rf_station

        with self.assertRaises(TypeError):
            _ = cavity_feedback.get_harmonic_and_omega_rf_phi_rf()

        with self.assertRaises(TypeError):
            _ = cavity_feedback.get_harmonic_and_omega_rf_phi_rf_design()


class TestGetVoltageFromParentRFStation(BLonDTestCase):
    def setUp(self):
        self.profile = StaticProfile(cut_left=0.0, cut_right=2.5e-9, n_bins=64)

    def test_multi_harmonic_uses_feedback_harmonic(self):
        cavity = MultiHarmonicRFStation(
            n_harmonics=2,
            main_harmonic_idx=0,
            voltage=np.array([voltage, voltage * 0.2]),
            phi_rf=np.array([0.0, np.pi]),
            harmonic=np.array([h, 4 * h]),
        )
        cavity_feedback = DummyFeedback(profile=self.profile)
        cavity.attach_cavity_feedback(cavity_feedback, harmonic_index=1)

        self.assertEqual(
            voltage * 0.2,
            cavity_feedback.get_voltage_from_parent_rf_station(),
        )

    def test_single_harmonic_returns_voltage_without_warning(self):
        cavity = SingleHarmonicRFStation(
            voltage=voltage, phi_rf=0.0, harmonic=h
        )
        cavity_feedback = DummyFeedback(profile=self.profile)
        cavity.attach_cavity_feedback(cavity_feedback)

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            station_voltage = (
                cavity_feedback.get_voltage_from_parent_rf_station()
            )

        self.assertEqual(voltage, station_voltage)

    def test_incorrect_rf_station_raises(self):
        cavity_feedback = DummyFeedback(profile=self.profile)
        cavity_feedback._parent_rf_station = Mock(spec=DriftSimple)

        with self.assertRaises(TypeError):
            _ = cavity_feedback.get_voltage_from_parent_rf_station()


class TestCoarseCavitySignals(BLonDTestCase):
    """Coarse-grid signals the beam feedback reads from a cavity feedback."""

    def setUp(self):
        self.cavity_feedback, _ = (
            TestIQCavityFeedback.create_rf_parameter_tests()
        )
        n_coarse = self.cavity_feedback.n_coarse
        buffers = self.cavity_feedback.buffers_coarse
        buffers.v_ant[:] = 1e6 * np.exp(1j * np.linspace(0, 1, n_coarse))
        buffers.v_setpoint[:] = 1.2e6 * np.ones(n_coarse)
        buffers.i_beam[:] = np.linspace(0, 2, n_coarse) + 0j

    def test_cavity_voltage_is_total_over_cavities(self):
        np.testing.assert_allclose(
            self.cavity_feedback.n_cavities
            * self.cavity_feedback.buffers_coarse.v_ant[:],
            self.cavity_feedback.coarse_cavity_voltage,
        )

    def test_setpoint_voltage_is_total_over_cavities(self):
        np.testing.assert_allclose(
            self.cavity_feedback.n_cavities
            * self.cavity_feedback.buffers_coarse.v_setpoint[:],
            self.cavity_feedback.coarse_setpoint_voltage,
        )

    def test_beam_current_is_a_copy(self):
        beam_current = self.cavity_feedback.coarse_beam_current
        np.testing.assert_array_equal(
            self.cavity_feedback.buffers_coarse.i_beam[:], beam_current
        )

        beam_current += 1.0
        self.assertFalse(
            np.allclose(
                self.cavity_feedback.buffers_coarse.i_beam[:], beam_current
            )
        )


class TestHarmonicIndexFromAttach(BLonDTestCase):
    """The harmonic a feedback acts on is the slot it is attached to."""

    def setUp(self):
        self.profile = StaticProfile(cut_left=0.0, cut_right=2.5e-9, n_bins=64)
        self.harmonic = np.array([h, 4 * h])
        self.voltage = np.array([voltage, voltage * 0.2])

    def create_multi_harmonic_station(self, **kwargs):
        return MultiHarmonicRFStation(
            n_harmonics=2,
            voltage=self.voltage,
            phi_rf=np.array([0.0, np.pi]),
            harmonic=self.harmonic,
            **kwargs,
        )

    def assert_acts_on_harmonic(self, cavity_feedback, harmonic_index):
        self.assertEqual(harmonic_index, cavity_feedback.harmonic_index)
        self.assertEqual(
            self.voltage[harmonic_index],
            cavity_feedback.get_voltage_from_parent_rf_station(),
        )

    def test_attach_single_feedback_by_index(self):
        cavity = self.create_multi_harmonic_station(main_harmonic_idx=0)
        cavity_feedback = DummyFeedback(profile=self.profile)
        cavity.attach_cavity_feedback(cavity_feedback, harmonic_index=1)

        self.assert_acts_on_harmonic(cavity_feedback, 1)

    def test_attach_feedback_list_uses_list_position(self):
        cavity = self.create_multi_harmonic_station(main_harmonic_idx=0)
        cavity_feedback = DummyFeedback(profile=self.profile)
        cavity.attach_cavity_feedback([None, cavity_feedback])

        self.assert_acts_on_harmonic(cavity_feedback, 1)

    def test_constructor_attaches_on_main_harmonic(self):
        cavity_feedback = DummyFeedback(profile=self.profile)
        self.create_multi_harmonic_station(
            main_harmonic_idx=1, cavity_feedback=cavity_feedback
        )

        self.assert_acts_on_harmonic(cavity_feedback, 1)

    def test_single_harmonic_station_uses_index_zero(self):
        cavity = SingleHarmonicRFStation(
            voltage=voltage, phi_rf=0.0, harmonic=h
        )
        cavity_feedback = DummyFeedback(profile=self.profile)
        cavity.attach_cavity_feedback(cavity_feedback)

        self.assertEqual(0, cavity_feedback.harmonic_index)


class TestFeedbackOnHigherHarmonicOnly(BLonDTestCase):
    """A feedback attached only on harmonic 1, with harmonic 0 left empty."""

    def test_track_one_turn(self):
        beam = Beam(1e9, proton)
        lattice = DriftSimple(
            orbit_length=circumference, momentum_compaction_factor=alpha
        )
        cavity = MultiHarmonicRFStation(
            n_harmonics=2,
            main_harmonic_idx=0,
            voltage=np.array([voltage, voltage * 0.2]),
            phi_rf=np.array([0.0, np.pi]),
            harmonic=np.array([h, 2 * h]),
        )
        energy = np.sqrt(momentum**2 + proton.mass**2)
        rel_beta = np.sqrt(1 - 1 / (energy / proton.mass) ** 2)
        t_rf = (
            2
            * np.pi
            / cavity.calc_main_harmonic_omega_rf_design(
                rel_beta, circumference
            )
        )
        profile = StaticProfile(cut_left=0.0, cut_right=4 * t_rf, n_bins=128)
        cavity_feedback = DummyFeedback(profile=profile)
        cavity.attach_cavity_feedback([None, cavity_feedback])

        ring = Ring(circumference)
        ring.add_elements([profile, cavity, lattice])
        simulation = Simulation(
            ring, ConstantMagneticCycle(proton, momentum, in_unit="momentum")
        )
        simulation.prepare_beam(
            beam, BiGaussian(1000, sigma_dt=tau_bunch / 4, seed=1234)
        )
        beam._dt.array_local += 2 * t_rf

        simulation.run_simulation((beam,), n_turns=1)

        self.assertEqual(1, cavity_feedback.harmonic_index)
        self.assertEqual(
            profile.n_bins, len(cavity.calc_gap_voltage_with_feedbacks())
        )
