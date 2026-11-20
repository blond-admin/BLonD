import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import sympy
from matplotlib import pyplot as plt
from numpy import ndarray as NumpyArray
from scipy.constants import speed_of_light as c0

from blond import (
    BiGaussian,
    ConstantMagneticCycle,
    DriftSimple,
    MagneticCyclePerTurn,
    Ring,
    Simulation,
    StaticProfile,
    make_multibunch_beam,
    positron,
)
from blond.acc_math.analytic.hamilton import (
    calc_synchrotron_tune_single_harmonic,
)
from blond.acc_math.analytic.simple_math import (
    _assert_purely_real_or_imaginary,
)
from blond.acc_math.analytic.synchrotron_radiation.synchrotron_radiation_maths import (
    calculate_energy_loss_per_turn,
)
from blond.core.backends.backend import backend
from blond.core.base import DynamicParameter
from blond.core.beam.base import BeamBaseClass
from blond.core.beam.beams import Beam, ProbeBeam
from blond.core.beam.particle_types import ParticleType, lead_82, proton
from blond.core.reference_clock.reference_clock import ReferenceCoordinates
from blond.experimental import PooledInterpolationKick
from blond.generals.cupy_.no_cupy_import import copy_to_cpu
from blond.physics.feedbacks.base import (
    LocalFeedback,
)
from blond.physics.feedbacks.beam_feedback import BeamFeedbackBase
from blond.physics.feedbacks.cavity_feedback import (
    IQCavityFeedback,
)
from blond.physics.impedances.base import WakeField
from blond.physics.profiles_sparse import EquidistantMultiProfile
from blond.physics.rf_station import (
    ArbitraryRFWaveform,
    MultiHarmonicRFStation,
    SingleHarmonicRFStation,
)
from blond.testing.backend_testing import (
    ArrayLikeScan,
    BLonDTestCase,
    multi_backend_testcase,
)
from blond.testing.helpers import allclose_tolerances


def _fixed_total_energy_cycle(total_energy: float):
    """Minimal stand-in for a magnetic cycle returning a constant total energy.

    Used by headless RF-station tests whose beams carry hand-picked (often
    unphysical) reference energies that a real ``ConstantMagneticCycle`` would
    reject. ``headless(magnetic_cycle=...)`` only needs the
    ``get_target_total_energy`` interface.
    """
    return SimpleNamespace(get_target_total_energy=lambda **_: total_energy)


class TestRFStationBaseClass(BLonDTestCase):
    def setUp(self) -> None:
        self.beam = Mock(BeamBaseClass)
        self.beam.reference = Mock(ReferenceCoordinates)

        self.beam.particle_type = proton
        self.beam.reference.time = 0
        self.beam.reference.beta = 0.5
        self.beam.reference.velocity = self.beam.reference.beta * c0
        self.beam.reference.gamma = np.sqrt(1 - 0.25)  # beta**2
        self.beam.reference.total_energy = 938
        self.beam.dE = backend.linspace(
            -1e6, 1e6, 10, dtype=backend.float
        )  # delta E
        # in eV
        self.beam.dt = backend.linspace(
            -1e-6, 1e-6, 10, dtype=backend.float
        )  # delta t
        # in s
        self.beam.read_partial_dt.return_value = self.beam.dt
        self.beam.read_partial_dt.return_value = self.beam.dt
        self.beam.write_partial_dE.return_value = self.beam.dE
        self.beam.signed_charge_with_direction.return_value = proton._charge

        self.beam.n_macroparticles_partial.return_value = len(self.beam.dE)

    def test_init_of_feedbacks(self):
        # default init
        SingleHarmonicRFStation(
            section_index=1,
            local_wakefield=None,
            beam_feedback=None,
            cavity_feedback=None,
        )
        prof = StaticProfile.from_cutoff(0, 1e-9, 3e9)
        beam_feedback_good = Mock(spec=BeamFeedbackBase)

        SingleHarmonicRFStation(
            section_index=1,
            local_wakefield=None,
            beam_feedback=beam_feedback_good,
            cavity_feedback=None,
        )
        with self.assertRaises(TypeError):
            SingleHarmonicRFStation(
                section_index=1,
                local_wakefield=None,
                beam_feedback=prof,
                cavity_feedback=None,
            )

        cavity_feedback_good = Mock(spec=LocalFeedback)
        cavity_feedback_good.relative_amplitude_correction = None

        mhc = MultiHarmonicRFStation.headless(
            section_index=1,
            voltage=np.array([1]),
            harmonic=np.array([1]),
            phi_rf=np.array([1]),
            main_harmonic_idx=0,
            circumference=1,
            beam_reference_beta=1,
            cavity_feedback=cavity_feedback_good,
        )
        cavity_feedback_good._parent_rf_station = None  # reset
        # TODO: remove this, once cavity feedback setup is fixed
        MultiHarmonicRFStation(
            section_index=1,
            local_wakefield=None,
            main_harmonic_idx=0,
            n_harmonics=1,
            voltage=np.array([1]),
            harmonic=np.array([1]),
            phi_rf=np.array([1]),
            cavity_feedback=[
                cavity_feedback_good,
            ],
        )
        with self.assertRaises(TypeError):
            SingleHarmonicRFStation(
                section_index=1,
                local_wakefield=None,
                cavity_feedback=[
                    prof,
                ],
            )

    def test_raising_error_setters_omega_rf_phi_rf(self):
        shc = SingleHarmonicRFStation(
            section_index=1,
            local_wakefield=None,
            beam_feedback=None,
            cavity_feedback=None,
        )
        with self.assertRaisesRegex(AttributeError, "`omega_rf` can not be"):
            shc.omega_rf = 0
        with self.assertRaisesRegex(AttributeError, "`phi_rf` can not be"):
            shc.phi_rf = 0

    def test__get_gap_voltage_per_harmonic(self):
        def calc_rf_waveform(
            _time_arr, _omega, _phi, _voltage, _v_corr=1, _phi_corr=0
        ) -> NumpyArray:
            return (
                _voltage
                * _v_corr
                * np.sin(_omega * _time_arr + _phi + _phi_corr)
            )

        ts = np.linspace(0, 20, 100)
        phi_rf = np.array([0, 1, 2, 3])
        omega_rf = np.array([4, 5, 6, 7])
        voltage = np.array([10, 20, 30, 40])
        harmonic_index = np.array([0, 1, 2, 3])

        mhc = MultiHarmonicRFStation(
            voltage=voltage,
            n_harmonics=len(harmonic_index),
            phi_rf=phi_rf,
            main_harmonic_idx=0,
            harmonic=np.ones(len(harmonic_index)),
        )
        mhc.omega_rf_design = omega_rf

        for harm_ind in harmonic_index:
            desired = calc_rf_waveform(
                ts,
                omega_rf[harm_ind],
                phi_rf[harm_ind],
                voltage[harm_ind],
            )
            np.testing.assert_allclose(
                copy_to_cpu(mhc._get_gap_voltage_per_harmonic(ts, harm_ind)),
                copy_to_cpu(desired),
                **allclose_tolerances(desired),
            )

        cav_fb_0 = Mock(spec=LocalFeedback)
        cav_fb_0.relative_amplitude_correction = np.ones(len(ts)) * 5
        cav_fb_0.phase_correction = np.arange(0.1, 0.7, 100)
        cav_fb_2 = Mock(spec=LocalFeedback)
        cav_fb_2.relative_amplitude_correction = np.ones(len(ts)) * 10
        cav_fb_2.phase_correction = np.arange(0.7, 1.7, len(ts))
        mhc.cavity_feedback_list = [cav_fb_0, None, cav_fb_2, None]
        cav_fb_0.profile = Mock(spec=StaticProfile)
        cav_fb_0.profile.n_bins = len(ts)
        cav_fb_0.profile.hist_x = ts

        sol = calc_rf_waveform(
            ts,
            omega_rf[0],
            phi_rf[0],
            voltage[0],
            _v_corr=np.ones(len(ts)) * 5,
            _phi_corr=np.arange(0.1, 0.7, 100),
        )
        sol += calc_rf_waveform(
            ts,
            omega_rf[2],
            phi_rf[2],
            voltage[2],
            _v_corr=np.ones(len(ts)) * 10,
            _phi_corr=np.arange(0.7, 1.7, 100),
        )
        for harm_ind in [1, 3]:
            sol += calc_rf_waveform(
                ts, omega_rf[harm_ind], phi_rf[harm_ind], voltage[harm_ind]
            )

        np.testing.assert_allclose(
            copy_to_cpu(mhc.calc_gap_voltage_with_feedbacks()),
            sol,
            **allclose_tolerances(sol),
        )

        with self.assertRaisesRegex(
            ValueError, "If no `harmonic_index` is provided"
        ):
            mhc._get_gap_voltage_per_harmonic(ts=ts)

    def test_gap_voltage_with_feedback_not_on_first_harmonic(self):
        ts = np.linspace(0, 20, 100)
        voltage = np.array([10.0, 20.0, 30.0])
        phi_rf = np.array([0.0, 1.0, 2.0])
        omega_rf = np.array([4.0, 5.0, 6.0])
        mhc = MultiHarmonicRFStation(
            voltage=voltage,
            n_harmonics=3,
            phi_rf=phi_rf,
            main_harmonic_idx=0,
            harmonic=np.ones(3),
        )
        mhc.omega_rf_design = omega_rf

        profile = Mock(spec=StaticProfile)
        profile.n_bins = len(ts)
        profile.hist_x = ts
        cav_fb_1 = Mock(spec=LocalFeedback)
        cav_fb_1.profile = profile
        cav_fb_1.relative_amplitude_correction = np.full(len(ts), 2.0)
        cav_fb_1.phase_correction = np.full(len(ts), 0.3)
        # Slot 0 is empty: the profile has to come from harmonic 1
        mhc.cavity_feedback_list = [None, cav_fb_1, None]

        expected = (
            voltage[0] * np.sin(omega_rf[0] * ts + phi_rf[0])
            + voltage[1] * 2.0 * np.sin(omega_rf[1] * ts + phi_rf[1] + 0.3)
            + voltage[2] * np.sin(omega_rf[2] * ts + phi_rf[2])
        )
        np.testing.assert_allclose(
            copy_to_cpu(mhc.calc_gap_voltage_with_feedbacks()),
            expected,
            **allclose_tolerances(expected),
        )

    @staticmethod
    def _feedback_on_profile(profile):
        cavity_feedback = Mock(spec=LocalFeedback)
        cavity_feedback.profile = profile
        cavity_feedback.relative_amplitude_correction = None
        return cavity_feedback

    def test_attach_feedbacks_on_different_profiles_raises(self):
        mhc = MultiHarmonicRFStation(
            voltage=np.array([6e6, 1e6]),
            harmonic=np.array([25000, 50000]),
            n_harmonics=2,
            main_harmonic_idx=0,
            phi_rf=np.array([0, 0]),
        )
        feedback_a = self._feedback_on_profile(Mock(spec=StaticProfile))
        feedback_b = self._feedback_on_profile(Mock(spec=StaticProfile))

        with self.assertRaisesRegex(ValueError, "same profile"):
            mhc.attach_cavity_feedback([feedback_a, feedback_b])

        mhc.attach_cavity_feedback(feedback_a, harmonic_index=0)
        with self.assertRaisesRegex(ValueError, "same profile"):
            mhc.attach_cavity_feedback(feedback_b, harmonic_index=1)

    def test_attach_feedbacks_on_same_profile(self):
        mhc = MultiHarmonicRFStation(
            voltage=np.array([6e6, 1e6]),
            harmonic=np.array([25000, 50000]),
            n_harmonics=2,
            main_harmonic_idx=0,
            phi_rf=np.array([0, 0]),
        )
        profile = Mock(spec=StaticProfile)
        feedback_a = self._feedback_on_profile(profile)
        feedback_b = self._feedback_on_profile(profile)

        mhc.attach_cavity_feedback(feedback_a, harmonic_index=0)
        mhc.attach_cavity_feedback(feedback_b, harmonic_index=1)
        self.assertIs(feedback_b, mhc.cavity_feedback_list[1])

        # Replacing the only feedback with one on another profile is fine
        feedback_c = self._feedback_on_profile(Mock(spec=StaticProfile))
        mhc.attach_cavity_feedback([None, feedback_c])
        self.assertIs(feedback_c, mhc.cavity_feedback_list[1])

    def test_attach_list_without_feedbacks_detaches_all(self):
        mhc = MultiHarmonicRFStation(
            voltage=np.array([6e6, 1e6]),
            harmonic=np.array([25000, 50000]),
            n_harmonics=2,
            main_harmonic_idx=0,
            phi_rf=np.array([0, 0]),
        )
        mhc.attach_cavity_feedback(
            self._feedback_on_profile(Mock(spec=StaticProfile)),
            harmonic_index=0,
        )

        # No profile to compare, so the profile check has nothing to reject
        with self.assertWarnsRegex(UserWarning, "overridden"):
            mhc.attach_cavity_feedback([None, None])

        self.assertEqual([None, None], mhc.cavity_feedback_list)
        self.assertFalse(mhc.any_feedback_not_none)

    def test_attach_cavity_feedback(self):
        cavity_feedback_good = Mock(spec=LocalFeedback)
        cavity_feedback_good.relative_amplitude_correction = None

        mhc = MultiHarmonicRFStation(
            section_index=1,
            local_wakefield=None,
            voltage=np.array([6e6]),
            harmonic=np.array([25000]),
            n_harmonics=1,
            main_harmonic_idx=0,
            phi_rf=np.array([0]),
        )
        mhc.attach_cavity_feedback(cavity_feedback_good)

        self.assertIs(
            cavity_feedback_good, mhc.get_main_harmonic_cavity_feedback()
        )

        mhc = MultiHarmonicRFStation(
            section_index=1,
            local_wakefield=None,
            voltage=np.array([6e6, 6e6]),
            harmonic=np.array([25000, 2]),
            n_harmonics=2,
            main_harmonic_idx=0,
            phi_rf=np.array([0, 2]),
        )
        with self.assertRaisesRegex(
            ValueError,
            "If a single feedback is provided, "
            "the harmonic_index needs to be provided as well",
        ):
            mhc.attach_cavity_feedback(cavity_feedback_good)
        mhc.attach_cavity_feedback(cavity_feedback_good, 0)
        assert mhc.any_feedback_not_none
        assert mhc.cavity_feedback_list[1] is None
        mhc.attach_cavity_feedback(cavity_feedback_good, 1)
        assert mhc.any_feedback_not_none
        with self.assertRaisesRegex(
            ValueError, "must be less than the number of RF stations."
        ):
            mhc.attach_cavity_feedback(cavity_feedback_good, 2)

        mhc = MultiHarmonicRFStation(
            section_index=1,
            local_wakefield=None,
            voltage=np.array([6e6, 6e6]),
            harmonic=np.array([25000, 2]),
            n_harmonics=2,
            main_harmonic_idx=0,
            phi_rf=np.array([0, 2]),
        )
        with self.assertRaisesRegex(TypeError, "Invalid input type"):
            mhc.attach_cavity_feedback(Mock("not_a_fdbk"))

        with self.assertRaisesRegex(ValueError, "incorrect length"):
            mhc.attach_cavity_feedback([cavity_feedback_good, None, None], 0)

        with self.assertWarnsRegex(UserWarning, "will be ignored"):
            mhc.attach_cavity_feedback([cavity_feedback_good, None], 0)
        with self.assertWarnsRegex(UserWarning, "are being overridden"):
            mhc.attach_cavity_feedback([cavity_feedback_good, None], 0)

    def test_single_cavity_feedback_allowed(self):
        self.track_called = False

        def dummy_track(beam: BeamBaseClass):
            self.track_called = True

        prof = StaticProfile.from_cutoff(0, 1e-9, 3e9)

        cavity_feedback_good = Mock(spec=LocalFeedback)
        cavity_feedback_good.track = dummy_track
        cavity_feedback_good.profile = prof
        cavity_feedback_good.phase_correction = 0
        cavity_feedback_good.relative_amplitude_correction = 0

        mhc = SingleHarmonicRFStation(
            section_index=1,
            local_wakefield=None,
            voltage=6e6,
            harmonic=25000,
            phi_rf=0,
            cavity_feedback=cavity_feedback_good,
        )

        self.assertIs(
            cavity_feedback_good, mhc.get_main_harmonic_cavity_feedback()
        )

        mhc._turn_counter = 1
        ring = Mock(Ring)
        mhc._ring = ring
        mhc._ring.circumference = 456

        simulation = Mock(Simulation)
        simulation.turn_counter = DynamicParameter(1)
        simulation.ring.circumference = 456
        simulation.ring.section_lengths = np.array(
            [simulation.ring.circumference]
        )
        simulation.magnetic_cycle = Mock(ConstantMagneticCycle)
        simulation.magnetic_cycle.get_target_total_energy.return_value = 1.0

        self.beam.ratio = 0.01

        mhc.on_init_simulation(simulation=simulation)
        mhc.on_run_simulation(
            simulation=simulation,
            beam=self.beam,
            n_turns=100,
        )
        cavity_feedback_good.on_run_simulation(
            simulation=simulation,
            beam=self.beam,
            n_turns=100,
        )

        mhc.track(beam=self.beam)

        self.assertTrue(self.track_called)

    def test_single_cavity_feedbacks_allowed_mhc(self):
        self.track_called = False

        def dummy_track(beam: BeamBaseClass):
            self.track_called = True

        prof = StaticProfile.from_cutoff(0, 1e-9, 3e9)

        cavity_feedback_good = Mock(spec=LocalFeedback)
        cavity_feedback_good.track = dummy_track
        cavity_feedback_good.profile = prof
        cavity_feedback_good.phase_correction = 0
        cavity_feedback_good.relative_amplitude_correction = 0

        mhc = MultiHarmonicRFStation(
            section_index=1,
            local_wakefield=None,
            voltage=np.array([6e6]),
            harmonic=np.array([25000]),
            n_harmonics=1,
            main_harmonic_idx=0,
            phi_rf=np.array([0]),
            cavity_feedback=cavity_feedback_good,
        )

        mhc._turn_counter = 1
        ring = Mock(Ring)
        mhc._ring = ring
        mhc._ring.circumference = 456

        simulation = Mock(Simulation)
        simulation.turn_counter = DynamicParameter(1)
        simulation.ring.circumference = 456
        simulation.ring.section_lengths = np.array(
            [simulation.ring.circumference]
        )
        simulation.magnetic_cycle = Mock(ConstantMagneticCycle)
        simulation.magnetic_cycle.get_target_total_energy.return_value = 1.0

        self.beam.ratio = 0.01

        mhc.on_init_simulation(simulation=simulation)
        mhc.on_run_simulation(
            simulation=simulation,
            beam=self.beam,
            n_turns=100,
        )
        cavity_feedback_good.on_run_simulation(
            simulation=simulation,
            beam=self.beam,
            n_turns=100,
        )

        mhc.track(beam=self.beam)

        self.assertTrue(self.track_called)

    def test_track_with_feedbacks(self):
        SingleHarmonicRFStation(
            section_index=1,
            local_wakefield=None,
            beam_feedback=None,
            cavity_feedback=None,
        )
        # prof = StaticProfile.from_cutoff(0, 1e-9, 3e9)
        beam_feedback_good = Mock(spec=BeamFeedbackBase)
        cavity_feedback_good = Mock(spec=IQCavityFeedback)
        cavity_feedback_good.info_string.return_value = (
            "Unnamed-LocalFeedback-000"
        )

        # TODO: remove this, once cavity feedback setup is fixed
        mhc_feedbacks = MultiHarmonicRFStation(
            section_index=1,
            local_wakefield=None,
            main_harmonic_idx=0,
            n_harmonics=1,
            voltage=np.array([1]),
            phi_rf=np.array([1]),
            harmonic=np.array([1]),
            cavity_feedback=[
                cavity_feedback_good,
            ],
            beam_feedback=beam_feedback_good,
        )

        simulation = Mock(Simulation)
        simulation.turn_counter = DynamicParameter(1)
        simulation.ring.circumference = 456
        simulation.ring.section_lengths = np.array(
            [simulation.ring.circumference]
        )

        mhc_feedbacks.on_init_simulation(simulation=simulation)
        mhc_feedbacks.on_run_simulation(
            simulation=simulation,
            beam=self.beam,
            n_turns=100,
        )

        with self.assertRaises(TypeError):
            mhc_feedbacks.track(beam=self.beam)

            cavity_feedback_good.track.assert_called_once()

        info_str = mhc_feedbacks.info_string()
        assert "Feedback" in info_str
        # TODO: here a test should be added which checks for the correct ordering of the calls with Mocks

    def test_with_wakefields(self):
        wf = Mock(WakeField)
        shc = SingleHarmonicRFStation.headless(
            section_index=0,
            harmonic=1,
            voltage=1,
            phi_rf=1,
            circumference=456,
            beam_reference_beta=self.beam.reference.beta,
            local_wakefield=wf,
        )
        # With ``magnetic_cycle=None`` no reference-energy update is performed,
        # but the local wakefield must still be tracked.
        shc.track(beam=self.beam)
        wf.track.assert_called_once()

    def test_track_reference_without_magnetic_cycle_returns_zero(self):
        # A headless station with ``magnetic_cycle=None`` (e.g. when an
        # external code such as xsuite owns the reference) leaves the
        # reference untouched and applies no acceleration kick.
        shc = SingleHarmonicRFStation.headless(
            section_index=0,
            harmonic=1,
            voltage=1,
            phi_rf=1,
            circumference=456,
            beam_reference_beta=self.beam.reference.beta,
            magnetic_cycle=None,
        )
        original_total_energy = self.beam.reference.total_energy
        reference_energy_change = shc.track_reference(
            reference=self.beam.reference
        )
        self.assertEqual(reference_energy_change, 0.0)
        self.assertEqual(
            self.beam.reference.total_energy, original_total_energy
        )

    def test_calc_phi_s_main_harmonic_without_magnetic_cycle_raises(self):
        # The synchronous phase requires an energy program; a headless station
        # created without one (``magnetic_cycle=None``) must raise rather than
        # silently return a meaningless value.
        shc = SingleHarmonicRFStation.headless(
            section_index=0,
            harmonic=1,
            voltage=1,
            phi_rf=1,
            circumference=456,
            beam_reference_beta=self.beam.reference.beta,
            magnetic_cycle=None,
        )
        with self.assertRaisesRegex(ValueError, "magnetic_cycle"):
            shc.calc_phi_s_main_harmonic(beam=self.beam)

    def test_tune_main_harmonic(self):
        mhc = MultiHarmonicRFStation(
            section_index=1,
            local_wakefield=None,
            voltage=np.array([2 * np.pi * 1e6, 6e6]),
            harmonic=np.array([1, 2]),
            n_harmonics=2,
            main_harmonic_idx=0,
            phi_rf=np.array([0, 2]),
        )
        ring = Mock(spec=Ring)
        mhc._ring = ring
        mhc._ring.calc_average_eta_0.return_value = 1

        def phi_s(beam):
            return np.pi / 2

        mhc.calc_phi_s_main_harmonic = phi_s

        beam = Mock(spec=BeamBaseClass)
        beam.particle_type = Mock(spec=ParticleType)
        beam.particle_type.charge = 2
        beam.reference = Mock(spec=ReferenceCoordinates)
        beam.reference.beta = 1
        beam.reference.total_energy = 1e6
        self.assertAlmostEqual(
            mhc.calc_synchrotron_tune_main_harmonic(beam),
            calc_synchrotron_tune_single_harmonic(
                charge=2,
                voltage=2 * np.pi * 1e6,
                beta=1,
                energy=1e6,
                phi_s=np.pi / 2,
                harmonic=1,
                eta_0=1,
            ),
        )

        mhc = MultiHarmonicRFStation(
            section_index=1,
            local_wakefield=None,
            voltage=np.array([2 * np.pi * 1e6, 6e6]),
            harmonic=np.array([1, 2]),
            n_harmonics=2,
            main_harmonic_idx=0,
            phi_rf=np.array([0, 2]),
        )
        ring = Mock(spec=Ring)
        mhc._ring = ring
        mhc._ring.calc_average_eta_0.return_value = 1

        def phi_s(beam):
            return 0

        mhc.calc_phi_s_main_harmonic = phi_s
        self.assertEqual(
            mhc.calc_synchrotron_tune_main_harmonic(beam), np.sqrt(2)
        )

        mhc = MultiHarmonicRFStation(
            section_index=1,
            local_wakefield=None,
            voltage=np.array([6e6, 9e6]),
            harmonic=np.array([35640, 2]),
            n_harmonics=2,
            main_harmonic_idx=0,
            phi_rf=np.array([0, 2]),
        )
        alpha = 1 / 55.759505**2
        gamma = 450e9 / proton.mass
        eta = alpha - (1 / (gamma**2))
        ring = Mock(spec=Ring)
        mhc._ring = ring
        mhc._ring.calc_average_eta_0.return_value = eta

        def phi_s(beam):
            return 0

        mhc.calc_phi_s_main_harmonic = phi_s

        beam = Mock(spec=BeamBaseClass)
        beam.particle_type = Mock(spec=ParticleType)
        beam.particle_type.charge = 1
        beam.reference = Mock(spec=ReferenceCoordinates)
        beam.reference.beta = 1
        beam.reference.total_energy = 450e9
        self.assertAlmostEqual(
            mhc.calc_synchrotron_tune_main_harmonic(beam), 0.00489862554460765
        )

        self.assertEqual(
            calc_synchrotron_tune_single_harmonic(
                2, 2 * np.pi * 1e6, 1, 1e6, 0, 1, 1
            ),
            np.sqrt(2),
        )
        self.assertAlmostEqual(
            calc_synchrotron_tune_single_harmonic(
                2, 2 * np.pi * 1e6, 1, 1e6, np.pi / 2, 1, 1
            ),
            0,
        )

        # LHC flat bottom
        alpha = 1 / 55.759505**2
        gamma = 450e9 / proton.mass
        eta = alpha - (1 / (gamma**2))
        self.assertEqual(
            calc_synchrotron_tune_single_harmonic(
                1, 6e6, 1, 450e9, 0, 35640, eta
            ),
            0.00489862554460765,
        )


class TestCallables(BLonDTestCase):
    def test_valid_purely_real_or_imaginary(self):
        """Test that purely real, purely imaginary, and zero pass."""
        for val in [5 + 0j, 0 + 3j, 0j]:
            _assert_purely_real_or_imaginary(val)  # Should not raise

    def test_invalid_purely_real_or_imaginary(self):
        with self.assertRaises(ValueError):
            _assert_purely_real_or_imaginary(5 + 1j)  # Should  raise

    def test_invalid_purely_real_or_imaginary_array(self):
        _assert_purely_real_or_imaginary(np.array([1, 1j, 1]))
        _assert_purely_real_or_imaginary(np.array([1, 1, 1]))
        _assert_purely_real_or_imaginary(np.array([1j, 1j, 1j]))
        with self.assertRaises(ValueError):
            _assert_purely_real_or_imaginary(
                np.array([1j, 1j + 1, 1j])
            )  # Should  raise

    @pytest.mark.cupy
    def test_invalid_purely_real_or_imaginary_array_cupy(self):
        try:
            import cupy as cp  # type: ignore
        except ImportError as exc:
            # skip test if GPU is not available
            self.skipTest(str(exc))
        _assert_purely_real_or_imaginary(cp.array([1, 1j, 1]))
        _assert_purely_real_or_imaginary(cp.array([1, 1, 1]))
        _assert_purely_real_or_imaginary(cp.array([1j, 1j, 1j]))
        with self.assertRaises(ValueError):
            _assert_purely_real_or_imaginary(
                cp.array([1j, 1j + 1, 1j])
            )  # Should  raise


class TestMultiHarmonicCavity(BLonDTestCase):
    def setUp(self) -> None:
        self.beam = Beam(particle_type=proton, intensity=1)
        self.beam.setup_beam(
            dt=np.linspace(-1e-6, 1e-6, 10),
            dE=np.linspace(-1e6, 1e6, 10),
            reference_total_energy=42e9,
            reference_time=0,
        )

        self.multi_harmonic_cavity = MultiHarmonicRFStation.headless(
            section_index=0,
            voltage=np.array([1e6, 2e6], dtype=float),
            phi_rf=np.array([0.1 * np.pi, np.pi], dtype=float),
            harmonic=np.array([1, 5], dtype=float),
            circumference=456,
            local_wakefield=None,
            cavity_feedback=None,
            magnetic_cycle=_fixed_total_energy_cycle(43e9),
            main_harmonic_idx=0,
            beam_reference_beta=1,
        )
        self.multi_harmonic_cavity._ring.section_lengths = [1, 2, 3]

    def test___init__(self):
        pass  # calls __init__ in  self.setUp

    def test_delayed_kick_with_feedback_requires_time_axis(self):
        cavity_feedback = Mock(spec=LocalFeedback)
        cavity_feedback.relative_amplitude_correction = None
        with self.assertRaises(AssertionError):
            MultiHarmonicRFStation.headless(
                section_index=0,
                voltage=np.array([1e6], dtype=float),
                phi_rf=np.array([0.1 * np.pi], dtype=float),
                harmonic=np.array([1], dtype=float),
                circumference=456,
                local_wakefield=None,
                cavity_feedback=cavity_feedback,  # trigger
                main_harmonic_idx=0,
                beam_reference_beta=1,
                delayed_kick=Mock(PooledInterpolationKick),  # trigger
                # trigger because it shouldn't coexist with cavity feedback
                delayed_kick_time_axis=np.linspace(1, 2, 10),
            )

    def test_delayed_kick_without_feedback_list_requires_time_axis2(self):
        with self.assertRaises(
            AssertionError,
        ):
            self.multi_harmonic_cavity = MultiHarmonicRFStation.headless(
                section_index=0,
                voltage=np.array([1e6, 2e6], dtype=float),
                phi_rf=np.array([0.1 * np.pi, np.pi], dtype=float),
                harmonic=np.array([1, 5], dtype=float),
                circumference=456,
                local_wakefield=None,
                cavity_feedback=None,
                main_harmonic_idx=0,
                beam_reference_beta=1,
                delayed_kick=Mock(PooledInterpolationKick),
                delayed_kick_time_axis=None,  # trigger Exception
            )

    def test_delayed_kick_registers(self):
        delayed_kick_mock = Mock(PooledInterpolationKick)
        multi_harmonic_cavity = MultiHarmonicRFStation.headless(
            section_index=0,
            voltage=np.array([1e6, 2e6], dtype=float),
            phi_rf=np.array([0.1 * np.pi, np.pi], dtype=float),
            harmonic=np.array([1, 5], dtype=float),
            circumference=456,
            local_wakefield=None,
            cavity_feedback=None,
            main_harmonic_idx=0,
            beam_reference_beta=1,
            delayed_kick=delayed_kick_mock,
            delayed_kick_time_axis=np.linspace(1, 2, 10),  # trigger Exception
        )
        multi_harmonic_cavity.track(self.beam)
        self.assertTrue(delayed_kick_mock.register.called)

    def test_delayed_kick_with_feedback(self):
        delayed_kick_mock = Mock(PooledInterpolationKick)
        cavity_feedback = Mock(spec=LocalFeedback)
        cavity_feedback.profile = Mock(spec=StaticProfile)
        cavity_feedback.profile.n_bins = 10
        cavity_feedback.profile.hist_x = np.linspace(1, 2, 10)
        cavity_feedback.relative_amplitude_correction = np.linspace(1, 2, 10)
        cavity_feedback.phase_correction = np.linspace(1, 2, 10)
        multi_harmonic_cavity = MultiHarmonicRFStation.headless(
            section_index=0,
            voltage=np.array([1e6, 2e6], dtype=float),
            phi_rf=np.array([0.1 * np.pi, np.pi], dtype=float),
            harmonic=np.array([1, 5], dtype=float),
            circumference=456,
            local_wakefield=None,
            cavity_feedback=[cavity_feedback, None],
            main_harmonic_idx=0,
            beam_reference_beta=1,
            delayed_kick=delayed_kick_mock,
            delayed_kick_time_axis=None,
        )
        multi_harmonic_cavity.track(self.beam)
        self.assertTrue(delayed_kick_mock.register.called)

    def test_track_increments(self) -> None:
        self.multi_harmonic_cavity
        self.multi_harmonic_cavity.delta_omega_rf = (
            0.1 * self.multi_harmonic_cavity.omega_rf_design
        )
        phi_a = self.multi_harmonic_cavity.delta_phi_rf.copy()
        self.multi_harmonic_cavity.track(beam=self.beam)
        phi_b = self.multi_harmonic_cavity.delta_phi_rf.copy()
        self.multi_harmonic_cavity.track(beam=self.beam)
        phi_c = self.multi_harmonic_cavity.delta_phi_rf.copy()
        print(phi_a, phi_b, phi_c)
        self.assertTrue(phi_a[0] == phi_b[0] < phi_c[0])
        # since the change will act on the next turn, the first two will be equivalent

    def test_track(self) -> None:
        self.multi_harmonic_cavity.track(beam=self.beam)

        self.assertEqual(self.beam.reference.total_energy, 43e9)  # incremented
        self.assertEqual(self.beam.reference.time, 0)  # unchanged

        # print(self.beam.dE.tolist())
        if backend.float == np.float32:
            raise TypeError("32 bit backends have been removed.")

        np.testing.assert_allclose(  # changer/ test pinned to some value
            copy_to_cpu(self.beam.dE.array_local),
            [
                -998427874.7069353,
                -1001709199.692548,
                -1003250553.902445,
                -1000077941.9734716,
                -998756362.8558929,
                -1000689535.1536587,
                -999802787.7970611,
                -997158604.9898542,
                -998907300.7153974,
                -1001912168.2723218,
            ],
            rtol=1e-12,
        )

        np.testing.assert_allclose(  # unchanged
            copy_to_cpu(self.beam.dt.array_local),
            np.linspace(-1e-6, 1e-6, 10),
        )

    def test_wrong_array(self) -> None:
        local_cav = MultiHarmonicRFStation(
            n_harmonics=2,
            main_harmonic_idx=0,
            voltage=np.array([1, 2]),
            phi_rf=np.array([3, 4]),
            harmonic=np.array([5, 6]),
        )
        np.testing.assert_allclose(
            copy_to_cpu(local_cav.voltage), np.array([1, 2])
        )
        np.testing.assert_allclose(
            copy_to_cpu(local_cav.phi_rf), np.array([3, 4])
        )
        np.testing.assert_allclose(
            copy_to_cpu(local_cav.harmonic), np.array([5, 6])
        )

        with self.assertRaises(ValueError):
            _ = MultiHarmonicRFStation(
                n_harmonics=2,
                main_harmonic_idx=0,
                voltage=np.array([1]),
                phi_rf=np.array([3, 4]),
                harmonic=np.array([5, 6]),
            )
        with self.assertRaises(ValueError):
            _ = MultiHarmonicRFStation(
                n_harmonics=2,
                main_harmonic_idx=0,
                voltage=np.array([1, 2]),
                phi_rf=np.array([3]),
                harmonic=np.array([5, 6]),
            )
        with self.assertRaises(ValueError):
            _ = MultiHarmonicRFStation(
                n_harmonics=2,
                main_harmonic_idx=0,
                voltage=np.array([1, 2]),
                phi_rf=np.array([3, 4]),
                harmonic=np.array([5]),
            )

    def test_on_init_simulation_fails(self) -> None:
        simulation = Mock(Simulation)
        simulation.turn_counter = DynamicParameter(0)
        with self.assertRaises(ValueError):
            self.multi_harmonic_cavity.voltage = None
            self.multi_harmonic_cavity.on_init_simulation(
                simulation=simulation
            )

    def test_general_getters(self) -> None:
        self.multi_harmonic_cavity._update_reference_based_attributes(
            reference=self.beam.reference
        )
        # TODO: Maybe better to use self.assertEqual here instead
        assert (
            self.multi_harmonic_cavity.get_main_harmonic()
            == self.multi_harmonic_cavity.harmonic[
                self.multi_harmonic_cavity.main_harmonic_idx
            ]
        )
        assert (
            self.multi_harmonic_cavity.get_main_harmonic_t_rf()
            == 2
            * np.pi
            / self.multi_harmonic_cavity.get_main_harmonic_omega_rf()
        )
        assert (
            self.multi_harmonic_cavity.get_main_harmonic_t_rf()
            == 2
            * np.pi
            / self.multi_harmonic_cavity.get_main_harmonic_omega_rf_design()
        )
        assert (
            self.multi_harmonic_cavity.calc_main_harmonic_t_rf(
                beam_beta=self.beam.reference.beta, ring_circumference=456
            )
            == self.multi_harmonic_cavity.get_main_harmonic_t_rf()
        )

        self.assertEqual(
            self.multi_harmonic_cavity.get_main_harmonic_phi_rf_design(),
            self.multi_harmonic_cavity.get_main_harmonic_phi_rf(),
        )

        self.multi_harmonic_cavity.cavity_feedback_list = [
            Mock(spec=LocalFeedback),
        ]
        with self.assertWarnsRegex(
            UserWarning,
            "`get_main_harmonic_voltage` returns unperturbed voltage",
        ):
            self.multi_harmonic_cavity.get_main_harmonic_voltage()

    def test_on_init_simulation_fails2(self) -> None:
        simulation = Mock(Simulation)
        simulation.turn_counter = DynamicParameter(0)
        with self.assertRaises(ValueError):
            self.multi_harmonic_cavity.phi_rf_design = None
            self.multi_harmonic_cavity.on_init_simulation(
                simulation=simulation
            )

    def test_on_init_simulation_fails3(self) -> None:
        simulation = Mock(Simulation)
        simulation.turn_counter = DynamicParameter(0)
        with self.assertRaises(ValueError):
            self.multi_harmonic_cavity.harmonic = None
            self.multi_harmonic_cavity.on_init_simulation(
                simulation=simulation
            )

    def test_info_string(self):
        self.multi_harmonic_cavity.info_string()  # just hope it executes.

    @pytest.mark.backend_mutation
    def test_interp_kick_single_harmonic(self):
        beam = ProbeBeam(
            particle_type=lead_82,
            dt=np.linspace(0, 1, 100),
            reference_total_energy=1e12,
        )
        rf_station_smooth = SingleHarmonicRFStation.headless(
            section_index=0,
            voltage=1e3,
            phi_rf=np.deg2rad(33),
            harmonic=5,
            circumference=123,
            beam_reference_beta=beam.reference.beta,
            local_wakefield=None,
            cavity_feedback=None,
            delayed_kick=None,
            delayed_kick_time_axis=None,
        )
        beam1_smooth = deepcopy(beam)
        rf_station_smooth.track(beam1_smooth)
        result_smooth = beam1_smooth.dE.copy_as_numpy()

        pool = PooledInterpolationKick()
        beam_interp = deepcopy(beam)
        rf_station_interp = SingleHarmonicRFStation.headless(
            section_index=0,
            voltage=1e3,
            phi_rf=np.deg2rad(33),
            harmonic=5,
            circumference=123,
            beam_reference_beta=beam.reference.beta,
            local_wakefield=None,
            cavity_feedback=None,
            delayed_kick=pool,
            delayed_kick_time_axis=beam_interp.dt.copy_as_numpy(),
        )
        rf_station_interp.track(beam_interp)
        pool.track(beam_interp)

        result_interp = beam_interp.dE.copy_as_numpy()
        offset = 2 * np.min(result_smooth)
        result_smooth += offset
        result_interp += offset
        DEV_PLOT = False
        if DEV_PLOT:
            plt.plot(result_smooth, "o", label="result_smooth")
            plt.plot(result_interp, "x", label="result_interp")
            plt.show()
        self.assertTrue(not np.any(np.isnan(result_smooth)))
        self.assertTrue(not np.any(np.isnan(result_interp)))
        np.testing.assert_allclose(
            result_smooth[:-1],
            result_interp[:-1],
            **allclose_tolerances(result_smooth[:-1], 1e-6),
            # FIXME
            #  this tolerance is so low because of the GPU
            #  backend. Reason unknown for now.
            #  Use `test_kick_interpolated_bug` to resolve this issue.
        )

    @pytest.mark.backend_mutation
    def test_interp_kick_multi_harmonic(self):
        beam = ProbeBeam(
            particle_type=lead_82,
            dt=np.linspace(0, 1, 100, dtype=backend.float),
            reference_total_energy=1e12,
        )
        rf_station_smooth = MultiHarmonicRFStation.headless(
            section_index=0,
            voltage=np.array([1e3, 2e3]),
            phi_rf=np.array([np.deg2rad(33), np.deg2rad(63)]),
            harmonic=np.array([5, 7.3]),
            circumference=123,
            main_harmonic_idx=1,
            beam_reference_beta=beam.reference.beta,
            local_wakefield=None,
            cavity_feedback=None,
            delayed_kick=None,
            delayed_kick_time_axis=None,
        )
        beam1_smooth = deepcopy(beam)
        rf_station_smooth.track(beam1_smooth)
        result_smooth = beam1_smooth.dE.copy_as_numpy()

        pool = PooledInterpolationKick()
        beam_interp = deepcopy(beam)
        rf_station_interp = MultiHarmonicRFStation.headless(
            section_index=0,
            voltage=np.array([1e3, 2e3]),
            phi_rf=np.array([np.deg2rad(33), np.deg2rad(63)]),
            harmonic=np.array([5, 7.3]),
            circumference=123,
            main_harmonic_idx=1,
            beam_reference_beta=beam.reference.beta,
            local_wakefield=None,
            cavity_feedback=None,
            delayed_kick=pool,
            delayed_kick_time_axis=beam_interp.dt.copy_as_numpy(),
        )
        rf_station_interp.track(beam_interp)
        pool.track(beam_interp)

        result_interp = beam_interp.dE.copy_as_numpy()
        offset = 2 * np.min(result_smooth)
        result_smooth += offset
        result_interp += offset
        DEV_PLOT = False
        if DEV_PLOT:
            plt.plot(result_smooth, "o", label="result_smooth")
            plt.plot(result_interp, "x", label="result_interp")
            plt.show()
        self.assertTrue(not np.any(np.isnan(result_smooth)))
        self.assertTrue(not np.any(np.isnan(result_interp)))

        np.testing.assert_allclose(
            result_smooth[:-1],
            result_interp[:-1],
            **allclose_tolerances(result_smooth[:-1], 1e-6),
            # FIXME
            #  this tolerance is so low because of the GPU
            #  backend. Reason unknown for now.
            #  Use `test_kick_interpolated_bug` to resolve this issue.
        )

    @multi_backend_testcase("Numpy64Bit", "Cupy64Bit")
    @pytest.mark.backend_mutation
    def test_compare_track_ham(self):
        """The tracker's dE change must equal ``-dH/d(dt)`` from
        ``get_hamilton_symbolic`` — by Hamilton's equation,
        ``Delta dE = -dH/d(dt)``.

        Exercised both with ``reference_energy_change == 0`` and with a
        non-zero acceleration to cover the ``Delta E_ref * dt`` term in
        the multi-harmonic Hamiltonian.
        """
        dt_s, q_s = sympy.symbols("dt q", real=True)

        for ref_energy_change in (-1e5, 0.0, 1e5):
            with self.subTest(reference_energy_change=ref_energy_change):
                beam = ProbeBeam(
                    dt=np.linspace(-5e-10, 5e-10, 11),
                    particle_type=proton,
                    reference_total_energy=1e9,
                )
                rf = MultiHarmonicRFStation.headless(
                    section_index=0,
                    voltage=np.array([1e6, 5e5]),
                    phi_rf=np.array([np.pi * 0.3, np.pi * 0.7]),
                    harmonic=np.array([10, 30]),
                    main_harmonic_idx=0,
                    circumference=2 * np.pi * 100.0,
                    magnetic_cycle=ConstantMagneticCycle(
                        reference_particle=proton,
                        value=beam.reference.total_energy + ref_energy_change,
                        in_unit="total energy",
                    ),
                    beam_reference_beta=beam.reference.beta,
                    local_wakefield=None,
                    cavity_feedback=None,
                    delayed_kick=None,
                    delayed_kick_time_axis=None,
                )
                dE_before = beam.dE.copy_as_numpy()
                dt_values = beam.dt.copy_as_numpy()

                rf.track(beam=beam)
                actual = beam.dE.copy_as_numpy() - dE_before

                dH_ddt = sympy.lambdify(
                    (dt_s, q_s),
                    sympy.diff(rf.get_hamilton_symbolic(), dt_s),
                    modules="numpy",
                )
                predicted = -dH_ddt(
                    dt_values, float(beam.signed_charge_with_direction())
                )

                np.testing.assert_allclose(actual, predicted, rtol=1e-12)

    def test_get_hamilton_symbolic_replace_symbols_false_keeps_rf_symbols(
        self,
    ):
        """With ``replace_symbols=False`` every harmonic's voltage, RF
        angular frequency and phase must stay as the free symbols
        ``V_j``, ``omega_j`` and ``phi_j``; resubstituting their numeric
        values must reproduce the ``replace_symbols=True`` Hamiltonian.
        """
        beam = ProbeBeam(
            dt=np.linspace(-5e-10, 5e-10, 11),
            particle_type=proton,
            reference_total_energy=1e9,
        )
        rf = MultiHarmonicRFStation.headless(
            section_index=0,
            voltage=np.array([1e6, 5e5]),
            phi_rf=np.array([np.pi * 0.3, np.pi * 0.7]),
            harmonic=np.array([10, 30]),
            main_harmonic_idx=0,
            circumference=2 * np.pi * 100.0,
            beam_reference_beta=beam.reference.beta,
            local_wakefield=None,
            cavity_feedback=None,
            delayed_kick=None,
            delayed_kick_time_axis=None,
        )
        # Populate ``_last_reference_energy_change`` used by the Hamiltonian.
        rf.track(beam=beam)

        ham_sym = rf.get_hamilton_symbolic(replace_symbols=False)
        free_names = {s.name for s in ham_sym.free_symbols}

        substitutions = {}
        for rf_idx in range(rf.n_rf):
            for name in (f"V_{rf_idx}", f"omega_{rf_idx}", f"phi_{rf_idx}"):
                self.assertIn(name, free_names)
            substitutions[sympy.Symbol(f"V_{rf_idx}")] = float(
                rf.voltage[rf_idx]
            )
            substitutions[sympy.Symbol(f"omega_{rf_idx}", positive=True)] = (
                float(rf.omega_rf_design[rf_idx])
            )
            substitutions[sympy.Symbol(f"phi_{rf_idx}", real=True)] = float(
                rf.phi_rf_design[rf_idx]
            )

        ham_num = rf.get_hamilton_symbolic(replace_symbols=True)
        self.assertEqual(
            sympy.simplify(ham_sym.subs(substitutions) - ham_num), 0
        )


class TestSingleHarmonicRFStation(BLonDTestCase):
    def setUp(self) -> None:
        self.beam = Beam(particle_type=proton, intensity=1)
        self.beam.setup_beam(
            dt=np.linspace(-1e-6, 1e-6, 10),
            dE=np.linspace(-1e6, 1e6, 10),
            reference_total_energy=42e9,
            reference_time=0,
        )

        self.single_harmonic_cavity = SingleHarmonicRFStation.headless(
            section_index=0,
            voltage=1e6,
            phi_rf=np.pi * 0.3,
            harmonic=3.5,
            circumference=456,
            local_wakefield=None,
            cavity_feedback=None,
            magnetic_cycle=_fixed_total_energy_cycle(43e9),
            beam_reference_beta=self.beam.reference.beta,
        )
        self.single_harmonic_cavity._ring.section_lengths = [1, 2, 3]

    def test___init__(self):
        pass  # calls __init__ in  self.setUp

    def test_delayed_kick_with_feedback_requires_time_axis(self):
        cavity_feedback = Mock(spec=LocalFeedback)
        cavity_feedback.relative_amplitude_correction = None
        with self.assertRaises(AssertionError):
            SingleHarmonicRFStation.headless(
                section_index=0,
                voltage=1e6,
                phi_rf=0.1 * np.pi,
                harmonic=1,
                circumference=456,
                local_wakefield=None,
                cavity_feedback=cavity_feedback,  # trigger
                beam_reference_beta=1,
                delayed_kick=Mock(PooledInterpolationKick),  # trigger
                # trigger because it shouldn't coexist with cavity feedback
                delayed_kick_time_axis=np.linspace(1, 2, 10),
            )

    def test_delayed_kick_without_feedback_list_requires_time_axis2(self):
        with self.assertRaises(
            AssertionError,
        ):
            self.multi_harmonic_cavity = SingleHarmonicRFStation.headless(
                section_index=0,
                voltage=1e6,
                phi_rf=0.1,
                harmonic=5,
                circumference=456,
                local_wakefield=None,
                cavity_feedback=None,
                beam_reference_beta=1,
                delayed_kick=Mock(PooledInterpolationKick),
                delayed_kick_time_axis=None,  # trigger Exception
            )

    def test_delayed_kick_registers(self):
        delayed_kick_mock = Mock(PooledInterpolationKick)
        multi_harmonic_cavity = SingleHarmonicRFStation.headless(
            section_index=0,
            voltage=1e6,
            phi_rf=0.1,
            harmonic=5,
            circumference=456,
            local_wakefield=None,
            cavity_feedback=None,
            beam_reference_beta=1,
            delayed_kick=delayed_kick_mock,
            delayed_kick_time_axis=np.linspace(1, 2, 10),  # trigger Exception
        )
        multi_harmonic_cavity.track(self.beam)
        self.assertTrue(delayed_kick_mock.register.called)

    def test_delayed_kick_with_feedback(self):
        delayed_kick_mock = Mock(PooledInterpolationKick)
        cavity_feedback = Mock(spec=LocalFeedback)
        cavity_feedback.profile = Mock(spec=StaticProfile)
        cavity_feedback.profile.n_bins = 10
        cavity_feedback.profile.hist_x = np.linspace(1, 2, 10)
        cavity_feedback.relative_amplitude_correction = np.linspace(1, 2, 10)
        cavity_feedback.phase_correction = np.linspace(1, 2, 10)
        multi_harmonic_cavity = SingleHarmonicRFStation.headless(
            section_index=0,
            voltage=1e6,
            phi_rf=0.1,
            harmonic=5,
            circumference=456,
            local_wakefield=None,
            cavity_feedback=cavity_feedback,
            beam_reference_beta=1,
            delayed_kick=delayed_kick_mock,
            delayed_kick_time_axis=None,
        )
        multi_harmonic_cavity.track(self.beam)
        self.assertTrue(delayed_kick_mock.register.called)

    def test_track(self) -> None:
        self.single_harmonic_cavity.track(beam=self.beam)

        self.assertEqual(43e9, self.beam.reference.total_energy)  # incremented
        self.assertEqual(self.beam.reference.time, 0)  # unchanged

        if backend.float == np.float32:
            raise TypeError("32 bit backends have been removed.")

        np.testing.assert_allclose(  # test pinned to some value
            copy_to_cpu(self.beam.dE.array_local),
            [
                -1001810728.4507133,
                -1000010276.6832198,
                -1001276020.3612214,
                -999663480.3189315,
                -1000727028.0066442,
                -999329964.7671833,
                -1000165824.2017127,
                -999007530.7009628,
                -999594723.8709637,
                -998693759.0866513,
            ],
            rtol=1e-12,
        )

        np.testing.assert_allclose(  # unchanged
            copy_to_cpu(self.beam.dt.array_local),
            np.linspace(-1e-6, 1e-6, 10),
        )

    def test_general_getters(self) -> None:
        self.single_harmonic_cavity._update_reference_based_attributes(
            reference=self.beam.reference
        )
        # TODO: Maybe better to use self.assertEqual here instead
        assert (
            self.single_harmonic_cavity.get_main_harmonic()
            == self.single_harmonic_cavity.harmonic
        )
        assert (
            self.single_harmonic_cavity.get_main_harmonic_t_rf()
            == 2 * np.pi / self.single_harmonic_cavity.omega_rf
        )
        assert (
            self.single_harmonic_cavity.get_main_harmonic_t_rf()
            == 2
            * np.pi
            / self.single_harmonic_cavity.get_main_harmonic_omega_rf_design()
        )
        assert (
            self.single_harmonic_cavity.calc_main_harmonic_t_rf(
                beam_beta=self.beam.reference.beta, ring_circumference=456
            )
            == self.single_harmonic_cavity.get_main_harmonic_t_rf()
        )
        self.single_harmonic_cavity.cavity_feedback_list = [
            Mock(spec=LocalFeedback),
        ]

        self.assertEqual(
            self.single_harmonic_cavity.get_main_harmonic_phi_rf_design(),
            self.single_harmonic_cavity.get_main_harmonic_phi_rf(),
        )

        with self.assertWarnsRegex(
            UserWarning,
            "`get_main_harmonic_voltage` returns unperturbed voltage",
        ):
            self.single_harmonic_cavity.get_main_harmonic_voltage()

    def test_on_init_simulation_fails(self) -> None:
        simulation = Mock(Simulation)
        simulation.turn_counter = DynamicParameter(0)
        with self.assertRaises(ValueError):
            self.single_harmonic_cavity.voltage = None
            self.single_harmonic_cavity.on_init_simulation(
                simulation=simulation
            )

    def test_on_init_simulation_fails2(self) -> None:
        simulation = Mock(Simulation)
        simulation.turn_counter = DynamicParameter(0)
        with self.assertRaises(ValueError):
            self.single_harmonic_cavity.phi_rf_design = None
            self.single_harmonic_cavity.on_init_simulation(
                simulation=simulation
            )

    def test_on_init_simulation_fails3(self) -> None:
        simulation = Mock(Simulation)
        simulation.turn_counter = DynamicParameter(0)
        with self.assertRaises(ValueError):
            self.single_harmonic_cavity.harmonic = None
            self.single_harmonic_cavity.on_init_simulation(
                simulation=simulation
            )

    def test_calculate_synchronous_phase_with_synchrotron_radiation(self):
        radiation_integrals = np.array(
            [
                0.646747216157,
                0.0005936549319,
                5.6814536525e-08,
                5.92870407301e-09,
                1.71368060083e-11,
            ]
        )
        shc = SingleHarmonicRFStation(
            section_index=0,
            harmonic=242400,
            voltage=51e6,
            phi_rf=0,
        )

        SR_ring = Ring(
            90.65874532 * 1e3,
            radiation_integrals=radiation_integrals,
        )
        drift1 = DriftSimple(
            orbit_length=90.65874532 * 1e3,
        )
        drift1.momentum_compaction_factor = 0.646747216157 / 90.65874532 / 1e3
        SR_ring.add_elements([drift1, shc])
        simulation = Simulation(
            SR_ring,
            MagneticCyclePerTurn(
                value_init=20e9,
                values_after_turn=np.linspace(20e9, 20e9, 1),
                reference_particle=positron,
                in_unit="total energy",
            ),
        )
        shc.on_init_simulation(simulation=simulation)

        positron_beam = Mock(BeamBaseClass)
        positron_beam.reference = Mock(ReferenceCoordinates)

        positron_beam.particle_type = positron
        positron_beam.reference.total_energy = 20e9
        positron_beam.reference.time = 0
        positron_beam.reference.gamma = 40000

        phi_s_calculated = shc.calc_phi_s_main_harmonic(beam=positron_beam)
        energy_loss_per_turn = calculate_energy_loss_per_turn(
            energy=20e9,
            radiation_integrals=radiation_integrals,
            particle_type=positron,
        )
        expected_energy_change = +energy_loss_per_turn
        expected_phi_s = np.pi - np.arcsin(expected_energy_change / 51e6)
        self.assertEqual(phi_s_calculated, expected_phi_s)

    @multi_backend_testcase("Numpy64Bit", "Cupy64Bit")
    @pytest.mark.backend_mutation
    def test_compare_track_ham(self):
        """The tracker's dE change must equal ``-dH/d(dt)`` from
        ``get_hamilton_symbolic`` — by Hamilton's equation,
        ``Delta dE = -dH/d(dt)``.

        We exercise both ``reference_energy_change == 0`` and
        ``reference_energy_change != 0`` to cover the acceleration term
        ``Delta E_ref * dt`` in the Hamiltonian.
        """
        import sympy

        from blond.core.beam.particle_types import proton

        dt_s, q_s = sympy.symbols("dt q", real=True)

        for ref_energy_change in (-1e5, 0.0, 1e5):
            with self.subTest(reference_energy_change=ref_energy_change):
                beam = ProbeBeam(
                    dt=np.linspace(-5e-10, 5e-10, 11),
                    particle_type=proton,
                    reference_total_energy=1e9,
                )
                rf = SingleHarmonicRFStation.headless(
                    section_index=0,
                    voltage=1e6,
                    phi_rf=np.pi * 0.3,
                    harmonic=10,
                    circumference=2 * np.pi * 100.0,
                    magnetic_cycle=ConstantMagneticCycle(
                        reference_particle=proton,
                        value=beam.reference.total_energy + ref_energy_change,
                        in_unit="total energy",
                    ),
                    beam_reference_beta=beam.reference.beta,
                    local_wakefield=None,
                    cavity_feedback=None,
                    delayed_kick=None,
                    delayed_kick_time_axis=None,
                )
                dE_before = beam.dE.copy_as_numpy()
                dt_values = beam.dt.copy_as_numpy()

                rf.track(beam=beam)
                actual = beam.dE.copy_as_numpy() - dE_before

                dH_ddt = sympy.lambdify(
                    (dt_s, q_s),
                    sympy.diff(rf.get_hamilton_symbolic(), dt_s),
                    modules="numpy",
                )
                predicted = -dH_ddt(
                    dt_values, float(beam.signed_charge_with_direction())
                )

                np.testing.assert_allclose(actual, predicted, rtol=1e-12)

    def test_get_hamilton_symbolic_replace_symbols_false_keeps_rf_symbols(
        self,
    ):
        """With ``replace_symbols=False`` the voltage, RF angular
        frequency and phase must stay as the free symbols ``V``,
        ``omega_rf`` and ``phi_rf``; resubstituting their numeric values
        must reproduce the ``replace_symbols=True`` Hamiltonian.
        """
        beam = ProbeBeam(
            dt=np.linspace(-5e-10, 5e-10, 11),
            particle_type=proton,
            reference_total_energy=1e9,
        )
        rf = SingleHarmonicRFStation.headless(
            section_index=0,
            voltage=1e6,
            phi_rf=np.pi * 0.3,
            harmonic=10,
            circumference=2 * np.pi * 100.0,
            beam_reference_beta=beam.reference.beta,
            local_wakefield=None,
            cavity_feedback=None,
            delayed_kick=None,
            delayed_kick_time_axis=None,
        )
        # Populate ``_last_reference_energy_change`` used by the Hamiltonian.
        rf.track(beam=beam)

        ham_sym = rf.get_hamilton_symbolic(replace_symbols=False)
        free_names = {s.name for s in ham_sym.free_symbols}
        for name in ("V", "omega_rf", "phi_rf"):
            self.assertIn(name, free_names)

        ham_num = rf.get_hamilton_symbolic(replace_symbols=True)
        resubstituted = ham_sym.subs(
            {
                sympy.Symbol("V"): float(rf.voltage),
                sympy.Symbol("omega_rf", positive=True): float(
                    rf.omega_rf_design
                ),
                sympy.Symbol("phi_rf", real=True): float(rf.phi_rf_design),
            }
        )
        self.assertEqual(sympy.simplify(resubstituted - ham_num), 0)


class TestCavityFeedbackSparseProfileIntegration(BLonDTestCase):
    @pytest.mark.backend_mutation
    @multi_backend_testcase("Numpy64Bit")
    @pytest.mark.skip(reason="CavityFeedbacks are currently being ported")
    def test_cavity_feedback_kick_with_gapped_filling_pattern_does_not_raise(
        self,
    ):
        # Real (non-mocked) `SingleHarmonicRFStation` with a real
        # `IQCavityFeedback` whose `.profile` is an
        # `EquidistantMultiProfile` with a genuine internal gap
        # (fill/fill/empty/empty, repeated -- not merely a shorter
        # contiguous run followed by trailing zeros). This exercises the
        # `any_feedback_not_none` branch of `_track`, i.e.
        # `time_axis = self.cavity_feedback_list[0].profile.hist_x`
        # followed by `_track_interp`, which previously passed the gapped
        # (non-uniform) `hist_x` straight into `kick_interpolated` with no
        # sparse metadata.
        #
        # Uses `multi_backend_testcase` (rather than a manual
        # `backend.change_backend(...)`) so the original active
        # backend is restored after the test, instead of leaking into
        # whichever test happens to run next.
        sync_momentum = 25.92e9  # [eV / c]
        harmonic = 4620

        ring = Ring(circumference=6911.56)
        magnetic_cycle = ConstantMagneticCycle(
            reference_particle=proton,
            value=sync_momentum,
            in_unit="momentum",
        )
        _bunch = Beam(intensity=1e10, particle_type=proton)
        drift = DriftSimple(
            momentum_compaction_factor=0.05,
            orbit_length=ring.circumference,
        )

        # Genuine internal gap: two filled buckets, two empty buckets,
        # repeated across the whole ring -- as opposed to one contiguous
        # run of filled buckets followed by zero-padding at the end.
        bucket_index = np.arange(harmonic)
        filling_pattern = (bucket_index % 4) < 2

        profile = EquidistantMultiProfile(
            filling_pattern=filling_pattern,
            bins_per_profile=2**8,
            offset=0,
        )
        cavity_feedback = IQCavityFeedback(
            profile=profile,
            n_cavities=1,
            n_periods_coarse=1,
        )

        rf_station = SingleHarmonicRFStation(
            harmonic=harmonic,
            voltage=0.9e6,
            phi_rf=0.31,
            cavity_feedback=cavity_feedback,
        )

        t_rf = (
            magnetic_cycle.get_t_rev_init(
                ring.circumference,
                particle_type=proton,
            )
            / harmonic
        )

        ring.add_elements((profile, rf_station, drift))
        sim = Simulation(
            ring=ring,
            magnetic_cycle=magnetic_cycle,
        )
        # `profile.hist_x` is only allocated once `on_init_simulation`
        # has run (triggered above by constructing `Simulation`); set
        # the feedback's correction arrays on the real, gapped time
        # axis rather than on the pre-init `None`.
        cavity_feedback.phase_correction = np.zeros_like(profile.hist_x)
        cavity_feedback.relative_voltage_correction = np.ones_like(
            profile.hist_x
        )

        sim.prepare_beam(
            preparation_routine=BiGaussian(
                sigma_dt=2e-9 / 4,
                seed=1,
                n_macroparticles=1e4,
            ),
            beam=_bunch,
        )

        beam = make_multibunch_beam(
            beam=_bunch,
            n_times=int(harmonic // 10),
            t_distance=t_rf * 10,
        )
        dE_before = beam.dE.copy_as_numpy()

        drift.orbit_length = 0.0
        sim.check_circumference = "ignore"
        sim.run_simulation(beams=beam, n_turns=1)

        dE_after = beam.dE.copy_as_numpy()
        self.assertFalse(
            np.allclose(dE_before, dE_after),
            "Expected the sparse-aware cavity feedback kick to change "
            "dE, but dE was unchanged.",
        )


class TestRFStationUnknownKwargs(BLonDTestCase):
    def test_single_harmonic_rejects_misspelled_kwarg(self):
        # `phi_rf_design` is the attribute name, the argument is `phi_rf`.
        # It used to be swallowed silently, leaving `phi_rf_design=None`.
        with self.assertRaises(TypeError):
            SingleHarmonicRFStation(
                harmonic=35640, voltage=6e6, phi_rf_design=0.0
            )

    def test_multi_harmonic_rejects_misspelled_kwarg(self):
        with self.assertRaises(TypeError):
            MultiHarmonicRFStation(
                n_harmonics=2,
                main_harmonic_idx=0,
                harmonic=np.array([1.0, 2.0]),
                voltage=np.array([1e6, 0.5e6]),
                phi_rf_design=np.array([0.0, np.pi]),
            )

    def test_multi_harmonic_accepts_valid_kwargs(self):
        rf_station = MultiHarmonicRFStation(
            n_harmonics=2,
            main_harmonic_idx=1,
            harmonic=np.array([1.0, 2.0]),
            voltage=np.array([1e6, 0.5e6]),
            phi_rf=np.array([0.0, np.pi]),
        )
        self.assertEqual(rf_station.main_harmonic_idx, 1)


class TestOmegaRfDesignFollowsReference(unittest.TestCase):
    """``omega_rf_design`` must rescale with the live reference each track.

    Headless stations (``magnetic_cycle=None``) are driven by an external
    loop (e.g. wrapped for xsuite, which feeds ``beam.reference`` from
    ``particles.energy0``): the only energy information they receive is the
    live reference, so ``track_reference`` refreshes the design omega from
    it on every call. A frozen omega would silently detune the RF during
    any ramp — the cross-code ramp comparisons run at 450 GeV where
    delta-beta/beta is ~1e-10 and would not catch it, hence this explicit
    low-energy pin (beta changes by ~25% between the two energies).
    """

    CIRCUMFERENCE = 2 * np.pi * 100.0
    E_LO = 1.5e9
    E_HI = 4.0e9

    @staticmethod
    def _beam_at(total_energy: float):
        from blond import Beam, proton

        beam = Beam(intensity=1.0, particle_type=proton)
        beam.setup_beam(
            dt=np.zeros(2),
            dE=np.zeros(2),
            reference_total_energy=total_energy,
        )
        return beam

    @staticmethod
    def _beta(total_energy: float) -> float:
        from blond import proton

        return float(np.sqrt(1.0 - (proton.mass / total_energy) ** 2))

    def _expected_omega(self, harmonic, total_energy: float):
        return (
            harmonic
            * 2.0
            * np.pi
            * self._beta(total_energy)
            * c0
            / self.CIRCUMFERENCE
        )

    def test_single_harmonic_omega_follows_reference_energy(self):
        from blond import SingleHarmonicRFStation

        rf = SingleHarmonicRFStation.headless(
            section_index=0,
            voltage=1e3,
            phi_rf=0.0,
            harmonic=7,
            circumference=self.CIRCUMFERENCE,
            beam_reference_beta=self._beta(self.E_LO),
            magnetic_cycle=None,
        )
        omega_init = float(rf.omega_rf_design)
        self.assertAlmostEqual(
            omega_init / self._expected_omega(7, self.E_LO), 1.0, places=12
        )

        rf.track(beam=self._beam_at(self.E_HI))
        omega_hi = float(rf.omega_rf_design)
        # Guards against a frozen omega: at these energies the design
        # frequency moves by ~25%, far beyond any tolerance.
        self.assertGreater(abs(omega_hi - omega_init), 1e6)
        self.assertAlmostEqual(
            omega_hi / self._expected_omega(7, self.E_HI), 1.0, places=12
        )

        # And back down: the refresh is per-track, not one-shot.
        rf.track(beam=self._beam_at(self.E_LO))
        self.assertAlmostEqual(
            float(rf.omega_rf_design) / omega_init, 1.0, places=12
        )

    def test_multi_harmonic_omega_follows_reference_energy(self):
        from blond import MultiHarmonicRFStation, copy_to_cpu

        harmonics = np.array([7.0, 14.0, 21.0])
        rf = MultiHarmonicRFStation.headless(
            section_index=0,
            voltage=np.array([1e3, 0.0, 0.0]),
            phi_rf=np.array([0.0, np.pi, 0.0]),
            harmonic=harmonics,
            circumference=self.CIRCUMFERENCE,
            main_harmonic_idx=0,
            beam_reference_beta=self._beta(self.E_LO),
            magnetic_cycle=None,
        )
        rf.track(beam=self._beam_at(self.E_HI))
        np.testing.assert_allclose(
            copy_to_cpu(rf.omega_rf_design),
            self._expected_omega(harmonics, self.E_HI),
            rtol=1e-12,
        )


class TestArbitraryRFWaveform(BLonDTestCase):
    def test_init(self):
        time = backend.linspace(0, 2e-6, 1024)
        waveform = backend.linspace(-5e3, 5e3, 1024)
        gain = 0.5

        arbitrary_waveform = ArbitraryRFWaveform(time, waveform, gain)

        np.testing.assert_array_equal(
            copy_to_cpu(time), copy_to_cpu(arbitrary_waveform.time)
        )
        np.testing.assert_array_equal(
            copy_to_cpu(waveform), copy_to_cpu(arbitrary_waveform.waveform)
        )
        self.assertEqual(gain, arbitrary_waveform.waveform_gain)

        with self.assertRaises(ValueError) as exc:
            ArbitraryRFWaveform([time], waveform)
        self.assertIn(
            "Both time and waveform must be 1 dimensional, but got "
            f"self.time.shape=(1, 1024) and self.waveform.shape=(1024,).",
            str(exc.exception),
        )

        with self.assertRaises(ValueError) as exc:
            ArbitraryRFWaveform(time, [waveform])
        self.assertIn(
            "Both time and waveform must be 1 dimensional, but got "
            f"self.time.shape=(1024,) and self.waveform.shape=(1, 1024).",
            str(exc.exception),
        )

        with self.assertRaises(ValueError) as exc:
            ArbitraryRFWaveform(time[1:], waveform)
        self.assertIn(
            "time and waveform array lengths must match, but they are 1023 and"
            " 1024 respectively.",
            str(exc.exception),
        )

    @multi_backend_testcase
    def test_track(self):

        beam = Beam(0, proton)
        beam.setup_beam(
            backend.linspace(0.1e-6, 1.9e-6, int(1e5)), backend.zeros(int(1e5))
        )

        time = backend.linspace(0, 2e-6, 1024)
        waveform = backend.linspace(-5e3, 5e3, 1024)
        gain = 0.5

        for inp_cast in ArrayLikeScan():
            arbitrary_waveform = ArbitraryRFWaveform(
                inp_cast(time), inp_cast(waveform), gain
            )
        arbitrary_waveform.track(beam)

        expected = backend.interp(beam.dt.array_local, time, waveform * gain)

        np.testing.assert_array_almost_equal(
            copy_to_cpu(beam.dE.array_local), copy_to_cpu(expected)
        )

    def test_discontinuous_and_descending_time(self):

        time = backend.as_backend_array(
            np.linspace(0, 1e-6, 1024).tolist()
            + np.linspace(3e-6, 4e-6, 1024).tolist()
        )
        waveform = backend.as_backend_array(
            backend.linspace(-5e3, 5e3, 1024).tolist() * 2
        )
        gain = 0.5
        with self.assertRaises(ValueError) as exc:
            ArbitraryRFWaveform(time, waveform, gain)
        self.assertIn(
            "Continuous time is required, but the bin spacing varies",
            str(exc.exception),
        )

        with self.assertRaises(ValueError) as exc:
            ArbitraryRFWaveform(time[::-1], waveform, gain)
        self.assertIn(
            "Time array must be strictly ascending.", str(exc.exception)
        )


if __name__ == "__main__":
    unittest.main()
