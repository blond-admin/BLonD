# coding: utf8
# Copyright 2014-2017 CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENCE.md.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""
Unittest for trackers.tracker.py

:Authors: **Konstantinos Iliakis**
"""

import time
import unittest
import warnings
from copy import deepcopy
from unittest import mock, skipIf

import numpy as np
import pytest


from blond.beam.beam import Beam, Proton
from blond.beam.distributions import bigaussian
from blond.beam.profile import (
    CutOptions,
    FitOptions,
    Profile,
    OtherSlicesOptions,
)
from blond.beam.sparse_profiles import (
    SparseBatch,
    SparseBucket,
    SparseBunch,
    SparseProfileBaseClass,
)
from blond.input_parameters.rf_parameters import RFStation
from blond.input_parameters.ring import Ring
from blond.llrf import cavity_loop_kernels
from blond.llrf.rf_modulation import PhaseModulation as PMod
from blond.trackers import tracker_kernels
from blond.trackers.tracker import RingAndRFTracker
from blond.utils import bmath

try:
    import cupy

    cupy_available = True
except ModuleNotFoundError:
    cupy_available = False


def orig_rf_volt_comp(tracker):
    """Function calculating the total, discretised RF voltage seen by the
    beam at a given turn. Requires a Profile object.

    """

    voltages = np.array([])
    omega_rf = np.array([])
    phi_rf = np.array([])

    for rf_system in range(tracker.rf_params.n_rf):
        voltages = np.append(
            voltages, tracker.rf_params.voltage[rf_system, tracker.counter[0]]
        )
        omega_rf = np.append(
            omega_rf, tracker.rf_params.omega_rf[rf_system, tracker.counter[0]]
        )
        phi_rf = np.append(
            phi_rf, tracker.rf_params.phi_rf[rf_system, tracker.counter[0]]
        )

    voltages = np.array(voltages, ndmin=2)
    omega_rf = np.array(omega_rf, ndmin=2)
    phi_rf = np.array(phi_rf, ndmin=2)

    # TODO: test with multiple harmonics, think about 800 MHz OTFB
    if tracker.cavityFB:
        if tracker.cavityFB[0]:
            rf_voltage = voltages[0, 0] * tracker.cavityFB[0].V_corr * np.sin(
                omega_rf[0, 0] * tracker.profile.bin_centers
                + phi_rf[0, 0]
                + tracker.cavityFB[0].phi_corr
            ) + np.sum(
                voltages.T[1:]
                * np.sin(
                    omega_rf.T[1:] * tracker.profile.bin_centers + phi_rf.T[1:]
                ),
                axis=0,
            )
    else:
        rf_voltage = np.sum(
            voltages.T
            * np.sin(omega_rf.T * tracker.profile.bin_centers + phi_rf.T),
            axis=0,
        )

    return rf_voltage


class TestRfVoltageCalc(unittest.TestCase):
    # Simulation parameters -------------------------------------------------------
    # Bunch parameters
    N_b = 1e9  # Intensity
    N_p = 50000  # Macro-particles
    tau_0 = 0.4e-9  # Initial bunch length, 4 sigma [s]
    # Machine and RF parameters
    C = 26658.883  # Machine circumference [m]
    p_i = 450e9  # Synchronous momentum [eV/c]
    p_f = 460.005e9  # Synchronous momentum, final
    h = 35640  # Harmonic number
    V = 6e6  # RF voltage [V]
    dphi = 0  # Phase modulation/offset
    gamma_t = 55.759505  # Transition gamma
    alpha = 1.0 / gamma_t / gamma_t  # First order mom. comp. factor
    # Tracking details
    N_t = 2000  # Number of turns to track

    # Run before every test
    def setUp(self):
        self.ring = Ring(
            self.C,
            self.alpha,
            np.linspace(self.p_i, self.p_f, self.N_t + 1),
            Proton(),
            self.N_t,
        )
        self.beam = Beam(self.ring, self.N_p, self.N_b)
        self.rf = RFStation(
            self.ring,
            [self.h],
            self.V * np.linspace(1, 1.1, self.N_t + 1),
            [self.dphi],
        )
        bigaussian(
            self.ring,
            self.rf,
            self.beam,
            self.tau_0 / 4,
            reinsertion=True,
            seed=1,
        )
        self.profile = Profile(
            self.beam,
            CutOptions(n_slices=100, cut_left=0, cut_right=self.rf.t_rf[0, 0]),
            FitOptions(fit_option="gaussian"),
        )
        self.long_tracker = RingAndRFTracker(
            self.rf, self.beam, profile=self.profile
        )

    # Run after every test

    def tearDown(self):
        pass

    def test_rf_voltage_calc_1(self):
        self.long_tracker.rf_voltage_calculation()
        orig_rf_voltage = orig_rf_volt_comp(self.long_tracker)
        np.testing.assert_almost_equal(
            self.long_tracker.rf_voltage, orig_rf_voltage, decimal=8
        )

    def test_rf_voltage_calc_2(self):
        for i in range(100):
            self.long_tracker.rf_voltage_calculation()
            orig_rf_voltage = orig_rf_volt_comp(self.long_tracker)
        np.testing.assert_almost_equal(
            self.long_tracker.rf_voltage, orig_rf_voltage, decimal=8
        )

    def test_rf_voltage_calc_3(self):
        for i in range(100):
            self.profile.track()
            self.long_tracker.track()
            self.long_tracker.rf_voltage_calculation()
            orig_rf_voltage = orig_rf_volt_comp(self.long_tracker)
        np.testing.assert_almost_equal(
            self.long_tracker.rf_voltage, orig_rf_voltage, decimal=8
        )


class CavityFB:
    V_corr = 0
    phi_corr = 0

    def __init__(self, V, phi):
        self.V_corr = V
        self.phi_corr = phi

    def track(self):
        pass


class TestRfVoltageCalcWCavityFB(unittest.TestCase):
    # Simulation parameters -------------------------------------------------------
    # Bunch parameters
    N_b = 1e9  # Intensity
    N_p = 50000  # Macro-particles
    tau_0 = 0.4e-9  # Initial bunch length, 4 sigma [s]
    # Machine and RF parameters
    C = 26658.883  # Machine circumference [m]
    p_i = 450e9  # Synchronous momentum [eV/c]
    p_f = 460.005e9  # Synchronous momentum, final
    h = 35640  # Harmonic number
    V = 6e6  # RF voltage [V]
    dphi = 0  # Phase modulation/offset
    gamma_t = 55.759505  # Transition gamma
    alpha = 1.0 / gamma_t / gamma_t  # First order mom. comp. factor
    # Tracking details
    N_t = 2000  # Number of turns to track

    # Run before every test
    def setUp(self):
        self.ring = Ring(
            self.C,
            self.alpha,
            np.linspace(self.p_i, self.p_f, self.N_t + 1),
            Proton(),
            self.N_t,
        )
        self.beam = Beam(self.ring, self.N_p, self.N_b)
        self.rf = RFStation(
            self.ring,
            [self.h],
            self.V * np.linspace(1, 1.1, self.N_t + 1),
            [self.dphi],
        )
        bigaussian(
            self.ring,
            self.rf,
            self.beam,
            self.tau_0 / 4,
            reinsertion=True,
            seed=1,
        )
        self.profile = Profile(
            self.beam,
            CutOptions(n_slices=100, cut_left=0, cut_right=self.rf.t_rf[0, 0]),
            FitOptions(fit_option="gaussian"),
        )

        self.long_tracker = RingAndRFTracker(
            self.rf, self.beam, profile=self.profile
        )

    # Run after every test

    def tearDown(self):
        pass

    def test_rf_voltage_calc_1(self):
        self.long_tracker.cavityFB = [CavityFB(1.1, 1.2)]
        self.long_tracker.rf_voltage_calculation()
        orig_rf_voltage = orig_rf_volt_comp(self.long_tracker)
        np.testing.assert_almost_equal(
            self.long_tracker.rf_voltage, orig_rf_voltage, decimal=8
        )

    def test_rf_voltage_calc_2(self):
        self.long_tracker.cavityFB = [CavityFB(1.1, 1.2)]
        for i in range(100):
            self.long_tracker.rf_voltage_calculation()
            orig_rf_voltage = orig_rf_volt_comp(self.long_tracker)
        np.testing.assert_almost_equal(
            self.long_tracker.rf_voltage, orig_rf_voltage, decimal=8
        )

    def test_rf_voltage_calc_3(self):
        self.long_tracker.cavityFB = [CavityFB(1.1, 1.2)]
        for i in range(100):
            self.profile.track()
            self.long_tracker.track()
            self.long_tracker.rf_voltage_calculation()
            orig_rf_voltage = orig_rf_volt_comp(self.long_tracker)
        np.testing.assert_almost_equal(
            self.long_tracker.rf_voltage, orig_rf_voltage, decimal=8
        )

    def test_rf_voltage_calc_4(self):
        self.long_tracker.cavityFB = [
            CavityFB(
                np.linspace(1, 1.5, self.profile.n_slices),
                np.linspace(0.1, 0.5, self.profile.n_slices),
            )
        ]
        self.long_tracker.rf_voltage_calculation()
        orig_rf_voltage = orig_rf_volt_comp(self.long_tracker)
        np.testing.assert_almost_equal(
            self.long_tracker.rf_voltage, orig_rf_voltage, decimal=8
        )

    def test_rf_voltage_calc_5(self):
        self.long_tracker.cavityFB = [
            CavityFB(
                np.linspace(1, 1.5, self.profile.n_slices),
                np.linspace(0.1, 0.5, self.profile.n_slices),
            )
        ]
        for i in range(100):
            self.long_tracker.rf_voltage_calculation()
            orig_rf_voltage = orig_rf_volt_comp(self.long_tracker)
        np.testing.assert_almost_equal(
            self.long_tracker.rf_voltage, orig_rf_voltage, decimal=8
        )

    def test_rf_voltage_calc_6(self):
        self.long_tracker.cavityFB = [
            CavityFB(
                np.linspace(1, 1.5, self.profile.n_slices),
                np.linspace(0.1, 0.5, self.profile.n_slices),
            )
        ]
        for i in range(100):
            self.profile.track()
            self.long_tracker.track()
            self.long_tracker.rf_voltage_calculation()
            orig_rf_voltage = orig_rf_volt_comp(self.long_tracker)
        np.testing.assert_almost_equal(
            self.long_tracker.rf_voltage, orig_rf_voltage, decimal=8
        )

    def test_phi_modulation(self):
        timebase = np.linspace(0, 0.2, 10000)
        freq = 2e3
        amp = np.pi
        offset = 0
        harmonic = self.h
        phiMod = PMod(timebase, freq, amp, offset, harmonic)

        self.rf = RFStation(
            self.ring,
            [self.h],
            self.V * np.linspace(1, 1.1, self.N_t + 1),
            [self.dphi],
            phi_modulation=phiMod,
        )

        self.long_tracker = RingAndRFTracker(
            self.rf, self.beam, profile=self.profile
        )

        for i in range(self.N_t):
            self.long_tracker.track()
            self.assertEqual(
                self.long_tracker.rf_params.phi_rf[
                    :, self.long_tracker.counter[0] - 1
                ],
                self.rf.phi_modulation[0][0][i],
                msg="""Phi modulation not added correctly in tracker""",
            )


class Test:
    n_turns = 2000
    turn = 0

    def teardown_method(self):
        bmath.use_cpu()

    def _setUp(self):
        print(f"{bmath.device=}")
        np.random.seed(1)
        self.ring = Ring(
            26658.883,
            1.0 / 55.759505**2,
            np.linspace(450e9, 460.005e9, self.n_turns + 1),
            Proton(),
            self.n_turns,
        )

        self.beam = Beam(self.ring, int(10e6), 1e9)

        self.rf_station = RFStation(
            self.ring,
            [35640],
            6e6 * np.linspace(1, 1.1, self.n_turns + 1),
            [0],
        )
        dt_test = np.linspace(
            -2 * self.rf_station.t_rev[self.turn + 1],
            +2 * self.rf_station.t_rev[self.turn + 1],
            self.beam.n_macroparticles,
        )
        dE_test = 1e3 + np.random.randn(self.beam.n_macroparticles)
        self.beam.dt = dt_test
        self.beam.dE = dE_test
        self.profile = Profile(
            self.beam,
            CutOptions(
                n_slices=100, cut_left=0, cut_right=self.rf_station.t_rf[0, 0]
            ),
            FitOptions(fit_option="gaussian"),
            other_slices_options=OtherSlicesOptions(direct_slicing=False),
            # crashes with bmath.use_gpu()
        )
        self.long_tracker = RingAndRFTracker(
            self.rf_station, self.beam, profile=self.profile
        )
        if bmath.device == "GPU":
            self._to_gpu()

    def _to_gpu(self):
        for obj in (
            self.beam,
            self.rf_station,
            self.profile,
            self.long_tracker,
        ):
            obj.to_gpu()

    @pytest.mark.parametrize(
        "set_mode",
        (bmath.use_cpp, bmath.use_py, bmath.use_numba, bmath.use_gpu),
    )
    def test_executes(self, set_mode):
        print(set_mode)
        try:
            set_mode()
        except ModuleNotFoundError as exc:
            pytest.skip(str(exc))
        self._setUp()
        dt_org = deepcopy(self.long_tracker.beam.dt)
        self.long_tracker._kickdrift_considering_periodicity(turn=self.turn)
        dt_new = deepcopy(self.long_tracker.beam.dt)
        # assert that _fix_periodicity is acting on dt
        # otherwise testcase has no sense
        assert np.any(dt_org != dt_new)

    def test_executes_gpu(self):
        try:
            bmath.use_gpu()
        except ModuleNotFoundError as exc:
            pytest.skip(str(exc))
        self._setUp()
        dt_org = deepcopy(self.long_tracker.beam.dt)
        self.long_tracker._kickdrift_considering_periodicity_gpu(
            turn=self.turn
        )
        dt_new = deepcopy(self.long_tracker.beam.dt)
        # assert that _fix_periodicity is acting on dt
        # otherwise testcase has no sense
        assert np.any(dt_org != dt_new)

    @skipIf(not cupy_available, "No GPU found")
    def test_gpu_correct(self):
        bmath.use_gpu()
        self._setUp()
        self.long_tracker._kickdrift_considering_periodicity_gpu(
            turn=self.turn
        )
        dt_new = self.long_tracker.beam.dt.copy()

        bmath.use_cpu()
        self._setUp()
        self.long_tracker._kickdrift_considering_periodicity(turn=self.turn)
        dt_ok = self.long_tracker.beam.dt.copy()

        # assert that _fix_periodicity is acting on dt
        # otherwise testcase has no sense
        cupy.testing.assert_allclose(dt_new, dt_ok)

    @pytest.mark.skip(reason="Only for devs")
    def test_gpu_faster(self):
        from cupy.cuda import Device

        bmath.use_gpu()
        self._setUp()
        t0 = time.perf_counter()
        for i in range(100):
            self.long_tracker._kickdrift_considering_periodicity_gpu(
                turn=self.turn
            )
        Device().synchronize()
        t1 = time.perf_counter()
        runtime_new = t1 - t0
        print("_fix_periodicity_gpu", runtime_new)

        bmath.use_gpu()
        self._setUp()
        t0 = time.perf_counter()
        for i in range(100):
            self.long_tracker._kickdrift_considering_periodicity(
                turn=self.turn
            )
        Device().synchronize()
        t1 = time.perf_counter()
        runtime_old = t1 - t0
        print("_fix_periodicity", runtime_old)

        # assert that _fix_periodicity is acting on dt
        # otherwise testcase has no sense
        self.assertTrue(runtime_old > runtime_new)


class TestFullRingAndRF(unittest.TestCase):
    @unittest.skip
    def setUp(self):
        # TODO: implement test for `__init__`
        self.full_ring_and_rf = FullRingAndRF(RingAndRFSection_list=None)

    @unittest.skip
    def test___init__(self):
        pass  # calls __init__ in  self.setUp

    @unittest.skip
    def test_potential_well_generation(self):
        # TODO: implement test for `potential_well_generation`
        self.full_ring_and_rf.potential_well_generation(
            turn=None,
            n_points=None,
            main_harmonic_option=None,
            dt_margin_percent=None,
            time_array=None,
        )


class TestRingAndRFTracker(unittest.TestCase):
    @unittest.skip
    def setUp(self):
        # TODO: implement test for `__init__`
        self.ring_and_rf_tracker = RingAndRFTracker(
            RFStation=None,
            Beam=None,
            solver=None,
            BeamFeedback=None,
            NoiseFeedback=None,
            CavityFeedback=None,
            periodicity=None,
            interpolation=None,
            Profile=None,
            TotalInducedVoltage=None,
        )

    @unittest.skip
    def test___init__(self):
        pass  # calls __init__ in  self.setUp

    @unittest.skip
    def test_rf_voltage_calculation(self):
        # TODO: implement test for `rf_voltage_calculation`
        self.ring_and_rf_tracker.rf_voltage_calculation()

    @unittest.skip
    def test_to_cpu(self):
        # TODO: implement test for `to_cpu`
        self.ring_and_rf_tracker.to_cpu(recursive=None)

    @unittest.skip
    def test_to_gpu(self):
        # TODO: implement test for `to_gpu`
        self.ring_and_rf_tracker.to_gpu(recursive=None)

    @unittest.skip
    def test_track(self):
        # TODO: implement test for `track`
        self.ring_and_rf_tracker.track()


class TestSparseInterpolatedKick(unittest.TestCase):
    """Interpolated kick with a sparse profile.

    With a sparse profile, the tracker applies the interpolated kick
    window by window, pairing each window with its slice of the total
    voltage. The result must match the kick obtained with a standard
    Profile of the same bin size covering all the buckets, and stay
    within the interpolation error of the exact (non-interpolated) kick.
    Every check runs on the SparseProfileBaseClass (one bucket per
    window), on a SparseBucket (one bucket per window), on a
    SparseBatch (two buckets per window) and on a SparseBunch (one
    window centred on each bunch, narrower than its bucket, on the bin
    lattice of the buckets), the latter with both of its histogram modes.
    """

    # Machine and RF parameters
    C = 26658.883  # Machine circumference [m]
    p_s = 450e9  # Synchronous momentum [eV/c]
    gamma_t = 55.759505  # Transition gamma
    h = 35640  # Harmonic number
    V = 6e6  # RF voltage [V]
    # Beam and slicing
    bucket_indices = (0, 20)  # Filled buckets, one bunch each
    n_macroparticles_per_bunch = 5000
    n_slices_per_bucket = 64
    batch_length = 2  # Buckets per SparseBatch window
    # Half-width of the SparseBunch windows [rms bunch lengths]: the bunches
    # are cut at 4 rms lengths and the bucket is 5 rms lengths on each side
    length_in_sigma = 4.5
    sparse_profile_kinds = (
        "SparseProfileBaseClass",
        "SparseBucket",
        "SparseBatch",
        "SparseBunch",
        "SparseBunch_C",
    )

    def setUp(self):
        rng = np.random.default_rng(1)
        _, rf_station = self._make_ring_and_rf()
        self.t_rf = rf_station.t_rf[0, 0]
        dt, dE = [], []
        for bucket in self.bucket_indices:
            # Gaussian bunch in the middle of the bucket, kept well inside it
            dt.append(
                bucket * self.t_rf
                + np.clip(
                    rng.normal(
                        0.5 * self.t_rf,
                        0.1 * self.t_rf,
                        self.n_macroparticles_per_bunch,
                    ),
                    0.1 * self.t_rf,
                    0.9 * self.t_rf,
                )
            )
            dE.append(rng.normal(0.0, 1e7, self.n_macroparticles_per_bunch))
        self.dt_init = np.concatenate(dt)
        self.dE_init = np.concatenate(dE)

    def _make_ring_and_rf(self):
        ring = Ring(
            self.C, 1.0 / self.gamma_t**2, self.p_s, Proton(), n_turns=2
        )
        # Second harmonic h + 1 so that the voltage is not periodic over one
        # bucket: a wrong pairing of windows and voltage slices would then
        # change the kick and be detected
        rf_station = RFStation(
            ring,
            [self.h, self.h + 1],
            [self.V, 0.5 * self.V],
            [0.0, 0.0],
            n_rf=2,
        )
        return ring, rf_station

    def _track_one_turn(self, profile_kind, interpolation):
        """Track a fresh copy of the beam for one turn, return its dE"""
        ring, rf_station = self._make_ring_and_rf()
        beam = Beam(ring, len(self.dt_init), 1e9)
        beam.dt = self.dt_init.copy()
        beam.dE = self.dE_init.copy()

        if profile_kind in self.sparse_profile_kinds:
            profile = self._make_sparse_profile(profile_kind, rf_station, beam)
        elif profile_kind == "standard":
            # Covers the last SparseBatch window entirely
            n_buckets = max(self.bucket_indices) + self.batch_length
            profile = Profile(
                beam,
                CutOptions(
                    cut_left=0.0,
                    cut_right=n_buckets * self.t_rf,
                    n_slices=n_buckets * self.n_slices_per_bucket,
                ),
            )
        else:
            profile = None
        if profile is not None:
            profile.track()

        tracker = RingAndRFTracker(
            rf_station, beam, profile=profile, interpolation=interpolation
        )
        tracker.track()
        return beam.dE

    def _make_sparse_profile(self, profile_kind, rf_station, beam):
        """A sparse profile of the given kind with one window per filled
        bucket, all with the same bin size as the standard profile."""
        filling_pattern = np.zeros(self.h)
        filling_pattern[list(self.bucket_indices)] = 1
        if profile_kind == "SparseProfileBaseClass":
            return SparseProfileBaseClass(
                rf_station=rf_station,
                beam=beam,
                number_of_slices_per_profile=self.n_slices_per_bucket,
                _filling_pattern=filling_pattern,
                _profile_length_in_buckets=1,
                tracker_mode="onebyone",
            )
        if profile_kind == "SparseBucket":
            return SparseBucket(
                rf_station=rf_station,
                beam=beam,
                number_of_slices_per_profile=self.n_slices_per_bucket,
                bunch_list=filling_pattern,
                tracker_mode="onebyone",
            )
        if profile_kind in ("SparseBunch", "SparseBunch_C"):
            return self._make_sparse_bunch(
                rf_station,
                beam,
                filling_pattern,
                tracker_mode=(
                    "C" if profile_kind == "SparseBunch_C" else "onebyone"
                ),
                warn_outside_fraction=0.0,
            )
        return SparseBatch(
            rf_station=rf_station,
            beam=beam,
            number_of_slices_per_profile=self.batch_length
            * self.n_slices_per_bucket,
            batch_list=filling_pattern,
            batch_length=self.batch_length,
            tracker_mode="onebyone",
        )

    def _make_sparse_bunch(
        self,
        rf_station,
        beam,
        bunch_list,
        tracker_mode="onebyone",
        warn_outside_fraction=None,
    ):
        """A SparseBunch with one window around each bunch of bunch_list,
        on the bin lattice of the standard profile. By default particles
        without a window (test_kernel_windows_out_of_time_order) are not
        reported."""
        return SparseBunch(
            rf_station=rf_station,
            beam=beam,
            number_of_slices_per_bucket=self.n_slices_per_bucket,
            bunch_list=bunch_list,
            length_in_sigma=self.length_in_sigma,
            tracker_mode=tracker_mode,
            warn_outside_fraction=warn_outside_fraction,
        )

    def _bunch_slice(self, i):
        n = self.n_macroparticles_per_bunch
        return slice(i * n, (i + 1) * n)

    def test_matches_standard_profile(self):
        dE_standard = self._track_one_turn("standard", interpolation=True)
        for profile_kind in self.sparse_profile_kinds:
            with self.subTest(profile=profile_kind):
                dE_sparse = self._track_one_turn(
                    profile_kind, interpolation=True
                )
                # The interpolation kernel cancels terms of order 1e10 eV
                # down to the kick, so the two profiles agree to about
                # 1e-6 eV; a real defect shows up at the eV level or above
                np.testing.assert_allclose(
                    dE_sparse, dE_standard, rtol=0, atol=1e-5
                )

    def test_every_window_is_kicked(self):
        for profile_kind in self.sparse_profile_kinds:
            with self.subTest(profile=profile_kind):
                dE_sparse = self._track_one_turn(
                    profile_kind, interpolation=True
                )
                for i in range(len(self.bucket_indices)):
                    kick = (
                        dE_sparse[self._bunch_slice(i)]
                        - self.dE_init[self._bunch_slice(i)]
                    )
                    self.assertGreater(
                        np.max(np.abs(kick)),
                        0.1 * self.V,
                        f"bunch {i} was not kicked",
                    )

    def test_sparse_bunch_windows_narrower_than_the_bucket(self):
        """The SparseBunch checks above are not a SparseBucket in disguise:
        the windows are narrower than the RF bucket, hold every particle
        and sit on the bin lattice of the standard profile."""
        for profile_kind in ("SparseBunch", "SparseBunch_C"):
            with self.subTest(profile=profile_kind):
                ring, rf_station = self._make_ring_and_rf()
                beam = Beam(ring, len(self.dt_init), 1e9)
                beam.dt = self.dt_init.copy()
                beam.dE = self.dE_init.copy()
                profile = self._make_sparse_profile(
                    profile_kind, rf_station, beam
                )
                profile.track()
                self.assertLess(
                    profile.number_of_slices_per_profile,
                    self.n_slices_per_bucket,
                )
                self.assertEqual(profile.n_macroparticles_outside, 0)
                self.assertEqual(
                    profile.n_macroparticles.sum(), len(self.dt_init)
                )
                lattice = profile.cut_left_array / (
                    self.t_rf / self.n_slices_per_bucket
                )
                np.testing.assert_allclose(
                    lattice, np.rint(lattice), rtol=0, atol=1e-6
                )

    def test_particles_outside_the_sparse_bunch_windows_are_not_kicked(self):
        """A particle in no SparseBunch window is counted in
        n_macroparticles_outside and keeps its energy, whereas a standard
        profile kicks it: the two profiles differ for that particle only."""
        for profile_kind in ("SparseBunch", "SparseBunch_C"):
            with self.subTest(profile=profile_kind):
                dE = {}
                for kind in (profile_kind, "standard"):
                    ring, rf_station = self._make_ring_and_rf()
                    beam = Beam(ring, len(self.dt_init), 1e9)
                    beam.dt = self.dt_init.copy()
                    beam.dE = self.dE_init.copy()
                    if kind == "standard":
                        n_buckets = max(self.bucket_indices) + 1
                        profile = Profile(
                            beam,
                            CutOptions(
                                cut_left=0.0,
                                cut_right=n_buckets * self.t_rf,
                                n_slices=n_buckets * self.n_slices_per_bucket,
                            ),
                        )
                    else:
                        profile = self._make_sparse_profile(
                            kind, rf_station, beam
                        )
                    # Halfway between the two bunches, after the windows
                    # were set
                    beam.dt[0] = 10.3 * self.t_rf
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        profile.track()
                    if kind != "standard":
                        self.assertEqual(profile.n_macroparticles_outside, 1)
                        self.assertTrue(
                            any(
                                "outside the SparseBunch windows"
                                in str(w.message)
                                for w in caught
                            )
                        )
                    RingAndRFTracker(
                        rf_station, beam, profile=profile, interpolation=True
                    ).track()
                    dE[kind] = beam.dE.copy()
                self.assertEqual(dE[profile_kind][0], self.dE_init[0])
                self.assertGreater(
                    abs(dE["standard"][0] - self.dE_init[0]), 0.1 * self.V
                )
                np.testing.assert_allclose(
                    dE[profile_kind][1:], dE["standard"][1:], rtol=0, atol=1e-5
                )

    def test_close_to_exact_kick(self):
        dE_exact = self._track_one_turn(None, interpolation=False)
        for profile_kind in self.sparse_profile_kinds:
            with self.subTest(profile=profile_kind):
                dE_sparse = self._track_one_turn(
                    profile_kind, interpolation=True
                )
                # Linear interpolation of a sine with 64 points per period
                # is accurate to about (2 pi / 64)^2 / 8 of the amplitude
                np.testing.assert_allclose(
                    dE_sparse, dE_exact, rtol=0, atol=5e-3 * self.V
                )

    def _track_beam_one_turn(self, dt, dE, make_profile):
        """Track a beam with the given coordinates for one turn with the
        profile returned by make_profile(rf_station, beam), return its dE"""
        ring, rf_station = self._make_ring_and_rf()
        beam = Beam(ring, len(dt), 1e9)
        beam.dt = dt.copy()
        beam.dE = dE.copy()
        profile = make_profile(rf_station, beam)
        profile.track()
        RingAndRFTracker(
            rf_station, beam, profile=profile, interpolation=True
        ).track()
        return beam.dE

    def _bunches(self, bucket_indices):
        """Coordinates of one bunch like those of setUp in each bucket"""
        n = self.n_macroparticles_per_bunch
        dt = np.concatenate(
            [
                self.dt_init[:n] + bucket * self.t_rf
                for bucket in bucket_indices
            ]
        )
        dE = np.tile(self.dE_init[:n], len(bucket_indices))
        return dt, dE

    def test_kernel_matches_window_loop(self):
        """The single-pass kernel and the window-by-window kick used
        without numba should give the same kick."""
        for profile_kind in self.sparse_profile_kinds:
            with self.subTest(profile=profile_kind):
                with mock.patch.object(
                    tracker_kernels,
                    "sparse_linear_interp_kick",
                    wraps=tracker_kernels.sparse_linear_interp_kick,
                ) as kernel:
                    dE_kernel = self._track_one_turn(
                        profile_kind, interpolation=True
                    )
                if cavity_loop_kernels.NUMBA_AVAILABLE:
                    kernel.assert_called_once()
                with mock.patch.object(
                    cavity_loop_kernels, "NUMBA_AVAILABLE", False
                ):
                    dE_loop = self._track_one_turn(
                        profile_kind, interpolation=True
                    )
                np.testing.assert_allclose(
                    dE_kernel, dE_loop, rtol=0, atol=1e-5
                )

    def test_kernel_windows_out_of_time_order(self):
        """A window injected later, between two existing ones, is last in
        the list of windows; particles outside all the windows are not
        kicked. The kick should match the window-by-window kick and the
        one of a standard profile, with the windows of a SparseBucket and
        with those of a SparseBunch."""
        n = self.n_macroparticles_per_bunch
        # Bunches in injection order, then particles without a window
        dt, dE = self._bunches((0, 20, 10, 40))

        def make_sparse_bucket(rf_station, beam, bunch_list):
            return SparseBucket(
                rf_station=rf_station,
                beam=beam,
                number_of_slices_per_profile=self.n_slices_per_bucket,
                bunch_list=bunch_list,
                tracker_mode="onebyone",
            )

        def make_standard_profile(rf_station, beam):
            return Profile(
                beam,
                CutOptions(
                    cut_left=0.0,
                    cut_right=21 * self.t_rf,
                    n_slices=21 * self.n_slices_per_bucket,
                ),
            )

        dE_standard = self._track_beam_one_turn(dt, dE, make_standard_profile)
        for profile_kind, make_windows in (
            ("SparseBucket", make_sparse_bucket),
            ("SparseBunch", self._make_sparse_bunch),
        ):

            def make_sparse_profile(rf_station, beam):
                bunch_list = np.zeros(self.h)
                bunch_list[[0, 20]] = 1
                profile = make_windows(rf_station, beam, bunch_list)
                bunch_list = bunch_list.copy()
                bunch_list[10] = 1
                profile.update_bunch_list(bunch_list)
                return profile

            with self.subTest(profile=profile_kind):
                dE_kernel = self._track_beam_one_turn(
                    dt, dE, make_sparse_profile
                )
                with mock.patch.object(
                    cavity_loop_kernels, "NUMBA_AVAILABLE", False
                ):
                    dE_loop = self._track_beam_one_turn(
                        dt, dE, make_sparse_profile
                    )

                np.testing.assert_allclose(
                    dE_kernel, dE_loop, rtol=0, atol=1e-5
                )
                np.testing.assert_allclose(
                    dE_kernel, dE_standard, rtol=0, atol=1e-5
                )
                np.testing.assert_array_equal(dE_kernel[3 * n :], dE[3 * n :])
                for i in range(3):
                    self.assertGreater(
                        np.max(np.abs(dE_kernel - dE)[self._bunch_slice(i)]),
                        0.1 * self.V,
                        f"bunch {i} was not kicked",
                    )

    def test_overlapping_windows_use_window_loop(self):
        """A particle in two overlapping windows is kicked once per window
        by the window-by-window kick, which a single pass cannot reproduce:
        the kernel must not be used."""
        dt, dE = self._bunches((0, 1, 2))

        def make_profile(rf_station, beam):
            batch_list = np.zeros(self.h)
            batch_list[[0, 1]] = 1
            return SparseBatch(
                rf_station=rf_station,
                beam=beam,
                number_of_slices_per_profile=2 * self.n_slices_per_bucket,
                batch_list=batch_list,
                batch_length=2,
                tracker_mode="onebyone",
            )

        with mock.patch.object(
            tracker_kernels, "sparse_linear_interp_kick"
        ) as kernel:
            dE_overlap = self._track_beam_one_turn(dt, dE, make_profile)
        kernel.assert_not_called()
        with mock.patch.object(cavity_loop_kernels, "NUMBA_AVAILABLE", False):
            dE_loop = self._track_beam_one_turn(dt, dE, make_profile)
        np.testing.assert_array_equal(dE_overlap, dE_loop)


if __name__ == "__main__":
    unittest.main()
