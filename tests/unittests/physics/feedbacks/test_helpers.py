import unittest
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import elementary_charge as e

from blond import (
    Beam,
    BiGaussian,
    ConstantMagneticCycle,
    DriftSimple,
    MultiHarmonicRFStation,
    Ring,
    Simulation,
    StaticProfile,
    momentum_compaction_factor,
    proton,
)
from blond.core.backends.backend import Numpy64Bit, backend
from blond.physics.feedbacks.helpers import (
    cartesian_to_polar,
    low_pass_filter,
    polar_to_cartesian,
    rf_beam_current,
)
from blond.testing.backend_testing import BLonDTestCase


class TestLowPass(BLonDTestCase):
    def test_1(self):
        # Example based on SciPy.org filtfilt
        t = np.linspace(0, 1.0, 2001)
        xlow = np.sin(2 * np.pi * 5 * t)
        xhigh = np.sin(2 * np.pi * 250 * t)
        x = xlow + xhigh

        y = low_pass_filter(x, cutoff_frequency=1 / 8)

        # Test for difference between filtered signal and xlow;
        # using signal.butter(8, 0.125) and filtfilt(b, a, x, padlen=15)
        # from the SciPy documentation of filtfilt gives the stated
        # value 9.10862958....e-6
        self.assertAlmostEqual(
            np.abs(y - xlow).max(),
            0.0230316365,
            places=10,
        )


def _fine_grid_profile(hist_x, hist_y):
    """Stand-in profile carrying only what `rf_beam_current` reads.

    The downsampling tests need hand-placed, possibly non-uniform bins,
    which a `StaticProfile` cannot represent.
    """
    hist_x = np.asarray(hist_x, dtype=backend.float)
    return SimpleNamespace(
        hist_x=hist_x,
        hist_y=np.asarray(hist_y, dtype=backend.float),
        hist_step=float(np.min(np.diff(hist_x))),
    )


class TestRFBeamCurrent(BLonDTestCase):
    # @unittest.skip("feedbacks not working")
    def setUp(self):
        backend.change_backend(Numpy64Bit)
        C = 2 * np.pi * 1100.009  # Ring circumference [m]
        gamma_t = 18.0  # Gamma at transition
        alpha = 1 / gamma_t**2  # Momentum compaction factor
        p_s = 25.92e9  # Synchronous momentum at injection [eV]

        N_m = int(1e5)  # Number of macro-particles for tracking
        N_b = 1.0e11  # Bunch intensity [ppb]
        self.n_macroparticles = N_m

        # Set up machine parameters
        # self.ring = Ring(C, alpha, p_s, Proton(), n_turns=1)
        magnetic_cycle = ConstantMagneticCycle(
            reference_particle=proton,
            value=p_s,
            in_unit="momentum",
        )
        self.ring = Ring(circumference=C)
        # self.rf = RFStation(self.ring, 4620, 4.5e6, 0)
        self.rf = MultiHarmonicRFStation(
            harmonic=np.array([4620], dtype=backend.float),
            voltage=np.array([4.5e6], dtype=backend.float),
            phi_rf=np.array([0], dtype=backend.float),
            n_harmonics=1,
            main_harmonic_idx=0,
        )
        self.drift = DriftSimple(
            orbit_length=C,
            momentum_compaction_factor=momentum_compaction_factor(
                transition_gamma=gamma_t
            ),
        )
        self.ring.add_elements((self.rf, self.drift))

        # RF-frequency at which to compute beam current
        self.omega = 2 * np.pi * 200.222e6

        # Create Gaussian beam
        self.beam = Beam(
            intensity=N_b,
            particle_type=proton,
        )

        self.profile = StaticProfile(
            cut_left=-2e-9,
            cut_right=8e-9,
            n_bins=100,
        )
        simulation = Simulation(ring=self.ring, magnetic_cycle=magnetic_cycle)
        self.simulation = simulation
        self.beam.reference.total_energy = (
            magnetic_cycle.get_total_energy_init(
                particle_type=proton,
            )
        )
        self.omega_rf = float(
            self.rf.calc_omega_rf_design(
                self.beam.reference.beta, self.ring.circumference
            )[self.rf.main_harmonic_idx]
        )
        self.beam.setup_beam(dt=np.zeros(N_m), dE=np.zeros(N_m))

    @pytest.mark.backend_mutation
    def test_setup(self):
        pass  # see if setup works

    # Test charge distribution with analytic functions
    # Compare with theoretical value
    @pytest.mark.backend_mutation
    def test_1(self):
        t = self.profile.hist_x
        self.profile.hist_y[:] = 2600 * np.exp(
            -((t - 2.5e-9) ** 2) / (2 * 0.5e-9) ** 2
        )

        t_rev = float(
            (2 * np.pi * self.rf.get_main_harmonic()) / self.omega_rf
        )

        rf_current = rf_beam_current(
            self.beam,
            self.profile,
            self.omega,
            use_lowpass_filter=False,
            external_reference=True,
            dT=0,
        )

        rf_current_real = np.around(rf_current.real, 12)
        rf_current_imag = np.around(rf_current.imag, 12)

        rf_theo_real = (
            2
            * self.beam.intensity
            / self.beam.common_array_size
            * self.beam.particle_type.charge
            * e
            * 2600
            * np.exp(-((t - 2.5e-9) ** 2) / (2 * 0.5 * 1e-9) ** 2)
            * np.cos(self.omega * t)
        )
        rf_theo_real = np.around(rf_theo_real, 12)

        rf_theo_imag = (
            -2
            * self.beam.intensity
            / self.beam.common_array_size
            * self.beam.particle_type.charge
            * e
            * 2600
            * np.exp(-((t - 2.5e-9) ** 2) / (2 * 0.5 * 1e-9) ** 2)
            * np.sin(self.omega * t)
        )
        rf_theo_imag = np.around(rf_theo_imag, 12)

        np.testing.assert_allclose(
            rf_current_real,
            rf_theo_real,
        )
        np.testing.assert_allclose(
            rf_current_imag,
            rf_theo_imag,
        )

    # Test charge distribution of a bigaussian profile, without LPF
    # Compare to simulation data
    @pytest.mark.backend_mutation
    def test_2(self):
        self.simulation.prepare_beam(
            beam=self.beam,
            preparation_routine=BiGaussian(
                n_macroparticles=self.n_macroparticles,
                sigma_dt=3.2e-9 / 4,
                sigma_dE=None,
                reinsertion=True,
                seed=1234,
            ),
        )
        self.profile.track(beam=self.beam)
        t_rev = float(
            (2 * np.pi * self.rf.get_main_harmonic())
            / self.rf.calc_omega_rf_design(
                self.beam.reference.beta, self.ring.circumference
            )[self.rf.main_harmonic_idx]
        )
        rf_current = rf_beam_current(
            self.beam,
            self.profile,
            self.omega,
            use_lowpass_filter=False,
            external_reference=True,
        )

        Iref_real = np.array(
            [
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                7.92343713e-14,
                1.17565209e-13,
                1.54037861e-13,
                3.76151710e-13,
                4.38282401e-13,
                1.48045735e-12,
                1.35222334e-12,
                5.79743820e-13,
                9.14152671e-13,
                9.44240899e-13,
                3.19801617e-13,
                0.00000000e00,
                3.46221663e-12,
                6.39906870e-12,
                1.56530831e-11,
                2.35286862e-11,
                3.47907477e-11,
                4.58005109e-11,
                5.77392874e-11,
                6.62362803e-11,
                7.82984295e-11,
                6.79830906e-11,
                4.32594460e-11,
                -7.71572435e-13,
                -6.98622431e-11,
                -1.72921639e-10,
                -2.93663454e-10,
                -4.53113976e-10,
                -6.44608738e-10,
                -8.27691108e-10,
                -1.00045780e-09,
                -1.20532535e-09,
                -1.37275783e-09,
                -1.50700319e-09,
                -1.62579598e-09,
                -1.66460303e-09,
                -1.68753194e-09,
                -1.55757951e-09,
                -1.50906664e-09,
                -1.38532852e-09,
                -1.18191538e-09,
                -9.77471102e-10,
                -8.18280669e-10,
                -6.11484460e-10,
                -4.58559052e-10,
                -2.80009598e-10,
                -1.62320000e-10,
                -6.47893125e-11,
                2.23593075e-12,
                4.60546387e-11,
                6.78858076e-11,
                7.31008392e-11,
                7.22251131e-11,
                6.24707337e-11,
                4.98931974e-11,
                4.11950132e-11,
                1.73847516e-11,
                1.80306776e-11,
                8.24583997e-12,
                6.30317063e-12,
                9.59802958e-13,
                3.19653359e-13,
                9.42960274e-13,
                6.08037625e-13,
                8.66737017e-13,
                2.69239438e-13,
                0.00000000e00,
                4.35010763e-13,
                0.00000000e00,
                1.52074465e-13,
                0.00000000e00,
                7.70670378e-14,
                0.00000000e00,
                -0.00000000e00,
                -0.00000000e00,
                -0.00000000e00,
                -0.00000000e00,
                -0.00000000e00,
                -0.00000000e00,
                -0.00000000e00,
                -0.00000000e00,
                -0.00000000e00,
                -0.00000000e00,
                -0.00000000e00,
                -0.00000000e00,
                -0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
            ]
        )

        I_real = rf_current.real
        Iref_real = Iref_real

        np.testing.assert_allclose(I_real, Iref_real)

        Iref_imag = np.array(
            [
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                3.10484642e-13,
                2.98089282e-13,
                2.80982448e-13,
                5.18869045e-13,
                4.67572168e-13,
                1.22665512e-12,
                8.59338117e-13,
                2.73152518e-13,
                2.97378683e-13,
                1.80328346e-13,
                2.01426047e-14,
                0.00000000e00,
                -6.61203935e-13,
                -2.08165078e-12,
                -7.37511800e-12,
                -1.49524832e-11,
                -2.88263953e-11,
                -4.88612915e-11,
                -7.96463984e-11,
                -1.20822453e-10,
                -1.98527462e-10,
                -2.66395823e-10,
                -3.46908120e-10,
                -4.42520514e-10,
                -5.44764748e-10,
                -6.67874490e-10,
                -7.37049493e-10,
                -8.19736598e-10,
                -8.82688669e-10,
                -8.76856073e-10,
                -8.23077356e-10,
                -7.60096780e-10,
                -6.40949423e-10,
                -4.84431348e-10,
                -3.04617414e-10,
                -9.90179787e-11,
                1.12198045e-10,
                3.03095363e-10,
                4.96733215e-10,
                6.58625421e-10,
                7.56906322e-10,
                8.15663690e-10,
                8.79089063e-10,
                8.49710096e-10,
                8.43427611e-10,
                7.17289345e-10,
                6.45446562e-10,
                5.34741143e-10,
                4.27454878e-10,
                3.49457174e-10,
                2.58477023e-10,
                1.81627143e-10,
                1.29594307e-10,
                8.49203349e-11,
                5.24889624e-11,
                3.36509712e-11,
                1.08785464e-11,
                8.34217998e-12,
                2.61896305e-12,
                1.15825707e-12,
                5.37351873e-14,
                -2.23725006e-14,
                -1.86909360e-13,
                -2.02498004e-13,
                -4.15783756e-13,
                -1.73749600e-13,
                0.00000000e00,
                -4.70617500e-13,
                0.00000000e00,
                -2.82049917e-13,
                0.00000000e00,
                -3.11029694e-13,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
                0.00000000e00,
            ]
        )

        I_imag = rf_current.imag  # round
        Iref_imag = Iref_imag
        np.testing.assert_allclose(I_imag, Iref_imag)

    # Test charge distribution of a bigaussian profile, with LPF
    # Compare to simulation data
    @pytest.mark.backend_mutation
    def test_3(self):
        self.simulation.prepare_beam(
            beam=self.beam,
            preparation_routine=BiGaussian(
                n_macroparticles=self.n_macroparticles,
                sigma_dt=3.2e-9 / 4,
                sigma_dE=None,
                reinsertion=True,
                seed=1234,
            ),
        )
        t_rev = float(
            (2 * np.pi * self.rf.get_main_harmonic())
            / self.rf.calc_omega_rf_design(
                self.beam.reference.beta, self.ring.circumference
            )[self.rf.main_harmonic_idx]
        )
        self.profile.track(self.beam)
        self.assertEqual(
            len(self.beam.read_partial_dt()),
            np.sum(self.profile.hist_y),
            "In"
            + " TestBeamCurrent: particle number mismatch in Beam vs Profile",
        )

        # RF current calculation with low-pass filter
        rf_current = rf_beam_current(
            self.beam, self.profile, self.omega, use_lowpass_filter=True
        )

        Iref_real = np.array(
            [
                -4.8900416346e-12,
                -4.8923297107e-12,
                -4.8945514401e-12,
                -4.8967079278e-12,
                -4.8988002810e-12,
                -4.9008296091e-12,
                -4.9027970229e-12,
                -4.9047036346e-12,
                -4.9065505568e-12,
                -4.9083389028e-12,
                -4.9100697854e-12,
                -4.9117443170e-12,
                -4.9133636088e-12,
                -4.9149287706e-12,
                -4.9164409103e-12,
                -4.9179011334e-12,
                -4.9193105426e-12,
                -4.9206702373e-12,
                -4.9219813134e-12,
                -4.9232448624e-12,
                -4.9244619714e-12,
                -4.9256337225e-12,
                -4.9267611923e-12,
                -4.9278454515e-12,
                -4.9288875645e-12,
                -4.9298885891e-12,
                -4.9308495758e-12,
                -4.9317715677e-12,
                -4.9326555996e-12,
                -4.9335026981e-12,
                -4.9343138810e-12,
                -4.9350901568e-12,
                -4.9358325244e-12,
                -4.9365419727e-12,
                -4.9372194801e-12,
                -4.9378660144e-12,
                -4.9384825319e-12,
                -4.9390699777e-12,
                -4.9396292848e-12,
                -4.9401613740e-12,
                -4.9406671536e-12,
                -4.9411475187e-12,
                -4.9416033513e-12,
                -4.9420355199e-12,
                -4.9424448788e-12,
                -4.9428322683e-12,
                -4.9431985143e-12,
                -4.9435444275e-12,
                -4.9438708041e-12,
                -4.9441784245e-12,
                -4.9444680539e-12,
                -4.9447404415e-12,
                -4.9449963206e-12,
                -4.9452364084e-12,
                -4.9454614054e-12,
                -4.9456719958e-12,
                -4.9458688469e-12,
                -4.9460526093e-12,
                -4.9462239165e-12,
                -4.9463833847e-12,
                -4.9465316133e-12,
                -4.9466691840e-12,
                -4.9467966613e-12,
                -4.9469145924e-12,
                -4.9470235069e-12,
                -4.9471239171e-12,
                -4.9472163178e-12,
                -4.9473011865e-12,
                -4.9473789833e-12,
                -4.9474501511e-12,
                -4.9475151154e-12,
                -4.9475742850e-12,
                -4.9476280515e-12,
                -4.9476767897e-12,
                -4.9477208580e-12,
                -4.9477605981e-12,
                -4.9477963357e-12,
                -4.9478283804e-12,
                -4.9478570261e-12,
                -4.9478825511e-12,
                -4.9479052188e-12,
                -4.9479252774e-12,
                -4.9479429607e-12,
                -4.9479584882e-12,
                -4.9479720656e-12,
                -4.9479838852e-12,
                -4.9479941260e-12,
                -4.9480029544e-12,
                -4.9480105245e-12,
                -4.9480169787e-12,
                -4.9480224479e-12,
                -4.9480270521e-12,
                -4.9480309007e-12,
                -4.9480340933e-12,
                -4.9480367201e-12,
                -4.9480388619e-12,
                -4.9480405914e-12,
                -4.9480419732e-12,
                -4.9480430643e-12,
                -4.9480439148e-12,
            ]
        )

        np.testing.assert_allclose(
            rf_current.real,
            Iref_real,
            rtol=1e-6,
            atol=0,
            err_msg="In TestRFCurrent test_3, mismatch in real part of RF current",
        )

        Iref_imag = np.array(
            [
                -1.4943387654e-12,
                -1.4949916979e-12,
                -1.4956247250e-12,
                -1.4962382098e-12,
                -1.4968325157e-12,
                -1.4974080058e-12,
                -1.4979650428e-12,
                -1.4985039891e-12,
                -1.4990252064e-12,
                -1.4995290557e-12,
                -1.5000158970e-12,
                -1.5004860894e-12,
                -1.5009399908e-12,
                -1.5013779577e-12,
                -1.5018003452e-12,
                -1.5022075069e-12,
                -1.5025997945e-12,
                -1.5029775579e-12,
                -1.5033411448e-12,
                -1.5036909012e-12,
                -1.5040271703e-12,
                -1.5043502931e-12,
                -1.5046606081e-12,
                -1.5049584511e-12,
                -1.5052441548e-12,
                -1.5055180493e-12,
                -1.5057804615e-12,
                -1.5060317149e-12,
                -1.5062721300e-12,
                -1.5065020235e-12,
                -1.5067217088e-12,
                -1.5069314955e-12,
                -1.5071316894e-12,
                -1.5073225924e-12,
                -1.5075045022e-12,
                -1.5076777126e-12,
                -1.5078425130e-12,
                -1.5079991887e-12,
                -1.5081480201e-12,
                -1.5082892836e-12,
                -1.5084232507e-12,
                -1.5085501880e-12,
                -1.5086703577e-12,
                -1.5087840169e-12,
                -1.5088914178e-12,
                -1.5089928076e-12,
                -1.5090884283e-12,
                -1.5091785169e-12,
                -1.5092633051e-12,
                -1.5093430194e-12,
                -1.5094178811e-12,
                -1.5094881058e-12,
                -1.5095539041e-12,
                -1.5096154810e-12,
                -1.5096730361e-12,
                -1.5097267635e-12,
                -1.5097768519e-12,
                -1.5098234844e-12,
                -1.5098668387e-12,
                -1.5099070870e-12,
                -1.5099443959e-12,
                -1.5099789267e-12,
                -1.5100108351e-12,
                -1.5100402715e-12,
                -1.5100673808e-12,
                -1.5100923026e-12,
                -1.5101151712e-12,
                -1.5101361154e-12,
                -1.5101552590e-12,
                -1.5101727207e-12,
                -1.5101886139e-12,
                -1.5102030470e-12,
                -1.5102161236e-12,
                -1.5102279421e-12,
                -1.5102385964e-12,
                -1.5102481757e-12,
                -1.5102567642e-12,
                -1.5102644421e-12,
                -1.5102712847e-12,
                -1.5102773634e-12,
                -1.5102827452e-12,
                -1.5102874929e-12,
                -1.5102916654e-12,
                -1.5102953180e-12,
                -1.5102985020e-12,
                -1.5103012651e-12,
                -1.5103036517e-12,
                -1.5103057027e-12,
                -1.5103074558e-12,
                -1.5103089458e-12,
                -1.5103102044e-12,
                -1.5103112606e-12,
                -1.5103121407e-12,
                -1.5103128684e-12,
                -1.5103134653e-12,
                -1.5103139504e-12,
                -1.5103143408e-12,
                -1.5103146518e-12,
                -1.5103148966e-12,
                -1.5103150867e-12,
            ]
        )

        np.testing.assert_allclose(
            rf_current.imag,
            Iref_imag,
            rtol=1e-6,
            atol=0,
            err_msg="In TestRFCurrent test_3, mismatch in imaginary part of RF current",
        )

    # Test RF beam current on coarse grid integrated from fine grid
    # Compare to simulation data for peak RF current
    @pytest.mark.backend_mutation
    def test_4(self):
        t_rev = float(
            (2 * np.pi * self.rf.get_main_harmonic())
            / self.rf.calc_omega_rf_design(
                self.beam.reference.beta, self.ring.circumference
            )[self.rf.main_harmonic_idx]
        )
        t_rf = float(t_rev / self.rf.get_main_harmonic())
        # Create a batch of 100 equal, short bunches
        bunches = 100
        T_s = float(5 * t_rev / self.rf.get_main_harmonic())
        N_m = int(1e5)
        N_b = 2.3e11
        self.simulation.prepare_beam(
            beam=self.beam,
            preparation_routine=BiGaussian(
                n_macroparticles=self.n_macroparticles,
                sigma_dt=0.1e-9,
                sigma_dE=None,
                reinsertion=True,
                seed=1234,
            ),
        )
        beam2 = Beam(bunches * N_b, particle_type=self.beam.particle_type)
        beam2.setup_beam(
            dt=np.zeros(bunches * N_m),
            dE=np.zeros(bunches * N_m),
            reference_total_energy=self.beam.reference.total_energy,
        )
        bunch_spacing = 5 * t_rf
        buckets = 5 * bunches
        for i in range(bunches):
            beam2_dt = beam2.write_partial_dt()
            beam2_dt[i * N_m : (i + 1) * N_m] = (
                self.beam.read_partial_dt() + i * bunch_spacing
            )
            beam2_dE = beam2.write_partial_dE()
            beam2_dE[i * N_m : (i + 1) * N_m] = self.beam.read_partial_dE()
        profile2 = StaticProfile(
            cut_left=0,
            cut_right=bunches * bunch_spacing,
            n_bins=1000 * buckets,
        )
        profile2.track(beam2)

        tot_charges = (
            np.sum(profile2.hist_y) / beam2.common_array_size * beam2.intensity
        )
        self.assertAlmostEqual(tot_charges, 2.3000000000e13, 9)

        # Calculate fine- and coarse-grid RF current
        rf_current_fine, rf_current_coarse = rf_beam_current(
            beam2,
            profile2,
            float(self.omega_rf),
            use_lowpass_filter=False,
            downsample={"Ts": T_s, "points": self.rf.get_main_harmonic() / 5},
        )
        rf_current_coarse /= T_s

        # Peak RF current on coarse grid
        peak_rf_current = np.max(np.absolute(rf_current_coarse))
        self.assertAlmostEqual(peak_rf_current, 2.9284593979, 7)

    @pytest.mark.backend_mutation
    def test_downsample_gapped_profile(self):
        """Charge from a gapped fine grid must reach the right coarse bucket.

        Every other downsampling test uses a single contiguous profile, so
        ``ind_fine`` only ever steps by 0 or 1 and the gaps a real filling
        pattern produces are never exercised. Islands in buckets 2, 3 and 7
        separate the three defects: an inverted ``dT`` shifts every index,
        matching coarse-index jumps with ``== 1`` drops everything after the
        first gap, and ``i + ind_fine[0]`` assumes contiguous buckets.
        """
        n_periods_coarse = 1
        omega_c = self.omega_rf
        T_s = n_periods_coarse * 2 * np.pi / self.omega_rf
        # 2 * dT / T_s = 0.6 rounds to a full bucket, so a flipped sign
        # shows up as an off-by-one instead of vanishing in the rounding.
        dT = 0.3 * T_s
        n_points = 12

        occupied = (2, 3, 7)
        # The old code emitted a group only once a later transition closed
        # it, so park an empty island behind the occupied ones.
        closing_island = 9

        bins_per_island = 5
        fine_step = 0.02 * T_s
        offsets = (np.arange(bins_per_island) - 2) * fine_step

        hist_x = []
        hist_y = []
        for k in (*occupied, closing_island):
            center = (k + 0.5 / n_periods_coarse) * T_s + dT
            hist_x.append(center + offsets)
            density = np.ones(bins_per_island)
            # Leave each island's closing bin empty: this test pins bucket
            # assignment, not the half-open off-by-one (covered below).
            density[-1] = 0.0
            if k == closing_island:
                density[:] = 0.0
            hist_y.append(density)

        self.profile = _fine_grid_profile(
            np.concatenate(hist_x), np.concatenate(hist_y)
        )

        _, charges_coarse = rf_beam_current(
            self.beam,
            self.profile,
            omega_c,
            use_lowpass_filter=False,
            downsample={"Ts": T_s, "points": n_points},
            dT=dT,
        )

        self.assertEqual(len(charges_coarse), n_points)
        np.testing.assert_array_equal(
            np.nonzero(np.abs(charges_coarse) > 0.0)[0],
            np.array(occupied),
            err_msg=(
                "charge from a gapped fine grid landed in the wrong coarse "
                "buckets"
            ),
        )

    def _contiguous_fine_grid(self, first_bucket, n_buckets, bins_per_bucket):
        """Build a fine grid covering whole coarse buckets, back to back.

        Bin centres sit strictly inside their bucket, so no bin lands on a
        rounding boundary and the expected coarse index of every bin is
        unambiguous.
        """
        T_s = 2 * np.pi / self.omega_rf
        frac = (np.arange(bins_per_bucket) + 0.5) / bins_per_bucket
        hist_x = np.concatenate(
            [
                (k + frac) * T_s
                for k in range(first_bucket, first_bucket + n_buckets)
            ]
        )
        return T_s, hist_x

    @staticmethod
    def _expected_coarse(
        charges_fine, first_bucket, bins_per_bucket, n_points
    ):
        """Independent oracle for `charges_coarse`.

        On a `_contiguous_fine_grid`, bin `j` lies in bucket
        ``first_bucket + j // bins_per_bucket`` by construction, so summing
        under that membership uses none of the arithmetic under test.
        """
        expected = np.zeros(n_points, dtype=complex)
        for j, charge in enumerate(charges_fine):
            expected[first_bucket + j // bins_per_bucket] += charge
        return expected

    @pytest.mark.backend_mutation
    def test_downsample_trailing_group_is_not_dropped(self):
        """The final coarse group must be emitted, not silently discarded.

        A group was only written out once a *later* coarse-index transition
        closed it, so the profile's last group never reached
        `charges_coarse`. The charge sits in a single bin: a bucket spans a
        full carrier period, so an evenly filled one sums the demodulated
        phasor towards zero and the check would lose its sensitivity.
        """
        bins_per_bucket = 4
        n_points = 12
        T_s, hist_x = self._contiguous_fine_grid(2, 2, bins_per_bucket)
        hist_y = np.zeros(2 * bins_per_bucket)
        hist_y[bins_per_bucket] = 1.0  # first bin of the final bucket

        self.profile = _fine_grid_profile(hist_x, hist_y)

        charges_fine, charges_coarse = rf_beam_current(
            self.beam,
            self.profile,
            self.omega_rf,
            use_lowpass_filter=False,
            downsample={"Ts": T_s, "points": n_points},
            dT=0.0,
        )

        self.assertNotEqual(
            abs(charges_coarse[3]),
            0.0,
            msg="charge in the last coarse group was dropped",
        )
        np.testing.assert_allclose(
            np.sum(charges_coarse),
            np.sum(charges_fine),
            rtol=1e-12,
            err_msg="downsampling must not destroy charge",
        )

    @pytest.mark.backend_mutation
    def test_downsample_boundary_bin_stays_in_its_bucket(self):
        """A bin at the end of a bucket belongs to that bucket.

        Groups were summed half-open, so each took the *previous* group's
        closing bin and lost its own.
        """
        bins_per_bucket = 4
        n_points = 12
        T_s, hist_x = self._contiguous_fine_grid(2, 2, bins_per_bucket)
        hist_y = np.zeros(2 * bins_per_bucket)
        hist_y[bins_per_bucket - 1] = 1.0  # closing bin of the first bucket

        self.profile = _fine_grid_profile(hist_x, hist_y)

        charges_fine, charges_coarse = rf_beam_current(
            self.beam,
            self.profile,
            self.omega_rf,
            use_lowpass_filter=False,
            downsample={"Ts": T_s, "points": n_points},
            dT=0.0,
        )

        self.assertNotEqual(
            abs(charges_coarse[2]),
            0.0,
            msg="closing bin of a bucket was not counted in that bucket",
        )
        self.assertEqual(
            abs(charges_coarse[3]),
            0.0,
            msg="closing bin of a bucket leaked into the next bucket",
        )
        np.testing.assert_allclose(
            np.sum(charges_coarse),
            np.sum(charges_fine),
            rtol=1e-12,
            err_msg="downsampling must not destroy charge",
        )

    @pytest.mark.backend_mutation
    def test_downsample_matches_per_bucket_reference(self):
        """Every fine bin's charge lands in the bucket it belongs to.

        Pins each bucket individually, so charge moved between neighbours
        is caught even though it leaves the total untouched.
        """
        bins_per_bucket = 8
        n_buckets = 5
        first_bucket = 2
        n_points = 12
        T_s, hist_x = self._contiguous_fine_grid(
            first_bucket, n_buckets, bins_per_bucket
        )
        # Two bins per bucket, not a full one: a bucket spans a whole
        # carrier period, so an evenly filled bucket sums the demodulated
        # phasor towards zero and both sides of the check would shrink.
        rng = np.random.default_rng(1234)
        hist_y = np.zeros(n_buckets * bins_per_bucket)
        for bucket in range(n_buckets):
            base = bucket * bins_per_bucket
            hist_y[base + 1] = rng.uniform(0.5, 1.5)
            hist_y[base + 3] = rng.uniform(0.5, 1.5)

        self.profile = _fine_grid_profile(hist_x, hist_y)

        charges_fine, charges_coarse = rf_beam_current(
            self.beam,
            self.profile,
            self.omega_rf,
            use_lowpass_filter=False,
            downsample={"Ts": T_s, "points": n_points},
            dT=0.0,
        )

        expected = self._expected_coarse(
            charges_fine, first_bucket, bins_per_bucket, n_points
        )
        scale = float(np.max(np.abs(charges_fine)))
        # Keeps the test from going vacuous if the fill pattern is ever
        # changed to something that cancels.
        self.assertGreater(
            float(np.max(np.abs(expected))),
            0.1 * scale,
            msg="per-bucket reference cancelled; the test would be vacuous",
        )
        np.testing.assert_allclose(
            charges_coarse,
            expected,
            rtol=1e-12,
            atol=1e-12 * scale,
            err_msg="coarse buckets do not match the per-bin reference",
        )

    @pytest.mark.backend_mutation
    def test_shifted_reference_frame_is_invariant(self):
        """Shifting beam and coarse grid together by `dT` changes nothing.

        The coarse grid moves by `+dT`, and the external-reference phase
        `exp(1j * omega_c * dT)` undoes the carrier phase the shifted beam
        picks up. So a beam shifted by `dT`, passed with that `dT`, must
        give the same fine *and* coarse charges as the unshifted beam at
        `dT = 0`. Needs no oracle, and covers `dT` beyond one bucket.
        """
        bins_per_bucket = 8
        n_points = 12
        occupied = (2, 3, 7)
        T_s = 2 * np.pi / self.omega_rf
        frac = (np.arange(bins_per_bucket) + 0.5) / bins_per_bucket
        hist_x = np.concatenate([(k + frac) * T_s for k in occupied])
        # Sparse fill, so no bucket sums its phasor towards zero
        rng = np.random.default_rng(42)
        hist_y = np.zeros_like(hist_x)
        hist_y[1::4] = rng.uniform(0.5, 1.5, hist_y[1::4].size)

        def downsample(dT):
            return rf_beam_current(
                self.beam,
                _fine_grid_profile(hist_x + dT, hist_y),
                self.omega_rf,
                use_lowpass_filter=False,
                downsample={"Ts": T_s, "points": n_points},
                dT=dT,
            )

        fine_ref, coarse_ref = downsample(0.0)
        scale = float(np.max(np.abs(fine_ref)))
        self.assertGreater(
            float(np.min(np.abs(coarse_ref[list(occupied)]))),
            0.1 * scale,
            msg="reference cancelled; the test would be vacuous",
        )
        # Not multiples of `T_s`; 0.3 and -0.7 only differ from a flipped
        # sign after rounding `2 * dT / T_s`, 1.5 spans whole buckets.
        for shift in (0.3, -0.7, 1.5):
            with self.subTest(dT_over_T_s=shift):
                charges_fine, charges_coarse = downsample(shift * T_s)
                np.testing.assert_allclose(
                    charges_fine,
                    fine_ref,
                    rtol=1e-9,
                    atol=1e-9 * scale,
                    err_msg="fine charges depend on the reference frame",
                )
                np.testing.assert_allclose(
                    charges_coarse,
                    coarse_ref,
                    rtol=1e-9,
                    atol=1e-9 * scale,
                    err_msg="coarse charges depend on the reference frame",
                )

    @pytest.mark.backend_mutation
    def test_5(self):
        self.simulation.prepare_beam(
            beam=self.beam,
            preparation_routine=BiGaussian(
                n_macroparticles=self.n_macroparticles,
                sigma_dt=3.2e-9 / 4,
                sigma_dE=None,
                reinsertion=True,
                seed=1234,
            ),
        )
        t_rev = float(
            (2 * np.pi * self.rf.get_main_harmonic())
            / self.rf.calc_omega_rf_design(
                self.beam.reference.beta, self.ring.circumference
            )[self.rf.main_harmonic_idx]
        )
        self.profile.track(self.beam)
        self.assertEqual(
            len(self.beam.read_partial_dt()),
            np.sum(self.profile.hist_y),
            "In"
            + " TestBeamCurrent: particle number mismatch in Beam vs Profile",
        )

        # RF current calculation with incorrect downsampling
        with self.assertRaises(RuntimeError):
            rf_current = rf_beam_current(
                self.beam,
                self.profile,
                self.omega,
                use_lowpass_filter=False,
                external_reference=False,
                downsample={"Ts": 25e-9},
            )

    def test_debug_messages_when_enabled(self):
        self.profile.hist_y[:] = 1000.0

        with self.assertLogs(
            "blond.physics.feedbacks.helpers", level="DEBUG"
        ) as logs:
            rf_beam_current(
                self.beam,
                self.profile,
                self.omega,
                use_lowpass_filter=False,
            )

        messages = "\n".join(logs.output)
        self.assertIn("total charge", messages)
        self.assertIn("RF beam charge", messages)


class TestIQ(BLonDTestCase):
    # Run before every test
    def setUp(self, f_rf=200.1e6, T_s=5e-10, n=1000):
        self.f_rf = f_rf  # initial frequency in Hz
        self.T_s = T_s  # sampling time
        self.n = n  # number of points

    # Run after every test
    def tearDown(self):
        del self.f_rf
        del self.T_s
        del self.n

    def test_1(self):
        # Define signal in range (-pi, pi)
        phases = np.pi * (
            np.fmod(2 * np.arange(self.n) * self.f_rf * self.T_s, 2) - 1
        )
        signal = np.cos(phases) + 1j * np.sin(phases)
        # From IQ to polar
        amplitude, phase = cartesian_to_polar(signal)

        # Drop some digits to avoid rounding errors
        amplitude = np.around(amplitude, 12)
        phase = np.around(phase, 12)
        phases = np.around(phases, 12)
        self.assertSequenceEqual(
            amplitude.tolist(),
            np.ones(self.n).tolist(),
            msg="In TestIQ test_1, amplitude is not correct",
        )
        self.assertSequenceEqual(
            phase.tolist(),
            phases.tolist(),
            msg="In TestIQ test_1, phase is not correct",
        )

    def test_2(self):
        # Define signal in range (-pi, pi)
        phase = np.pi * (
            np.fmod(2 * np.arange(self.n) * self.f_rf * self.T_s, 2) - 1
        )
        amplitude = np.ones(self.n)
        # From polar to IQ
        signal = polar_to_cartesian(amplitude, phase)

        # Drop some digits to avoid rounding errors
        signal_real = np.around(signal.real, 12)
        signal_imag = np.around(signal.imag, 12)
        theor_real = np.around(np.cos(phase), 12)  # what it should be
        theor_imag = np.around(np.sin(phase), 12)  # what it should be
        self.assertSequenceEqual(
            signal_real.tolist(),
            theor_real.tolist(),
            msg="In TestIQ test_2, real part is not correct",
        )
        self.assertSequenceEqual(
            signal_imag.tolist(),
            theor_imag.tolist(),
            msg="In TestIQ test_2, imaginary part is not correct",
        )

    def test_3(self):
        # Define signal in range (-pi, pi)
        phase = np.pi * (
            np.fmod(2 * np.arange(self.n) * self.f_rf * self.T_s, 2) - 1
        )
        amplitude = np.ones(self.n)
        # Forwards and backwards transform
        signal = polar_to_cartesian(amplitude, phase)
        amplitude_new, phase_new = cartesian_to_polar(signal)

        # Drop some digits to avoid rounding errors
        phase = np.around(phase, 11)
        amplitude = np.around(amplitude, 11)
        amplitude_new = np.around(amplitude_new, 11)
        phase_new = np.around(phase_new, 11)
        self.assertSequenceEqual(
            phase.tolist(),
            phase_new.tolist(),
            msg="In TestIQ test_3, phase is not correct",
        )
        self.assertSequenceEqual(
            amplitude.tolist(),
            amplitude_new.tolist(),
            msg="In TestIQ test_3, amplitude is not correct",
        )

    def test_4(self):
        # Define signal in range (-pi, pi)
        phase = np.pi * (
            np.fmod(2 * np.arange(self.n) * self.f_rf * self.T_s, 2) - 1
        )
        signal = np.cos(phase) + 1j * np.sin(phase)
        # Forwards and backwards transform
        amplitude, phase = cartesian_to_polar(signal)
        signal_new = polar_to_cartesian(amplitude, phase)

        # Drop some digits to avoid rounding errors
        signal_real = np.around(signal.real, 11)
        signal_imag = np.around(signal.imag, 11)
        signal_real_2 = np.around(np.real(signal_new), 11)
        signal_imag_2 = np.around(np.imag(signal_new), 11)
        self.assertSequenceEqual(
            signal_real.tolist(),
            signal_real_2.tolist(),
            msg="In TestIQ test_4, real part is not correct",
        )
        self.assertSequenceEqual(
            signal_imag.tolist(),
            signal_imag_2.tolist(),
            msg="In TestIQ test_4, imaginary part is not correct",
        )


if __name__ == "__main__":
    unittest.main()
