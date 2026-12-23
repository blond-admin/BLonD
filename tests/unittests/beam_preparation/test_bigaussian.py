import unittest
from unittest import mock

import numpy as np

from blond import (
    Beam,
    BiGaussian,
    SingleHarmonicRFStation,
    backend,
    copy_to_cpu,
)
from blond.beam_preparation.bigaussian import (
    _get_dE_from_dt,
    _get_dE_from_dt_core,
)
from blond.testing.backend_testing import BLonDTestCase
from blond.testing.simulation import ExampleSimulation01


class TestFunctions(BLonDTestCase):
    def test__get_dE_from_dt_core(self):
        dE_amplitude = _get_dE_from_dt_core(
            beta=0.99,
            dt_amplitude=0.1,
            energy=1e9,
            eta0=0.1,
            harmonic=1,
            omega_rf=400e3,
            particle_charge=1,
            phi_rf=2,
            phi_s=2,
            voltage=1e3,
        )

        self.assertEqual(dE_amplitude, 336852503.57639045)  # pinned to some
        # random values.
        # would be better if this would be pinned to a theoretic expected value

    @unittest.skip("Implement phi_s in RF first")  # TODO
    def test_get_dE_from_dt(self):
        dE_amplitude = _get_dE_from_dt(
            simulation=ExampleSimulation01().simulation, dt_amplitude=0.1
        )
        self.assertEqual(dE_amplitude, 0)


class TestBiGaussian(BLonDTestCase):
    def test___init__(self):
        bi_gaussian = BiGaussian(
            n_macroparticles=10,
            sigma_dt=50e-9,
            sigma_dE=None,
            reinsertion=False,
            seed=0,
        )

    def test_prepare_beam(self):
        simulation_ = ExampleSimulation01()
        bi_gaussian = BiGaussian(
            n_macroparticles=1e4,
            sigma_dt=50e-9,
            sigma_dE=None,
            reinsertion=False,
            seed=0,
        )
        bi_gaussian.prepare_beam(
            simulation=simulation_.simulation, beam=simulation_.beam1
        )
        self.assertAlmostEqual(
            float(np.std(simulation_.beam1.read_partial_dt())), 50e-9
        )

    def test_counter_rotating_negative_beam_matches_like_its_mirror(self):
        """A counter-rotating mu- is matched like a co-rotating mu+.

        Every RF kick uses the direction-signed charge, so the two see the
        same bucket. Matching with the raw charge put the mu- bunch in the
        bucket of a negative charge, half an RF period away, where it is
        mismatched and filaments.
        """
        from blond import (
            Beam,
            DriftSimple,
            MagneticCyclePerTurn,
            Ring,
            Simulation,
            momentum_compaction_factor,
            mu_minus,
            mu_plus,
        )

        prepared = []
        for particle_type, counter_rotating in (
            (mu_plus, False),
            (mu_minus, True),
        ):
            ring = Ring(circumference=5990.0)
            station = SingleHarmonicRFStation(
                harmonic=25900, voltage=20e9, phi_rf=0.0
            )
            drift = DriftSimple(
                orbit_length=5990.0,
                momentum_compaction_factor=momentum_compaction_factor(
                    transition_gamma=31.0
                ),
            )
            ring.add_elements((station, drift), reorder=False)
            cycle = MagneticCyclePerTurn(
                value_init=63e9,
                values_after_turn=np.linspace(63e9 + 15e9, 63e9 + 30e9, 2),
                reference_particle=mu_plus,
                in_unit="total energy",
            )
            simulation = Simulation(ring=ring, magnetic_cycle=cycle)
            beam = Beam(
                intensity=1e9,
                particle_type=particle_type,
                is_counter_rotating=counter_rotating,
            )
            simulation.prepare_beam(
                beam=beam,
                preparation_routine=BiGaussian(
                    n_macroparticles=2000,
                    sigma_dt=5e-12,
                    sigma_dE=None,
                    reinsertion=True,
                    seed=3,
                ),
            )
            prepared.append(
                (
                    np.asarray(beam.read_partial_dt()).copy(),
                    np.asarray(beam.read_partial_dE()).copy(),
                )
            )
        (dt_plus, dE_plus), (dt_minus, dE_minus) = prepared
        np.testing.assert_allclose(dt_minus, dt_plus, rtol=0, atol=1e-18)
        np.testing.assert_allclose(dE_minus, dE_plus, rtol=1e-12)

    def test_reinsertion_gives_up_instead_of_spinning_forever(self):
        """A bucket no sample can land in must raise, not hang.

        ``reinsertion=True`` re-draws the particles that fell outside the
        separatrix until none is left.  When the separatrix admits (almost)
        nothing -- e.g. a design RF phase that degenerates the single-RF
        bucket, or a sigma far wider than the bucket -- no draw ever
        succeeds and the loop cannot terminate.  Spinning forever is the
        worst possible failure mode: it is indistinguishable from a slow
        run and burns CPU silently (one occurrence cost ~3.3 CPU-hours
        before it was noticed).  It has to give up and say why.
        """
        simulation_ = ExampleSimulation01()
        station = simulation_.simulation.ring.elements.get_element(
            SingleHarmonicRFStation, recursive=False
        )
        # pi / 2 degenerates the bucket this matcher searches.
        station.phi_rf_design = np.pi / 2.0
        bi_gaussian = BiGaussian(
            n_macroparticles=64,
            sigma_dt=50e-9,
            sigma_dE=None,
            reinsertion=True,
            seed=0,
        )
        with self.assertRaises(ValueError) as raised:
            bi_gaussian.prepare_beam(
                simulation=simulation_.simulation, beam=simulation_.beam1
            )
        message = str(raised.exception)
        # The diagnostic must be actionable: how many are still outside,
        # and what to change.
        self.assertIn("reinsertion", message)
        self.assertIn("separatrix", message)
        self.assertIn("phi_rf_design", message)

    def test_prepare_beam2(self):
        simulation_ = ExampleSimulation01()
        bi_gaussian = BiGaussian(
            n_macroparticles=1e4,
            sigma_dt=50e-9,
            sigma_dE=60e9,
            reinsertion=False,
            seed=0,
        )
        bi_gaussian.prepare_beam(
            simulation=simulation_.simulation, beam=simulation_.beam1
        )
        self.assertAlmostEqual(
            float(np.std(simulation_.beam1.read_partial_dt()) / 50e-9),
            1,
            places=1,  # low precision because of few
            # particles in this testcase
        )
        self.assertAlmostEqual(
            float(np.std(simulation_.beam1.read_partial_dE()) / 60e9),
            1,
            places=1,  # low precision because of
            # few particles in this testcase
        )


class TestBiGaussianHandsOverArrays(BLonDTestCase):
    def test_prepare_beam_does_not_copy(self):
        simulation_ = ExampleSimulation01()
        bi_gaussian = BiGaussian(
            n_macroparticles=100, sigma_dt=50e-9, reinsertion=False, seed=0
        )
        with mock.patch.object(
            Beam, "setup_beam", autospec=True, side_effect=Beam.setup_beam
        ) as setup_beam:
            bi_gaussian.prepare_beam(
                simulation=simulation_.simulation, beam=simulation_.beam1
            )
        self.assertIs(setup_beam.call_args.kwargs["copy"], False)


class TestBiGaussianBackendDependentRandomNumbers(BLonDTestCase):
    def _prepare(self, **kwargs):
        simulation_ = ExampleSimulation01()
        BiGaussian(
            n_macroparticles=1000,
            sigma_dt=0.3e-9,
            reinsertion=True,
            seed=3,
            **kwargs,
        ).prepare_beam(
            simulation=simulation_.simulation, beam=simulation_.beam1
        )
        return copy_to_cpu(simulation_.beam1.read_partial_dt())

    def test_change_nothing_on_cpu(self):
        if backend.is_gpu:
            self.skipTest("Only on a CPU backend")
        np.testing.assert_array_equal(
            self._prepare(backend_dependent_random_numbers=True),
            self._prepare(),
        )


if __name__ == "__main__":
    unittest.main()
