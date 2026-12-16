"""The particle decay must be applied exactly once when mixing in Xsuite.

Xsuite has no particle decay, so BLonD alone decays the beam, by the
reference time that passes in each ring element (wrapped Xsuite lines
included). If Xsuite ever decays particles too, the decay would be applied
twice; `TestXsuiteDoesNotDecay` is there to notice that.
"""

import unittest

import numpy as np
import pytest
from scipy.constants import c

xt = pytest.importorskip("xtrack")

from blond import (  # noqa: E402
    Beam,
    ConstantMagneticCycle,
    DriftSimple,
    Ring,
    Simulation,
    SingleHarmonicRFStation,
    backend,
    copy_to_cpu,
    mu_plus,
)
from blond.core.beam.flags import BeamFlags  # noqa: E402
from blond.interfaces.xsuite.elements import (  # noqa: E402
    WrapBlond4Xsuite,
    WrapXsuite4Blond,
)
from blond.testing.backend_testing import BLonDTestCase  # noqa: E402
from tests.integration.xsuite._lhc_harness import (  # noqa: E402
    matched_context,
)

CIRCUMFERENCE = 5990.0  # m
GAMMA = 1000.0
TOTAL_ENERGY = GAMMA * mu_plus.mass  # eV
MOMENTUM = float(np.sqrt(TOTAL_ENERGY**2 - mu_plus.mass**2))  # eV/c
INTENSITY = 2.7e12
N_MACROPARTICLES = 1000
N_TURNS = 50
PDG_ID_MU_PLUS = -13


def _surviving_fraction() -> float:
    """Fraction of muons that survive `N_TURNS`, if decayed once."""
    velocity = MOMENTUM / TOTAL_ENERGY * c
    time_elapsed = N_TURNS * CIRCUMFERENCE / velocity
    return float(np.exp(-time_elapsed * mu_plus.user_decay_rate / GAMMA))


def _xsuite_drift_line(length: float) -> xt.Line:
    return xt.Line(elements=[xt.Drift(length=length)], element_names=["d"])


def _xsuite_muons() -> xt.Particles:
    return xt.Particles(
        _context=matched_context(),
        p0c=MOMENTUM,
        mass0=mu_plus.mass,
        q0=mu_plus.charge,
        pdg_id=PDG_ID_MU_PLUS,
        zeta=np.zeros(N_MACROPARTICLES),
        ptau=np.zeros(N_MACROPARTICLES),
        weight=np.full(N_MACROPARTICLES, INTENSITY / N_MACROPARTICLES),
    )


class TestDecayIsAppliedOnce(BLonDTestCase):
    """Wrapped Xsuite lines decay the beam like a native BLonD drift."""

    def _track(self, drifts, decay_active: bool) -> Beam:
        ring = Ring(circumference=CIRCUMFERENCE)
        rf_station = SingleHarmonicRFStation(
            voltage=0.0, phi_rf=0.0, harmonic=1
        )
        ring.add_elements(
            (rf_station, *drifts), reorder=False, section_index=0
        )
        beam = Beam(
            intensity=INTENSITY,
            particle_type=mu_plus,
            decay_active=decay_active,
        )
        beam.setup_beam(
            dt=backend.zeros(N_MACROPARTICLES),
            dE=backend.zeros(N_MACROPARTICLES),
            reference_total_energy=TOTAL_ENERGY,
        )
        simulation = Simulation(
            ring=ring,
            magnetic_cycle=ConstantMagneticCycle(
                value=MOMENTUM,
                reference_particle=mu_plus,
                in_unit="momentum",
            ),
        )
        simulation.run_simulation(
            beams=(beam,), n_turns=N_TURNS, show_progressbar=False
        )
        return beam

    @staticmethod
    def _blond_drift(orbit_length: float) -> DriftSimple:
        return DriftSimple(
            orbit_length=orbit_length, momentum_compaction_factor=1e-3
        )

    @staticmethod
    def _xsuite_drift(orbit_length: float) -> WrapXsuite4Blond:
        return WrapXsuite4Blond(_xsuite_drift_line(orbit_length))

    def test_muon_beam_decays_once(self):
        # guard: decaying twice must be far outside the tolerance
        self.assertLess(_surviving_fraction(), 0.7)

        half = CIRCUMFERENCE / 2
        rings = {
            "only BLonD": (self._blond_drift(CIRCUMFERENCE),),
            "only Xsuite": (self._xsuite_drift(CIRCUMFERENCE),),
            "mixed": (self._blond_drift(half), self._xsuite_drift(half)),
        }
        for name, drifts in rings.items():
            with self.subTest(ring=name):
                beam = self._track(drifts, decay_active=True)
                self.assertAlmostEqual(
                    beam.intensity / INTENSITY,
                    _surviving_fraction(),
                    places=10,
                )
                # the decay reduces the intensity, it does not also lose
                # macroparticles
                np.testing.assert_array_equal(
                    copy_to_cpu(beam.read_partial_flags()),
                    BeamFlags.ACTIVE.value,
                )

    def test_decay_switched_off(self):
        beam = self._track(
            (self._xsuite_drift(CIRCUMFERENCE),), decay_active=False
        )
        self.assertEqual(beam.intensity, INTENSITY)


class TestXsuiteDoesNotDecay(BLonDTestCase):
    """Xsuite must leave muons alone, otherwise BLonD decays them again."""

    def _assert_not_decayed(self, particles: xt.Particles) -> None:
        message = (
            "Xsuite changed the number of muons. If it supports particle "
            "decay now, `WrapXsuite4Blond` must not apply it twice."
        )
        np.testing.assert_array_equal(
            copy_to_cpu(particles.state), 1, err_msg=message
        )
        np.testing.assert_array_equal(
            copy_to_cpu(particles.weight),
            INTENSITY / N_MACROPARTICLES,
            err_msg=message,
        )
        np.testing.assert_array_equal(
            copy_to_cpu(particles.pdg_id), PDG_ID_MU_PLUS, err_msg=message
        )

    def test_xsuite_line(self):
        line = _xsuite_drift_line(CIRCUMFERENCE)
        line.build_tracker(_context=matched_context())
        particles = _xsuite_muons()
        line.track(particles, num_turns=N_TURNS)
        self._assert_not_decayed(particles)

    def test_blond_element_in_xsuite_line(self):
        # Xsuite owns the loop, no BLonD reference time passes
        wrapper = WrapBlond4Xsuite(
            SingleHarmonicRFStation.headless(
                section_index=0,
                voltage=0.0,
                phi_rf=0.0,
                harmonic=1,
                circumference=CIRCUMFERENCE,
                beam_reference_beta=MOMENTUM / TOTAL_ENERGY,
                magnetic_cycle=None,
            )
        )
        particles = _xsuite_muons()
        for _ in range(N_TURNS):
            wrapper.track(particles)
        self._assert_not_decayed(particles)
        self.assertAlmostEqual(
            wrapper._beam.intensity / INTENSITY, 1.0, places=12
        )


if __name__ == "__main__":
    unittest.main()
