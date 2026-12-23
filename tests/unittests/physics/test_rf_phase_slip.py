r"""Phase slip of an RF station from an RF frequency correction.

An RF station running at :math:`\omega_{rf} = \omega_{rf,d} +
\Delta\omega_{rf}` instead of its design frequency :math:`\omega_{rf,d} =
2\pi h / T_{rev}` gains, relative to the design RF, the phase
:math:`\Delta\omega_{rf} T_{rev}` per turn. BLonD tracks turn by turn, so
in turn :math:`k` the beam sees the sum over the turns before:

.. math::
    \Delta\varphi_{rf,k} = \sum_{j=0}^{k-1} \Delta\omega_{rf,j}
    T_{rev,j} = \sum_{j=0}^{k-1} \frac{2\pi h\,
    \Delta\omega_{rf,j}}{\omega_{rf,d,j}}

where :math:`T_{rev,j}` is the revolution period of the reference particle
in turn :math:`j`, given by its momentum and the circumference. The tests
check that phase in full simulation runs against values computed here from
the reference momentum, not from the RF station.
"""

import unittest

import numpy as np
from scipy.constants import speed_of_light as c0

from blond import (
    Beam,
    DriftSimple,
    MagneticCyclePerTurn,
    MultiHarmonicRFStation,
    Ring,
    Simulation,
    SingleHarmonicRFStation,
    momentum_compaction_factor,
    proton,
)
from blond.testing.backend_testing import BLonDTestCase

CIRCUMFERENCE = 2 * np.pi * 100  # [m]
MOMENTUM_INIT = 2e9  # [eV/c]
N_TURNS = 200


def _revolution_period(momentum: float | np.ndarray) -> float | np.ndarray:
    """Revolution period of a proton at the given momentum, in [s]."""
    beta = momentum / np.hypot(momentum, proton.mass)
    return CIRCUMFERENCE / (beta * c0)


def _run(
    rf_station: SingleHarmonicRFStation | MultiHarmonicRFStation,
    delta_omega_rf: float | np.ndarray,
    momentum_after_turn: np.ndarray,
) -> np.ndarray:
    """Run with a constant frequency correction; return the RF phase offset.

    Returns ``delta_phi_rf`` of the RF station as it was applied in each
    turn, i.e. the phase offset the beam sees at its k-th passage.
    """
    ring = Ring(CIRCUMFERENCE)
    ring.add_elements(
        [
            rf_station,
            DriftSimple(
                orbit_length=CIRCUMFERENCE,
                momentum_compaction_factor=momentum_compaction_factor(
                    transition_gamma=4.4
                ),
            ),
        ]
    )
    simulation = Simulation(
        ring=ring,
        magnetic_cycle=MagneticCyclePerTurn(
            reference_particle=proton,
            value_init=MOMENTUM_INIT,
            values_after_turn=momentum_after_turn,
        ),
    )
    beam = Beam(intensity=1e9, particle_type=proton)
    beam.setup_beam(dt=np.array([1e-8]), dE=np.array([0.0]))
    rf_station.delta_omega_rf = delta_omega_rf

    phase_in_turn = []

    def record(simulation, beam):
        phase_in_turn.append(np.copy(rf_station.delta_phi_rf))

    simulation.run_simulation(
        beams=(beam,),
        n_turns=len(momentum_after_turn),
        callbacks=record,
        show_progressbar=False,
    )
    return np.array(phase_in_turn)


class TestPhaseSlipAtConstantEnergy(BLonDTestCase):
    r"""At constant energy every turn lasts :math:`T_{rev}`.

    A constant :math:`\Delta\omega_{rf}` then adds :math:`\Delta\omega_{rf}
    T_{rev} = 2\pi h \Delta\omega_{rf} / \omega_{rf,d}` per turn. The
    revolution period belongs to the reference particle, not to the RF, so
    the divisor is the design frequency, never :math:`\omega_{rf}` itself:
    that would make the slip
    :math:`\Delta\omega_{rf} T_{rev} (1 - \Delta\omega_{rf} /
    \omega_{rf,d} + \ldots)`, an error of second order that has the same
    sign every turn and so grows without bound.
    """

    DELTA_OMEGA_RF = 2 * np.pi * 1e3  # [rad/s], 3e-4 of omega_rf_design

    def _expected_phase(self, delta_omega_rf):
        revolution_period = _revolution_period(MOMENTUM_INIT)
        # the beam sees in turn k the slip of the turns 0 .. k-1
        n_completed_turns = np.arange(N_TURNS)
        return np.multiply.outer(
            n_completed_turns, delta_omega_rf * revolution_period
        )

    def test_single_harmonic_slips_by_frequency_times_period(self):
        phase = _run(
            SingleHarmonicRFStation(harmonic=8, voltage=200e3, phi_rf=0.0),
            delta_omega_rf=self.DELTA_OMEGA_RF,
            momentum_after_turn=np.full(N_TURNS, MOMENTUM_INIT),
        )
        np.testing.assert_allclose(
            phase,
            self._expected_phase(self.DELTA_OMEGA_RF),
            rtol=1e-12,
            atol=0,
        )

    def test_each_harmonic_slips_by_its_frequency_times_period(self):
        # h / omega_rf_design = 1 / omega_rev for every harmonic, so the
        # slip of harmonic i is delta_omega_rf[i] * T_rev
        delta_omega_rf = self.DELTA_OMEGA_RF * np.array([1.0, 2.0])
        phase = _run(
            MultiHarmonicRFStation(
                n_harmonics=2,
                main_harmonic_idx=0,
                harmonic=np.array([8.0, 16.0]),
                voltage=np.array([200e3, 20e3]),
                phi_rf=np.array([0.0, np.pi]),
            ),
            delta_omega_rf=delta_omega_rf,
            momentum_after_turn=np.full(N_TURNS, MOMENTUM_INIT),
        )
        np.testing.assert_allclose(
            phase,
            self._expected_phase(delta_omega_rf),
            rtol=1e-12,
            atol=0,
        )


if __name__ == "__main__":
    unittest.main()
