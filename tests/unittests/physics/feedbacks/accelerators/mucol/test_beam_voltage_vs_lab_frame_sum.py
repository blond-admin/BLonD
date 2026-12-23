"""
Beam-induced voltage on a multi-section ramp against a lab-frame sum.

A cavity has one resonance: the design RF of the ring segment the beam is
in, plus the constant ``delta_omega_cavity_resonance``. The voltage the
station applies must therefore equal the sum over all earlier deposits, each
ringing with the phase ``sum_k omega_k T_k`` over the ring segments since.
The reference takes the segments from the energy programme alone
(:class:`DesignClock`); no envelope, grid or frame of the feedback enters.
"""

import unittest

import numpy as np

from blond.testing.backend_testing import BLonDTestCase

from .ramped_ring import lab_frame_beam_voltage, track_ramped_ring


class TestBeamVoltageMatchesLabFrameSum(BLonDTestCase):
    """The undriven station applies the lab-frame sum of all deposits."""

    N_TURNS = 5
    CURVATURE = 0.5
    # Relative peak error of a passage. The sum and the envelope share the
    # bins but not the rule that integrates over them; the present
    # discretisation leaves up to 4e-6.
    TOLERANCE = 1e-5

    def _worst_error(self, n_sections, two_beams, delta_omega) -> float:
        """
        Largest relative error of any passage of any station.

        Parameters
        ----------
        n_sections
            RF stations in the ring.
        two_beams
            Track a counter-rotating beam too.
        delta_omega
            Cavity resonance offset [rad/s].

        Returns
        -------
        error
            Peak voltage error over the peak reference voltage.
        """
        ring = track_ramped_ring(
            n_sections=n_sections,
            n_turns=self.N_TURNS,
            two_beams=two_beams,
            curvature=self.CURVATURE,
            delta_omega=delta_omega,
            driven=False,
        )
        worst = 0.0
        for passages in ring.passages:
            self.assertEqual(len(passages), self.N_TURNS * (1 + two_beams))
            # The clock of the test is the clock of the simulation.
            np.testing.assert_allclose(
                [passage.time for passage in passages],
                ring.clock.visit_time[[p.visit for p in passages]],
                rtol=1e-12,
            )
            references = lab_frame_beam_voltage(
                passages, ring.clock, ring.n_cavities, delta_omega
            )
            for passage, reference in zip(passages, references, strict=True):
                error = np.max(np.abs(passage.applied_voltage - reference))
                worst = max(worst, error / np.max(np.abs(reference)))
        return worst

    def test_curved_ramp(self):
        """Two and four sections, on resonance and detuned."""
        for n_sections, two_beams in ((2, False), (4, True)):
            for delta_omega in (0.0, -2.0 * np.pi * 2.0e3):
                with self.subTest(
                    n_sections=n_sections,
                    two_beams=two_beams,
                    delta_omega=delta_omega,
                ):
                    self.assertLess(
                        self._worst_error(n_sections, two_beams, delta_omega),
                        self.TOLERANCE,
                    )


if __name__ == "__main__":
    unittest.main()
