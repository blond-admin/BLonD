# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""
Unit tests of the reference-side beam-loading feedforward.

The generator PI regulates the antenna voltage to one scalar setpoint. On
a ring where the beam takes a large bite out of the cavity once per
passage, that setpoint is a target the loop cannot hold: it saturates on
the ripple, and because the anti-windup freezes the integral whenever the
output is clamped, the loop then cannot accumulate the steady term
either. The ripple steals the integrator.

The feedforward adds a **per-cell** term to the reference, so that the
loop regulates to the voltage it can actually hold -- setpoint plus the
predicted beam-induced ripple -- and spends its authority only on what is
left. It does not remove the ripple from the beam's view; nothing the
klystron can produce would (on the muon-collider RCS1 the RF beam current
peaks near 1100 A against 5 mA of generator headroom). It frees the
loop's authority for whatever else needs it, such as a beam phase loop.
"""

import unittest

import numpy as np

from blond.physics.feedbacks.control_law_kernels import envelope_pi_scan
from blond.testing.backend_testing import BLonDTestCase


class _Span:
    """One synthetic coarse-grid span, with every kernel argument."""

    def __init__(self, n_cells=64, setpoint=3.0e7 + 0.0j, max_output=np.inf):
        self.n_cells = n_cells
        self.setpoint = setpoint
        self.max_output = max_output
        #: Generator-sourced voltage seeding cell 0. Seed it at the
        #: setpoint to start from steady state, so that the only error
        #: the loop sees is the one the beam makes.
        self.voltage_gen_init = 0.0 + 0.0j
        self.voltage_beam_init = 0.0 + 0.0j
        ones = np.ones(n_cells, dtype=np.complex128)
        # A lossless, undetuned cavity: the propagator is unity, so the
        # arithmetic under test is the controller's and not the cavity's.
        self.voltage_multiplier = ones.copy()
        self.drive_weight = ones.copy()
        self.omega_times_dt = np.full(n_cells, 1.0e-3)
        self.beam_current = np.zeros(n_cells, dtype=np.complex128)
        self.generator_frame_rotation = ones.copy()
        self.pi_error_frame_rotation = ones.copy()
        self.beam_step_rotation = ones.copy()

    def run(
        self,
        feedforward=None,
        bias=0.05 + 0.0j,
        gain_proportional=1.0e-9,
        gain_integral=1.0e-6,
    ):
        """
        Scan the span and return the generator current it commanded.

        Parameters
        ----------
        feedforward
            Per-cell reference feedforward [V], or ``None`` for the
            scalar setpoint alone.
        bias
            Generator current bias ``I_0`` [A].
        gain_proportional, gain_integral
            PI gains [A/V] and [A/(V s)].

        Returns
        -------
        generator_current, voltage, voltage_beam
            The commanded current, the antenna voltage and its
            beam-sourced component, per cell.
        """
        if feedforward is None:
            feedforward = np.zeros(self.n_cells, dtype=np.complex128)
        voltage_gen_out = np.empty(self.n_cells, dtype=np.complex128)
        voltage_beam_out = np.empty(self.n_cells, dtype=np.complex128)
        voltage_out = np.empty(self.n_cells, dtype=np.complex128)
        generator_current_out = np.full(
            self.n_cells, bias, dtype=np.complex128
        )
        envelope_pi_scan(
            self.voltage_multiplier,
            self.drive_weight,
            self.omega_times_dt,
            self.beam_current,
            voltage_gen_out,
            voltage_beam_out,
            voltage_out,
            generator_current_out,
            self.voltage_gen_init,
            self.voltage_beam_init,
            bias,
            100.0,
            self.generator_frame_rotation,
            self.pi_error_frame_rotation,
            self.beam_step_rotation,
            1,
            0,
            self.setpoint,
            feedforward,
            # No drive-side feedforward: this module is about the
            # reference-side term (see test_feedforward_table.py).
            np.zeros(self.n_cells, dtype=np.complex128),
            1.0e9,
            gain_proportional,
            gain_integral,
            bias,
            np.zeros(1, dtype=np.complex128),
            0,
            0.0 + 0.0j,
            self.max_output,
        )
        return generator_current_out, voltage_out, voltage_beam_out


class _PeriodicallyLoadedCavity:
    """A lossy cavity in periodic steady state under a train of bunches.

    One bunch every ``PERIOD`` cells; the beam-sourced voltage starts on
    its periodic solution, and the generator bias is the one that puts the
    mean of the total voltage on the setpoint.
    """

    PERIOD = 32
    N_PERIODS = 60
    #: Mean beam-induced voltage over the setpoint.
    BEAM_LOADING = 0.2
    #: Decay of the envelope per cell.
    DECAY = 1.0 / 200.0
    #: Voltage a unit drive current adds per cell, ``omega dt (R/Q)`` [V/A].
    VOLTAGE_PER_AMPERE = 1.0e3
    #: Correction of a voltage error per cell by the proportional term.
    LOOP_GAIN = 0.1
    setpoint = 3.0e7 + 0.0j

    def __init__(self):
        n_cells = self.PERIOD * self.N_PERIODS
        self.span = _Span(n_cells=n_cells, setpoint=self.setpoint)
        multiplier = np.exp(-self.DECAY)
        weight = -np.expm1(-self.DECAY) / self.DECAY
        self.span.voltage_multiplier *= multiplier
        self.span.drive_weight *= weight
        self.span.omega_times_dt[:] = self.VOLTAGE_PER_AMPERE / 100.0

        # Steady voltage per ampere of constant drive.
        voltage_per_current = self.VOLTAGE_PER_AMPERE / self.DECAY
        steady_beam_voltage = -self.BEAM_LOADING * self.setpoint
        mean_beam_current = -2.0 * steady_beam_voltage / voltage_per_current
        self.span.beam_current[:: self.PERIOD] = (
            mean_beam_current * self.PERIOD
        )
        kick = (
            -0.5
            * mean_beam_current
            * self.PERIOD
            * self.VOLTAGE_PER_AMPERE
            * weight
        )
        # Periodic solution: value just before a bunch's cell.
        self.span.voltage_beam_init = (
            kick
            * multiplier ** (self.PERIOD - 1)
            / (1.0 - multiplier**self.PERIOD)
        )
        self.span.voltage_gen_init = self.setpoint - steady_beam_voltage
        self.matched_bias = complex(
            self.span.voltage_gen_init / voltage_per_current
        )

    def run(self, feedforward):
        """
        Close the loop on the loaded cavity.

        Parameters
        ----------
        feedforward
            Per-cell reference feedforward [V], or ``None``.

        Returns
        -------
        generator_current, voltage
            The commanded current and the antenna voltage per cell.
        """
        gain_proportional = self.LOOP_GAIN / self.VOLTAGE_PER_AMPERE
        # The sample time is omega_times_dt / 1e9; the integral takes over
        # a proportional correction in 20 samples.
        sample_time = self.span.omega_times_dt[0] / 1.0e9
        generator_current, voltage, _ = self.span.run(
            feedforward=feedforward,
            bias=self.matched_bias,
            gain_proportional=gain_proportional,
            gain_integral=gain_proportional / (20.0 * sample_time),
        )
        return generator_current, voltage

    def beam_voltage(self):
        """
        Beam-sourced voltage, which the generator loop cannot change.

        Returns
        -------
        voltage_beam
            One value per cell [V].
        """
        return self.span.run(bias=self.matched_bias)[2]

    def last_period_mean(self, voltage):
        """
        Mean over the last bunch period.

        Parameters
        ----------
        voltage
            One value per cell [V].

        Returns
        -------
        mean
            The mean of the last ``PERIOD`` cells [V].
        """
        return complex(voltage[-self.PERIOD :].mean())


class TestFeedforwardEntersTheReference(BLonDTestCase):
    """The per-cell term is added to the setpoint the loop regulates to."""

    def test_a_zero_feedforward_is_bit_neutral(self):
        """Off by default: an all-zero table must change nothing.

        The term is added to the reference, so a zero table adds an exact
        zero and every bit of the commanded current must be unchanged.
        """
        span = _Span()
        without, _, _ = span.run(feedforward=None)
        zeros = np.zeros(span.n_cells, dtype=np.complex128)
        with_zeros, _, _ = span.run(feedforward=zeros)
        np.testing.assert_array_equal(without, with_zeros)

    def test_the_feedforward_shifts_the_error_by_its_own_value(self):
        """A constant offset in the reference is a constant in the error.

        A uniform feedforward ``d`` is indistinguishable from raising the
        scalar setpoint by ``d``, which is the defining property of a
        reference-side term.
        """
        span = _Span()
        offset = 1.0e5 + 0.0j
        shifted, _, _ = span.run(
            feedforward=np.full(span.n_cells, offset, dtype=np.complex128)
        )
        raised = _Span(setpoint=span.setpoint + offset).run()[0]
        np.testing.assert_allclose(shifted, raised, rtol=0.0, atol=0.0)

    def test_it_is_read_per_cell_and_not_once_per_span(self):
        """Two cells with different entries must see different references.

        A term that only ever sat on the span would be useless: the
        ripple it has to cancel lives inside one passage.
        """
        span = _Span(n_cells=8)
        table = np.zeros(span.n_cells, dtype=np.complex128)
        table[4:] = 1.0e5 + 0.0j
        current, _, _ = span.run(feedforward=table)
        flat = span.run()[0]
        np.testing.assert_array_equal(current[:4], flat[:4])
        self.assertNotEqual(complex(current[5]), complex(flat[5]))


class TestFeedforwardMakesTheLoopBlindToTheBeam(BLonDTestCase):
    """The defining property, and the authority it hands back."""

    #: Clamp just above the bias, as on RCS1 where the klystron budget
    #: leaves the loop under 10 % of its operating point in hand.
    MAX_OUTPUT = 0.0548
    BIAS = 0.05 + 0.0j

    def _span(self, max_output=np.inf):
        """A span seeded at its setpoint, so only the beam makes error."""
        span = _Span(n_cells=96, max_output=max_output)
        span.voltage_gen_init = span.setpoint
        return span

    def _with_beam(self, span, current=2.0e8):
        """Give the span a bunch every 32 cells."""
        span.beam_current = np.zeros(span.n_cells, dtype=np.complex128)
        span.beam_current[::32] = current + 0.0j
        return span

    def test_feeding_the_beam_voltage_forward_is_exactly_a_beam_free_loop(
        self,
    ):
        """The property that defines the term, and it holds bit-exactly.

        The loop forms ``error = setpoint + feedforward - V``, and ``V``
        is the sum of a beam-sourced and a generator-sourced component.
        Feed the beam-sourced component forward and it cancels out of the
        error identically, leaving ``setpoint - V_gen``: the very error a
        loop with no beam at all would see. The generator component
        depends only on the commanded current, so the two runs then track
        each other cell for cell, with nothing left to round.
        """
        beam_free, _, _ = self._span().run(bias=self.BIAS)
        loaded = self._with_beam(self._span())
        unfed, _, beam_voltage = loaded.run(bias=self.BIAS)
        fed, _, _ = loaded.run(feedforward=beam_voltage, bias=self.BIAS)
        np.testing.assert_array_equal(fed, beam_free)
        # ... and the beam really was making the loop work, unfed.
        self.assertGreater(np.abs(unfed - beam_free).max(), 1.0e-3)

    def test_it_takes_the_loop_off_the_clamp(self):
        """The product: authority, where the clamp was eating all of it.

        With the beam's bite in the reference the loop sits at its bias
        with the whole klystron margin unspent, which is what a beam
        phase loop writing ``phi_rf_loop`` needs. Without it the loop is
        railed and has none.
        """
        loaded = self._with_beam(self._span(max_output=self.MAX_OUTPUT))
        unfed, _, beam_voltage = loaded.run(bias=self.BIAS)
        fed, _, _ = loaded.run(feedforward=beam_voltage, bias=self.BIAS)
        at_clamp = self.MAX_OUTPUT * (1.0 - 1.0e-12)
        self.assertGreater(np.mean(np.abs(unfed) >= at_clamp), 0.9)
        self.assertEqual(np.sum(np.abs(fed) >= at_clamp), 0)
        self.assertGreater((self.MAX_OUTPUT - np.abs(fed)).min(), 0.0)

    def test_only_the_ripple_belongs_in_the_table_on_a_real_ring(self):
        """Feeding the steady part forward too makes the cavity sag by it.

        A generator bias matched to the *loaded* operating point already
        replaces the average beam loading. Fed only the ripple, the loop
        sees no error, stays at that bias and the mean voltage is the
        setpoint. Fed the whole beam-sourced voltage, it regulates to a
        reference that is low by the mean beam voltage as well, and the
        mean voltage ends up below the setpoint by exactly that.
        """
        ring = _PeriodicallyLoadedCavity()
        beam_voltage = ring.beam_voltage()
        steady_part = beam_voltage.mean()
        # The beam takes a fifth of the setpoint on average, and the
        # ripple about that average is not small either.
        self.assertAlmostEqual(
            abs(steady_part) / ring.setpoint, ring.BEAM_LOADING, places=9
        )
        self.assertGreater(
            np.ptp(beam_voltage.real), 0.01 * abs(ring.setpoint)
        )

        ripple_current, ripple_voltage = ring.run(beam_voltage - steady_part)
        _, full_voltage = ring.run(beam_voltage)

        # Ripple alone: nothing left for the loop to do, setpoint held.
        np.testing.assert_allclose(
            ripple_current, ring.matched_bias, rtol=1.0e-9
        )
        self.assertAlmostEqual(
            ring.last_period_mean(ripple_voltage) / ring.setpoint,
            1.0,
            places=9,
        )
        # Whole beam voltage: the mean is lost by the steady part.
        self.assertAlmostEqual(
            (ring.last_period_mean(full_voltage) - ring.setpoint)
            / steady_part,
            1.0,
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
