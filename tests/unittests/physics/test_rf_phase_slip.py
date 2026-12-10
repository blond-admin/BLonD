r"""Phase slip of an RF station from an RF frequency correction.

An RF station running at :math:`\omega_{rf} = \omega_{rf,d} +
\Delta\omega_{rf}` instead of its design frequency :math:`\omega_{rf,d}`
gains, relative to the design RF, the phase

.. math::
    \Delta\varphi_{rf}(t) = \int \Delta\omega_{rf}\, dt

which the beam samples each time the reference particle passes the
station. A frequency correction (e.g. from a beam feedback) is held from
one passage to the next, so between the passages :math:`k` and
:math:`k + 1` the phase grows by :math:`\Delta\omega_{rf,k} (t_{k+1} -
t_k)`. The time between two passages is the revolution period at the
energy the beam carries around the ring, i.e. after the kick of passage
:math:`k`.

BLonD 2 multiplies by the revolution period at the energy *before* the
kick (``omega_rf_d[turn]`` in ``RingAndRFTracker.track``), although its
documentation defines the phase as the integral above (eq. (1-0-1) in
``docs/modules_old/equations_of_motion.rst``). At constant energy the two
agree; on a ramp they differ by :math:`\Delta\omega_{rf,k}
(T_{rev}(E_{k+1}) - T_{rev}(E_k))` per turn, see
`TestPhaseSlipOnEnergyRamp.test_differs_from_blond2_by_change_of_period`.

Every expected value here is computed from the momentum program, not
read back from the RF station.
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
from blond.core.beam.beams import ProbeBeam
from blond.experimental import warmup
from blond.testing.backend_testing import BLonDTestCase

CIRCUMFERENCE = 2 * np.pi * 100  # [m]
MOMENTUM_INIT = 2e9  # [eV/c]
MOMENTUM_GAIN = 1e9  # [eV/c] over N_TURNS, for the ramps
N_TURNS = 200
DELTA_OMEGA_RF = 2 * np.pi * 1e3  # [rad/s], 3e-4 of omega_rf_design


def _revolution_period(momentum: float | np.ndarray) -> float | np.ndarray:
    """Revolution period of a proton at the given momentum, in [s]."""
    beta = momentum / np.hypot(momentum, proton.mass)
    return CIRCUMFERENCE / (beta * c0)


def _momentum_after_turn(cycle: str, n_turns: int = N_TURNS) -> np.ndarray:
    """Momentum program, in [eV/c]: the momentum after the kick of turn k."""
    progress = np.arange(1, n_turns + 1) / n_turns
    if cycle == "constant":
        return np.full(n_turns, MOMENTUM_INIT)
    if cycle == "linear":
        return MOMENTUM_INIT + MOMENTUM_GAIN * progress
    if cycle == "quadratic":
        return MOMENTUM_INIT + MOMENTUM_GAIN * progress**2
    raise ValueError(cycle)


def _period_between_passages(momentum_after_turn: np.ndarray) -> np.ndarray:
    """Time from passage k to passage k + 1, in [s].

    The beam goes around the ring with the energy of the kick of passage
    k, whatever the order of the RF station and the drift.
    """
    return _revolution_period(momentum_after_turn)


def _period_before_kick(momentum_after_turn: np.ndarray) -> np.ndarray:
    """Revolution period at the energy before the kick of passage k, in [s].

    This is what BLonD 2 multiplies the frequency correction of turn k by.
    """
    momentum_before_kick = np.concatenate(
        ([MOMENTUM_INIT], momentum_after_turn[:-1])
    )
    return _revolution_period(momentum_before_kick)


def _phase_at_passages(
    delta_omega_rf_at_passage: np.ndarray, period: np.ndarray
) -> np.ndarray:
    """Phase at passage k: sum of delta_omega_rf_j * period_j for j < k."""
    increments = delta_omega_rf_at_passage * np.reshape(
        period, period.shape + (1,) * (delta_omega_rf_at_passage.ndim - 1)
    )
    return np.concatenate(
        (np.zeros((1,) + increments.shape[1:]), np.cumsum(increments, 0)[:-1])
    )


def _make_simulation(
    rf_station: SingleHarmonicRFStation | MultiHarmonicRFStation,
    momentum_after_turn: np.ndarray,
    drift_first: bool = False,
) -> tuple[Simulation, Beam]:
    """A ring of one RF station and one drift, with a single particle."""
    ring = Ring(CIRCUMFERENCE)
    drift = DriftSimple(
        orbit_length=CIRCUMFERENCE,
        momentum_compaction_factor=momentum_compaction_factor(
            transition_gamma=4.4
        ),
    )
    ring.add_elements(
        [drift, rf_station] if drift_first else [rf_station, drift]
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
    return simulation, beam


def _track_turns(
    simulation: Simulation,
    beam: Beam,
    rf_station: SingleHarmonicRFStation | MultiHarmonicRFStation,
    n_turns: int,
    delta_omega_rf_after_turn=None,
) -> np.ndarray:
    """Track a finalized simulation; return ``delta_phi_rf`` per passage.

    ``delta_omega_rf_after_turn(turn_i)``, if given, is written to the RF
    station after each turn, as a beam feedback after the station does.
    """
    phase_at_passage = []

    def record(simulation, beam):
        phase_at_passage.append(np.copy(rf_station.delta_phi_rf))
        if delta_omega_rf_after_turn is not None:
            rf_station.delta_omega_rf = delta_omega_rf_after_turn(
                simulation.turn_counter.value
            )

    simulation.mainloop(
        beams=(beam,),
        n_turns=n_turns,
        callbacks=record,
        show_progressbar=False,
    )
    return np.array(phase_at_passage)


def _run(
    simulation: Simulation,
    beam: Beam,
    rf_station: SingleHarmonicRFStation | MultiHarmonicRFStation,
    n_turns: int,
    delta_omega_rf_after_turn=None,
) -> np.ndarray:
    """Finalize, track ``n_turns`` and return ``delta_phi_rf`` per passage."""
    simulation.finalize(beams=(beam,), n_turns=n_turns)
    return _track_turns(
        simulation,
        beam,
        rf_station,
        n_turns,
        delta_omega_rf_after_turn=delta_omega_rf_after_turn,
    )


def _single_harmonic_station() -> SingleHarmonicRFStation:
    return SingleHarmonicRFStation(harmonic=8, voltage=200e3, phi_rf=0.0)


def _two_harmonic_station() -> MultiHarmonicRFStation:
    return MultiHarmonicRFStation(
        n_harmonics=2,
        main_harmonic_idx=0,
        harmonic=np.array([8.0, 16.0]),
        voltage=np.array([200e3, 20e3]),
        phi_rf=np.array([0.0, np.pi]),
    )


def _run_constant_frequency_correction(
    rf_station, delta_omega_rf, cycle, drift_first=False
):
    """Track N_TURNS with a constant delta_omega_rf; return the phases."""
    momentum_after_turn = _momentum_after_turn(cycle)
    simulation, beam = _make_simulation(
        rf_station, momentum_after_turn, drift_first=drift_first
    )
    rf_station.delta_omega_rf = delta_omega_rf
    return _run(simulation, beam, rf_station, N_TURNS)


def _constant_correction_at_passages(delta_omega_rf) -> np.ndarray:
    return np.multiply.outer(np.ones(N_TURNS), delta_omega_rf)


class TestPhaseSlipAtConstantEnergy(BLonDTestCase):
    r"""At constant energy every turn lasts :math:`T_{rev}`.

    A constant :math:`\Delta\omega_{rf}` then adds :math:`\Delta\omega_{rf}
    T_{rev} = 2\pi h \Delta\omega_{rf} / \omega_{rf,d}` per turn. The
    revolution period is set by the beam, so this is the design frequency,
    never :math:`\omega_{rf}` itself: that would make the slip
    :math:`\Delta\omega_{rf} T_{rev} (1 - \Delta\omega_{rf} /
    \omega_{rf,d} + \ldots)`, an error of second order that has the same
    sign every turn and so grows without bound.
    """

    def _expected_phase(self, delta_omega_rf):
        momentum_after_turn = _momentum_after_turn("constant")
        return _phase_at_passages(
            _constant_correction_at_passages(delta_omega_rf),
            _period_between_passages(momentum_after_turn),
        )

    def test_single_harmonic_slips_by_frequency_times_period(self):
        phase = _run_constant_frequency_correction(
            _single_harmonic_station(), DELTA_OMEGA_RF, "constant"
        )
        np.testing.assert_allclose(
            phase, self._expected_phase(DELTA_OMEGA_RF), rtol=1e-12, atol=0
        )

    def test_each_harmonic_slips_by_its_frequency_times_period(self):
        # h / omega_rf_design = 1 / omega_rev for every harmonic, so the
        # slip of harmonic i is delta_omega_rf[i] * T_rev
        delta_omega_rf = DELTA_OMEGA_RF * np.array([1.0, 2.0])
        phase = _run_constant_frequency_correction(
            _two_harmonic_station(), delta_omega_rf, "constant"
        )
        np.testing.assert_allclose(
            phase, self._expected_phase(delta_omega_rf), rtol=1e-12, atol=0
        )


class TestPhaseSlipOnEnergyRamp(BLonDTestCase):
    r"""On a ramp the time between two passages changes every turn.

    Between passage :math:`k` and :math:`k + 1` the reference particle
    goes around the ring with the energy :math:`E_{k+1}` of the kick of
    passage :math:`k`, so the phase grows by :math:`\Delta\omega_{rf,k}
    T_{rev}(E_{k+1})`. The ramps change the revolution period by about
    3 % over the run.
    """

    def _check_integrates_over_time_between_passages(
        self, rf_station, delta_omega_rf, cycle, drift_first=False
    ):
        phase = _run_constant_frequency_correction(
            rf_station, delta_omega_rf, cycle, drift_first=drift_first
        )
        expected_phase = _phase_at_passages(
            _constant_correction_at_passages(delta_omega_rf),
            _period_between_passages(_momentum_after_turn(cycle)),
        )
        np.testing.assert_allclose(phase, expected_phase, rtol=1e-12, atol=0)

    def test_linear_ramp_integrates_over_time_between_passages(self):
        self._check_integrates_over_time_between_passages(
            _single_harmonic_station(), DELTA_OMEGA_RF, "linear"
        )

    def test_quadratic_ramp_integrates_over_time_between_passages(self):
        self._check_integrates_over_time_between_passages(
            _single_harmonic_station(), DELTA_OMEGA_RF, "quadratic"
        )

    def test_each_harmonic_integrates_over_time_between_passages(self):
        self._check_integrates_over_time_between_passages(
            _two_harmonic_station(),
            DELTA_OMEGA_RF * np.array([1.0, 2.0]),
            "linear",
        )

    def test_drift_before_station_gives_the_same_phase(self):
        # With the drift first, passage k comes after the drift of turn k,
        # but the beam still goes from one passage to the next with the
        # energy of the last kick: the phase must not change.
        self._check_integrates_over_time_between_passages(
            _single_harmonic_station(),
            DELTA_OMEGA_RF,
            "linear",
            drift_first=True,
        )

    def test_differs_from_blond2_by_change_of_period(self):
        r"""Quantify the difference to BLonD 2 on a ramp.

        BLonD 2 adds :math:`\Delta\omega_{rf,k} T_{rev}(E_k)` per turn
        instead of :math:`\Delta\omega_{rf,k} T_{rev}(E_{k+1})`. Over this
        ramp (2 to 3 GeV/c in 200 turns, much faster than a real one) that
        is about 1e-4 of the phase; for a realistic ramp it is about
        :math:`\Delta E_{turn} / (\beta^2 \gamma^2 E)` per turn, e.g. 1e-5
        at PSB injection.
        """
        phase = _run_constant_frequency_correction(
            _single_harmonic_station(), DELTA_OMEGA_RF, "linear"
        )
        momentum_after_turn = _momentum_after_turn("linear")
        correction = _constant_correction_at_passages(DELTA_OMEGA_RF)
        phase_blond2 = _phase_at_passages(
            correction, _period_before_kick(momentum_after_turn)
        )
        change_of_period = _period_between_passages(
            momentum_after_turn
        ) - _period_before_kick(momentum_after_turn)

        np.testing.assert_allclose(
            phase - phase_blond2,
            _phase_at_passages(correction, change_of_period),
            rtol=1e-6,
            atol=1e-15,
        )
        relative_difference = abs(phase[-1] - phase_blond2[-1]) / phase[-1]
        self.assertGreater(relative_difference, 5e-5)


class TestFrequencyCorrectionHeldBetweenPassages(BLonDTestCase):
    """A frequency set after a passage applies from that passage on.

    A beam feedback after the RF station writes ``delta_omega_rf`` once per
    turn; the RF runs at it from the next passage until the one after, as
    in BLonD 2 (``omega_rf[turn + 1]``).
    """

    def test_new_frequency_takes_effect_from_next_passage(self):
        cycle = "linear"
        momentum_after_turn = _momentum_after_turn(cycle)
        rf_station = _single_harmonic_station()
        simulation, beam = _make_simulation(rf_station, momentum_after_turn)
        turns = np.arange(N_TURNS + 1)
        correction = DELTA_OMEGA_RF * np.cos(2 * np.pi * turns / 50)
        rf_station.delta_omega_rf = float(correction[0])

        phase = _run(
            simulation,
            beam,
            rf_station,
            N_TURNS,
            delta_omega_rf_after_turn=lambda turn_i: float(
                correction[turn_i + 1]
            ),
        )

        expected_phase = _phase_at_passages(
            correction[:N_TURNS],
            _period_between_passages(momentum_after_turn),
        )
        # the oscillating sum passes through zero: compare to its scale
        np.testing.assert_allclose(
            phase,
            expected_phase,
            rtol=0,
            atol=1e-12 * np.max(np.abs(expected_phase)),
        )


class TestPhaseSlipWithClockEdgeCases(BLonDTestCase):
    """The phase follows the time of the beam, also when it is unusual."""

    def test_split_run_equals_single_run(self):
        momentum_after_turn = _momentum_after_turn("linear")
        single_station = _single_harmonic_station()
        simulation, beam = _make_simulation(
            single_station, momentum_after_turn
        )
        single_station.delta_omega_rf = DELTA_OMEGA_RF
        phase_single_run = _run(simulation, beam, single_station, N_TURNS)

        split_station = _single_harmonic_station()
        simulation, beam = _make_simulation(split_station, momentum_after_turn)
        split_station.delta_omega_rf = DELTA_OMEGA_RF
        half = N_TURNS // 2
        simulation.finalize(beams=(beam,), n_turns=N_TURNS)
        phase_split_run = np.concatenate(
            (
                _track_turns(simulation, beam, split_station, half),
                _track_turns(simulation, beam, split_station, N_TURNS - half),
            )
        )

        np.testing.assert_allclose(
            phase_split_run, phase_single_run, rtol=1e-12, atol=0
        )

    def test_rewound_clock_restarts_integration(self):
        # A warmup rewinds the reference time when it ends. The phase must
        # then continue from where it was, not jump by delta_omega_rf
        # times the (negative) time that seems to have passed.
        n_warmup_turns = 5
        momentum_after_turn = _momentum_after_turn("constant")
        rf_station = _single_harmonic_station()
        simulation, beam = _make_simulation(rf_station, momentum_after_turn)
        rf_station.delta_omega_rf = DELTA_OMEGA_RF

        warmup(
            simulation,
            beam,
            n_turns=n_warmup_turns,
            show_progressbar=False,
            verbose=False,
        )
        phase = _run(simulation, beam, rf_station, N_TURNS)

        slip_per_turn = DELTA_OMEGA_RF * _revolution_period(MOMENTUM_INIT)
        # the warmup passages are n_warmup_turns - 1 turns apart; after
        # the rewind the first passage adds nothing
        np.testing.assert_allclose(
            phase,
            slip_per_turn * (n_warmup_turns - 1 + np.arange(N_TURNS)),
            rtol=1e-12,
            atol=0,
        )

    def test_counter_rotating_beams_share_the_cavity_phase(self):
        # Both beams pass the same cavity, at different times; each must
        # see the cavity phase at its own passage, and the phase must not
        # grow twice per turn.
        momentum_after_turn = _momentum_after_turn("constant")
        rf_station = _single_harmonic_station()
        compaction = momentum_compaction_factor(transition_gamma=4.4)
        ring = Ring(CIRCUMFERENCE)
        ring.add_elements(
            [
                DriftSimple(
                    orbit_length=CIRCUMFERENCE / 4,
                    momentum_compaction_factor=compaction,
                ),
                rf_station,
                DriftSimple(
                    orbit_length=3 * CIRCUMFERENCE / 4,
                    momentum_compaction_factor=compaction,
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
        counter_rotating_beam = Beam(
            intensity=1e9, particle_type=proton, is_counter_rotating=True
        )
        counter_rotating_beam.setup_beam(
            dt=np.array([1e-8]), dE=np.array([0.0])
        )
        rf_station.delta_omega_rf = DELTA_OMEGA_RF
        phase_after_turn = []

        def record(simulation, beam):
            phase_after_turn.append(float(rf_station.delta_phi_rf))

        simulation.run_simulation(
            beams=(beam, counter_rotating_beam),
            n_turns=N_TURNS,
            callbacks=record,
            show_progressbar=False,
        )

        # The beams pass the station at (k + 1/4) T and (k + 3/4) T; the
        # last passage of turn k is the counter-rotating one, half a turn
        # after the first passage at T / 4 plus k turns.
        slip_per_turn = DELTA_OMEGA_RF * _revolution_period(MOMENTUM_INIT)
        np.testing.assert_allclose(
            phase_after_turn,
            slip_per_turn * (np.arange(N_TURNS) + 0.5),
            rtol=1e-12,
            atol=0,
        )

    def test_probe_beam_does_not_advance_phase(self):
        # Probe beams (e.g. for the empirical drift term or potential well)
        # start their own clock at time 0; they must neither add phase nor
        # disturb the integration for the real beam.
        momentum_after_turn = _momentum_after_turn("constant")
        rf_station = _single_harmonic_station()
        simulation, beam = _make_simulation(rf_station, momentum_after_turn)
        rf_station.delta_omega_rf = DELTA_OMEGA_RF
        half = N_TURNS // 2
        simulation.finalize(beams=(beam,), n_turns=N_TURNS)

        phase_first_half = _track_turns(simulation, beam, rf_station, half)
        probe = ProbeBeam(
            particle_type=proton,
            dt=np.linspace(-1e-8, 1e-8, 5),
            reference_time=0.0,
            reference_total_energy=float(beam.reference.total_energy),
        )
        rf_station.track(beam=probe)
        phase_second_half = _track_turns(
            simulation, beam, rf_station, N_TURNS - half
        )

        slip_per_turn = DELTA_OMEGA_RF * _revolution_period(MOMENTUM_INIT)
        np.testing.assert_allclose(
            np.concatenate((phase_first_half, phase_second_half)),
            slip_per_turn * np.arange(N_TURNS),
            rtol=1e-12,
            atol=0,
        )


if __name__ == "__main__":
    unittest.main()
