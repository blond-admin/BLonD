import warnings
from copy import deepcopy
from unittest.mock import Mock

import numpy as np
from scipy.constants import c, e

from blond import (
    Beam,
    DriftSimple,
    MagneticCyclePerTurnAllRFStations,
    Ring,
    Simulation,
    SingleHarmonicRFStation,
    WakeField,
    mu_minus,
    mu_plus,
)
from blond.core.backends.backend import backend
from blond.core.beam.base import BeamBaseClass
from blond.core.offenders import hold_strongly
from blond.core.reference_clock.reference_clock import ReferenceCoordinates
from blond.experimental.muon_collider.detuned_resonance_solver import (
    DetunedResonanceSolver,
    _wake_quadrature,
)
from blond.generals.cupy_.no_cupy_import import copy_to_cpu
from blond.physics.impedances.solvers import MultiPassResonatorSolver
from blond.physics.impedances.sources import Resonators
from blond.physics.profiles import StaticProfile
from blond.testing.backend_testing import BLonDTestCase
from blond.testing.helpers import enforce_64_bit_backend


def _set_mock_beam_charge(
    beam, charge: float = 1.0, is_counter_rotating: bool = False
) -> None:
    """
    Configure charge and direction consistently on a ``Mock`` beam.

    The solvers read the direction-signed charge
    (:meth:`~blond.core.beam.base.BeamBaseClass.signed_charge_with_direction`,
    ``charge * -1`` for a counter-rotating beam) on the source side, so a mock
    beam must expose it alongside the raw ``particle_type.charge``. Configured
    as a plain ``return_value`` (deepcopy-safe); call this helper again after
    changing charge or direction on a (copied) mock.

    Parameters
    ----------
    beam
        ``Mock(BeamBaseClass)`` instance to configure.
    charge
        Particle charge in units of the elementary charge.
    is_counter_rotating
        Whether the beam circulates against the ring direction.
    """
    beam.particle_type.charge = charge
    beam.is_counter_rotating = is_counter_rotating
    beam.signed_charge_with_direction.return_value = (
        charge * -1 if is_counter_rotating else charge
    )


class _RetuningRfStationStub:
    """
    Minimal RF-station stand-in for the resonator retuning path.

    ``DetunedResonanceSolver`` retunes by tracking a throwaway copy of
    the beam reference through its parent RF station and asking that
    station for the design angular frequency. Only those two calls are
    needed here. The design frequency is stepped on every tracked
    reference, standing in for a frequency ramp, so that a retuning
    solver is distinguishable from a fixed-frequency one after a single
    passage.

    Parameters
    ----------
    omega_rf_design
        Initial design angular frequency, in [rad/s].
    step_factor
        Factor the design angular frequency is multiplied by on every
        ``track_reference`` call.
    """

    def __init__(self, omega_rf_design, step_factor=1.001):
        self.omega_rf_design = omega_rf_design
        self._step_factor = step_factor
        self.n_track_reference_calls = 0

    def track_reference(self, reference, is_counter_rotating=False):
        """
        Advance a (throwaway) reference, ramping the design frequency.

        Parameters
        ----------
        reference
            Reference coordinates the solver handed over; unused.
        is_counter_rotating
            Rotation direction of the depositing beam; unused.
        """
        self.n_track_reference_calls += 1
        self.omega_rf_design *= self._step_factor

    def calc_omega_rf_design(self, beam_beta, ring_circumference):
        """
        Design angular frequency after the last tracked reference.

        Parameters
        ----------
        beam_beta
            Relativistic beta of the tracked reference; unused.
        ring_circumference
            Ring circumference, in [m]; unused.

        Returns
        -------
        omega_rf_design
            Design angular frequency, in [rad/s].
        """
        return self.omega_rf_design


class TestDetunedResonanceSolver(BLonDTestCase):
    """
    The resonance sits on the design RF plus ``delta_f`` at every pass.
    """

    OMEGA_RF_DESIGN = 2 * np.pi * 500e6
    STEP_FACTOR = 1.001
    N_PASSAGES = 3
    PASSAGE_INTERVAL = 2e-9

    def setUp(self):
        enforce_64_bit_backend()

    CONSTRUCTED_CENTER_FREQUENCY = OMEGA_RF_DESIGN / (2 * np.pi)

    def _parts(self, solver_class=DetunedResonanceSolver, **kwargs):
        """
        A not-yet-late-initialised solver and the scaffolding it needs.

        Split out of :meth:`_make_solver` so a test can look at the
        resonator *before* the late-init hook has touched it, and can
        run that hook more than once on the same solver.

        Parameters
        ----------
        solver_class
            Class of the solver, the retuning one by default.
        kwargs
            Passed straight to ``solver_class``.

        Returns
        -------
        solver
            The solver under test, before late init.
        parent_wakefield
            Mocked wakefield carrying the resonator, the profile and the
            stub RF station.
        simulation
            Mocked simulation carrying the ring circumference.
        """
        solver = solver_class(decay_fraction_threshold=1e-3, **kwargs)
        resonators = Resonators(
            shunt_impedances=np.array([1e6]),
            center_frequencies=np.array([self.CONSTRUCTED_CENTER_FREQUENCY]),
            quality_factors=np.array([1e3]),
        )
        hist_x = backend.arange(
            -1e-9, 1e-9 + 1e-10, 1e-10, dtype=backend.float
        )
        hist_y = backend.zeros_like(hist_x)
        hist_y[9:12] = 1.0
        hist_y /= backend.sum(hist_y)

        parent_wakefield = Mock(WakeField)
        parent_wakefield.profile = Mock(StaticProfile)
        parent_wakefield.profile.hist_step = 1e-10
        parent_wakefield.profile.hist_x = hist_x
        parent_wakefield.profile.hist_y = hist_y
        parent_wakefield.profile.hist_y_to_density_factor = 1.0
        parent_wakefield.sources = (resonators,)
        parent_wakefield._parent_rf_station = _RetuningRfStationStub(
            self.OMEGA_RF_DESIGN, step_factor=self.STEP_FACTOR
        )

        simulation = Mock(Simulation)
        simulation.ring.circumference = 100.0
        # A ring without further stations: the stub station is the only one.
        simulation.ring.elements.elements = ()
        return solver, parent_wakefield, simulation

    def _make_solver(self, **kwargs):
        """
        A solver wired to a mocked wakefield and a stub RF station.

        Parameters
        ----------
        kwargs
            Passed straight to :meth:`_parts`.

        Returns
        -------
        solver
            The solver under test, late-initialised and ready to be
            driven with :meth:`_drive`.
        """
        solver, parent_wakefield, simulation = self._parts(**kwargs)
        # Nothing else owns the mocked wakefield and simulation.
        hold_strongly(solver, "_parent_wakefield", "_simulation")
        solver.on_wakefield_init_simulation(
            simulation=simulation, parent_wakefield=parent_wakefield
        )
        return solver

    def _make_beam(self, time):
        """
        A mocked beam depositing at the given reference time.

        Parameters
        ----------
        time
            Reference time of the passage, in [s].

        Returns
        -------
        beam
            Mocked beam carrying a real ``ReferenceCoordinates``, which
            the retuning path deep-copies.
        """
        beam = Mock(BeamBaseClass)
        beam.reference = ReferenceCoordinates(
            time=time, total_energy=5e9, particle_type=mu_plus
        )
        beam.intensity = 1e2
        _set_mock_beam_charge(beam)
        beam.n_macroparticles_partial.return_value = int(1e2)
        return beam

    def _drive(self, solver):
        """
        Deposit ``N_PASSAGES`` passages and return the last voltage.

        Parameters
        ----------
        solver
            Solver built by :meth:`_make_solver`.

        Returns
        -------
        induced_voltage
            Induced voltage of the last passage, in [V], on the host.
        """
        induced_voltage = None
        for passage in range(self.N_PASSAGES):
            induced_voltage = solver.calc_induced_voltage(
                beam=self._make_beam(passage * self.PASSAGE_INTERVAL + 1e-12)
            )
        return copy_to_cpu(induced_voltage)

    @staticmethod
    def _center_frequency(solver):
        """
        Current centre frequency of the solver's single resonator.

        Parameters
        ----------
        solver
            Solver built by :meth:`_make_solver`.

        Returns
        -------
        center_frequency
            Centre frequency of the resonator, in [Hz].
        """
        return float(
            solver._parent_wakefield.sources[0]._center_frequencies[0]
        )

    @staticmethod
    def _n_retunings(solver):
        """
        How often the solver asked its parent RF station to retune.

        Parameters
        ----------
        solver
            Solver built by :meth:`_make_solver`.

        Returns
        -------
        n_retunings
            Number of ``track_reference`` calls the stub station saw.
        """
        station = solver._parent_wakefield._parent_rf_station
        return station.n_track_reference_calls

    def test_retuning_refuses_several_modes_in_the_retuned_source(self):
        """The retuned resonance must be alone in the first source.

        Only ``sources[0]._center_frequencies[0]`` is retuned, and the
        phase-clock rotation can only be applied to it if its wake can be
        evaluated apart from the other modes -- which a ``Resonators``
        holding several modes does not offer.
        """
        solver, wakefield, simulation = self._parts()
        wakefield.sources = (
            Resonators(
                shunt_impedances=[1e6, 1e6],
                center_frequencies=[500e6, 700e6],
                quality_factors=[1e3, 1e3],
            ),
        )
        with self.assertRaisesRegex(ValueError, "first source"):
            solver.on_wakefield_init_simulation(
                simulation=simulation, parent_wakefield=wakefield
            )

    def test_retuning_rotates_only_the_retuned_mode(self):
        """A fixed mode beside the retuned one obeys superposition.

        A retuned fundamental and a fixed-frequency mode in separate
        sources of one solver must induce the same voltage as the two
        solved separately. Rotating the sum of both by the retuned mode's
        phase clock gave 0.5 % of the peak on this fixture.
        """
        fixed_mode = Resonators(
            shunt_impedances=np.array([1e6]),
            center_frequencies=np.array([700e6]),
            quality_factors=np.array([1e3]),
        )

        def drive(solver_class, extra_sources=(), replace_sources=None):
            solver, wakefield, simulation = self._parts(solver_class)
            if replace_sources is not None:
                wakefield.sources = replace_sources
            wakefield.sources = (*wakefield.sources, *extra_sources)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                solver.on_wakefield_init_simulation(
                    simulation=simulation, parent_wakefield=wakefield
                )
            return self._drive(solver)

        combined = drive(
            DetunedResonanceSolver, extra_sources=(deepcopy(fixed_mode),)
        )
        retuned_alone = drive(DetunedResonanceSolver)
        fixed_alone = drive(
            MultiPassResonatorSolver, replace_sources=(deepcopy(fixed_mode),)
        )
        expected = retuned_alone + fixed_alone
        np.testing.assert_allclose(
            combined,
            expected,
            rtol=0.0,
            atol=1e-9 * np.max(np.abs(expected)),
        )

    def test_retunes_every_pass(self):
        """
        The resonance follows the RF, with no offset by default.

        The resonator ends up exactly on the station's design frequency
        -- an unset ``delta_f`` means a zero offset, not "no retuning" --
        the station is asked once per passage, and the phase clock is
        armed so the carried-wake rotation runs.
        """
        solver = self._make_solver()
        self._drive(solver)
        station = solver._parent_wakefield._parent_rf_station
        self.assertEqual(self._n_retunings(solver), self.N_PASSAGES)
        self.assertEqual(
            self._center_frequency(solver),
            station.omega_rf_design / (2 * np.pi),
        )
        self.assertIsNotNone(solver._active_omega)

    def test_delta_f_is_a_pure_offset(self):
        """``delta_f`` only shifts the design value."""
        offset = 1234.5
        solver = self._make_solver(delta_f=offset)
        self._drive(solver)
        station = solver._parent_wakefield._parent_rf_station
        self.assertEqual(
            self._center_frequency(solver),
            station.omega_rf_design / (2 * np.pi) + offset,
        )

    def test_deposit_clock_follows_the_stored_profiles(self):
        """A profile the parent class drops loses its deposit clock too."""
        solver = self._make_solver()
        solver._maximum_storage_time = 1.5 * self.PASSAGE_INTERVAL
        n_passages = 8
        for passage in range(n_passages):
            solver.calc_induced_voltage(
                beam=self._make_beam(passage * self.PASSAGE_INTERVAL + 1e-12)
            )
            self.assertEqual(
                len(solver._past_deposits), len(solver._past_profiles)
            )
        self.assertLess(len(solver._past_profiles), n_passages)

    def test_quadrature_rotates_the_wake(self):
        """
        ``wake cos(phi) - quadrature sin(phi)`` advances the phase by phi.

        Checked for both directions, on an axis through zero where the
        wake is halved.
        """
        shunt, frequency, quality_factor = 1e6, 500e6, 20.0
        source = Resonators(
            shunt_impedances=shunt,
            center_frequencies=frequency,
            quality_factors=quality_factor,
            shunt_impedances_counter_witness=-shunt,
        )
        time = 1e-10 * backend.arange(-5, 40, dtype=backend.float)
        omega = 2 * np.pi * frequency
        alpha = omega / (2 * quality_factor)
        omega_bar = np.sqrt(omega**2 - alpha**2)
        phi = 0.7
        t = copy_to_cpu(time)
        phase = omega_bar * t + phi
        expected = (
            2
            * np.heaviside(np.round(t / 1e-10), 0.5)
            * shunt
            * alpha
            * np.exp(-alpha * t)
            * (np.cos(phase) - alpha / omega_bar * np.sin(phase))
        )
        for is_counter_rotating, get_wake in (
            (False, source.get_wake),
            (True, source.get_wake_counter_rotation),
        ):
            with self.subTest(is_counter_rotating=is_counter_rotating):
                rotated = get_wake(time) * np.cos(phi) - _wake_quadrature(
                    source, time, is_counter_rotating
                ) * np.sin(phi)
                np.testing.assert_allclose(
                    copy_to_cpu(rotated),
                    expected,
                    rtol=0.0,
                    atol=1e-12 * np.max(np.abs(expected)),
                )

    def _coincidence_warnings(self, times):
        """
        Pass the solver at the given times and collect its warnings.

        Parameters
        ----------
        times
            Reference times of the passages, in [s].

        Returns
        -------
        messages
            Messages of the warnings that call the result wrong.
        """
        solver = self._make_solver(allow_delta_t_zero=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for time in times:
                solver.calc_induced_voltage(beam=self._make_beam(time))
        return [
            str(entry.message)
            for entry in caught
            if "wrong" in str(entry.message)
        ]

    def test_coincident_passages_warn_once(self):
        """
        Every deposit at an already kicked time is wrong; said once.

        A station at the meeting azimuth is coincident on every turn, so
        one warning per passage would bury the message.
        """
        messages = self._coincidence_warnings([1e-9, 1e-9, 1e-9])
        self.assertEqual(len(messages), 1)
        # The message must name the defect, not merely assert badness.
        self.assertIn("W(0)", messages[0])

    def test_separate_passages_do_not_warn(self):
        """The flag alone does not make a passage suspect."""
        self.assertEqual(self._coincidence_warnings([1e-9, 3e-9]), [])

    def test_only_the_coincidence_flag_warns_at_construction(self):
        """``allow_delta_t_zero=True`` is announced, the default is not."""
        with self.assertWarnsRegex(UserWarning, "order-dependent"):
            DetunedResonanceSolver(allow_delta_t_zero=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            DetunedResonanceSolver()
        self.assertEqual([str(entry.message) for entry in caught], [])

    def test_coincident_passages_are_refused_by_default(self):
        """Without the flag the parent class rejects them."""
        solver = self._make_solver()
        solver.calc_induced_voltage(beam=self._make_beam(1e-9))
        with self.assertRaisesRegex(AssertionError, "delta t"):
            solver.calc_induced_voltage(beam=self._make_beam(1e-9))


class TestRetunedResonanceFollowsEverySection(BLonDTestCase):
    """
    The retuned resonance follows the design RF of every ring section.

    One cavity has one resonance. On a ring with several RF stations the
    design frequency steps at each of them, so between two passages of
    one station the phase of its resonator is ``sum_k omega_k T_k`` over
    the sections in between, not the frequency at the last passage times
    the interval. The reference is a lab-frame sum over all deposits,
    with that phase built from the energy programme alone: the stations
    are equidistant and half a section away from the ring start, so the
    ``j``-th station crossing of either beam happens at one common time.
    """

    CIRCUMFERENCE = 5990.0
    E0 = 20e9
    # Not divisible by the section counts used: the RF phase of a section
    # is then no whole number of periods.
    HARMONIC = 25901
    SHUNT_IMPEDANCE = 1e8
    QUALITY_FACTOR = 1e5
    INTENSITY = 1e9
    N_MACROPARTICLES = 2000
    N_BINS = 128

    def setUp(self):
        """Require double precision, as the solver does."""
        enforce_64_bit_backend()

    def _energies(self, n_sections, n_turns):
        """
        Curved energy programme, one value per station crossing.

        Parameters
        ----------
        n_sections
            Number of ring sections, one RF station each.
        n_turns
            Number of turns.

        Returns
        -------
        energies
            Total energy after every crossing, in [eV], in time order.
        """
        turns = (np.arange(n_sections * n_turns) + 1) / n_sections
        return self.E0 + 3e9 * turns + 0.8e9 * turns**2

    def _omega(self, energy, delta_f=0.0):
        """
        Resonance frequency at a given design energy.

        Parameters
        ----------
        energy
            Total energy, in [eV].
        delta_f
            Offset of the resonance from the design RF, in [Hz].

        Returns
        -------
        omega
            Angular resonance frequency, in [rad/s].
        """
        beta = np.sqrt(1.0 - (mu_plus.mass / energy) ** 2)
        return (
            2 * np.pi * (self.HARMONIC * beta * c / self.CIRCUMFERENCE)
            + 2 * np.pi * delta_f
        )

    def _track(  # noqa: PLR0913
        self,
        energies,
        n_sections,
        two_beams=False,
        delta_f=0.0,
        quality_factor=QUALITY_FACTOR,
        harmonic=HARMONIC,
        first_drift_fraction=0.5,
        on_passage=None,
        prepare_solver=None,
        separate_wakefield=False,
    ):
        """
        Track one or two beams and record every passage of every station.

        Parameters
        ----------
        energies
            Total energy after every crossing, in [eV].
        n_sections
            Number of ring sections, one RF station each.
        two_beams
            Whether a counter-rotating beam is tracked as well.
        delta_f
            Offset of the resonance from the design RF, in [Hz].
        quality_factor
            Quality factor of the resonator.
        harmonic
            Harmonic number of the RF stations.
        first_drift_fraction
            Share of a section in front of its station.
        on_passage
            Called as ``on_passage(solver, stations, calculate)`` in place
            of the solver's calculation; returns what ``calculate`` does.
        prepare_solver
            Called with every solver before the run.
        separate_wakefield
            Whether the wakefield is a ring element in front of its
            station instead of the station's local wakefield.

        Returns
        -------
        passages
            One list per station with a dictionary per passage.
        """
        n_turns = len(energies) // n_sections
        cycle = MagneticCyclePerTurnAllRFStations(
            reference_particle=mu_plus,
            value_init=self.E0,
            values_after_rf_station_per_turn=energies.reshape(
                n_turns, n_sections
            ).T,
            in_unit="total energy",
        )
        t_rf = 2 * np.pi / self._omega(self.E0) * self.HARMONIC / harmonic
        voltage = 8e9
        phi_s = np.arcsin(np.diff(energies).mean() * n_sections / voltage)
        section_length = self.CIRCUMFERENCE / n_sections
        elements, stations, solvers = [], [], []
        for section in range(n_sections):
            profile = StaticProfile.from_rad(
                phi_s - np.pi,
                phi_s + np.pi,
                self.N_BINS,
                t_rf,
                section_index=section,
            )
            solver = DetunedResonanceSolver(
                decay_fraction_threshold=1e-12, delta_f=delta_f
            )
            wakefield = WakeField(
                sources=(
                    Resonators(
                        shunt_impedances=self.SHUNT_IMPEDANCE,
                        center_frequencies=1.0 / t_rf,
                        quality_factors=quality_factor,
                        shunt_impedances_counter_witness=(
                            -self.SHUNT_IMPEDANCE
                        ),
                    ),
                ),
                solver=solver,
                profile=profile,
                section_index=section,
            )
            station = SingleHarmonicRFStation(
                voltage=voltage / n_sections,
                phi_rf=0.0,
                harmonic=harmonic,
                local_wakefield=None if separate_wakefield else wakefield,
                section_index=section,
            )
            if separate_wakefield:
                wakefield._parent_rf_station = station
            drifts = [
                DriftSimple(
                    orbit_length=section_length * fraction,
                    momentum_compaction_factor=0.0,
                    section_index=section,
                )
                for fraction in (
                    first_drift_fraction,
                    1.0 - first_drift_fraction,
                )
            ]
            elements += [
                drifts[0],
                profile,
                *([wakefield] if separate_wakefield else []),
                station,
                profile,
                drifts[1],
            ]
            stations.append(station)
            solvers.append(solver)
        ring = Ring(
            circumference=self.CIRCUMFERENCE, check_section_indices=False
        )
        ring.add_elements(elements, reorder=False)
        simulation = Simulation(ring=ring, magnetic_cycle=cycle)

        beams = []
        for is_counter_rotating in (False, True)[: 1 + two_beams]:
            beam = Beam(
                intensity=self.INTENSITY,
                particle_type=mu_minus if is_counter_rotating else mu_plus,
                is_counter_rotating=is_counter_rotating,
            )
            beam.reference.total_energy = self.E0
            rng = np.random.default_rng(1 + is_counter_rotating)
            beam.setup_beam(
                dt=rng.normal(
                    phi_s / (2 * np.pi) * t_rf,
                    0.03 * t_rf,
                    self.N_MACROPARTICLES,
                ),
                dE=np.zeros(self.N_MACROPARTICLES),
            )
            beams.append(beam)

        passages = [[] for _ in range(n_sections)]
        for station_index, solver in enumerate(solvers):
            self._record(
                solver,
                station_index,
                passages[station_index],
                stations,
                on_passage,
            )
            if prepare_solver is not None:
                prepare_solver(solver)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            simulation.run_simulation(
                tuple(beams), n_turns=n_turns, show_progressbar=False
            )
        return passages

    @staticmethod
    def _record(solver, station_index, records, stations, on_passage):
        """
        Make a solver note every passage it calculates.

        Parameters
        ----------
        solver
            Solver whose ``calc_induced_voltage`` is wrapped.
        station_index
            Index of the solver's station in the ring.
        records
            List that receives one dictionary per passage.
        stations
            All RF stations of the ring.
        on_passage
            See :meth:`_track`.
        """
        calculate = solver.calc_induced_voltage
        n_sections = len(stations)

        def calculate_and_record(beam):
            if on_passage is None:
                voltage = calculate(beam=beam)
            else:
                voltage = on_passage(
                    solver, stations, lambda: calculate(beam=beam)
                )
            turn = stations[station_index]._turn_counter.value
            profile = solver._parent_wakefield.profile
            records.append(
                {
                    "crossing": turn * n_sections
                    + (
                        n_sections - 1 - station_index
                        if beam.is_counter_rotating
                        else station_index
                    ),
                    "time": float(beam.reference.time),
                    "hist_x": copy_to_cpu(profile.hist_x),
                    "charges": copy_to_cpu(profile.hist_y)
                    * float(profile.hist_y_to_density_factor)
                    * beam.intensity
                    * e,
                    "voltage": copy_to_cpu(voltage),
                    "wakes": [
                        (copy_to_cpu(time), copy_to_cpu(wake))
                        for time, wake in zip(
                            solver._wake_function_time,
                            solver._wake_function_vals,
                            strict=True,
                        )
                    ],
                }
            )
            return voltage

        solver.calc_induced_voltage = calculate_and_record

    def _clock(self, energies, n_sections, delta_f=0.0):
        """
        Time and accumulated resonance phase at every station crossing.

        Parameters
        ----------
        energies
            Total energy after every crossing, in [eV].
        n_sections
            Number of ring sections.
        delta_f
            Offset of the resonance from the design RF, in [Hz].

        Returns
        -------
        times
            Time of every crossing, in [s].
        phases
            ``sum_k omega_k T_k`` up to every crossing, in [rad].
        omegas
            Resonance frequency right after every crossing, in [rad/s].
        """
        energy_in_section = np.concatenate(([self.E0], energies[:-1]))
        beta = np.sqrt(1.0 - (mu_plus.mass / energy_in_section) ** 2)
        lengths = np.full(len(energies), self.CIRCUMFERENCE / n_sections)
        lengths[0] /= 2
        durations = lengths / (beta * c)
        return (
            np.cumsum(durations),
            np.cumsum(self._omega(energy_in_section, delta_f) * durations),
            self._omega(energies, delta_f),
        )

    def _lab_reference(
        self, records, energies, n_sections, delta_f, frozen=False
    ):
        """
        Lab-frame sum over all deposits at one station.

        Parameters
        ----------
        records
            Passages of the station, from :meth:`_track`.
        energies
            Total energy after every crossing, in [eV].
        n_sections
            Number of ring sections.
        delta_f
            Offset of the resonance from the design RF, in [Hz].
        frozen
            Keep the resonance of a passage until the next one instead of
            following every section.

        Returns
        -------
        voltages
            Beam-induced voltage of every passage, in [V].
        """
        crossings = [record["crossing"] for record in records]
        times, phases, omegas = (
            values[crossings]
            for values in self._clock(energies, n_sections, delta_f)
        )
        if frozen:
            phases = np.concatenate(
                ([0.0], np.cumsum(omegas[:-1] * np.diff(times)))
            )
        voltages = []
        for k, witness in enumerate(records):
            voltage = np.zeros(len(witness["hist_x"]))
            for p, source in enumerate(records[: k + 1]):
                phase = np.subtract.outer(
                    phases[k] + omegas[k] * witness["hist_x"],
                    phases[p] + omegas[p] * source["hist_x"],
                )
                wake = (
                    self.SHUNT_IMPEDANCE
                    * omegas[p]
                    / self.QUALITY_FACTOR
                    * np.exp(-phase / (2 * self.QUALITY_FACTOR))
                    * (
                        np.cos(phase)
                        - np.sin(phase) / (2 * self.QUALITY_FACTOR)
                    )
                )
                if p == k:
                    wake = np.tril(wake, -1) + np.diag(np.diag(wake)) / 2
                voltage -= wake @ source["charges"]
            voltages.append(voltage)
        return voltages

    def _worst_error(self, passages, *args, **kwargs):
        """
        Largest deviation from the reference over all passages.

        Parameters
        ----------
        passages
            Recorded passages, from :meth:`_track`.
        *args
            Passed to :meth:`_lab_reference`.
        **kwargs
            Passed to :meth:`_lab_reference`.

        Returns
        -------
        worst_error
            Largest deviation, relative to the peak voltage of the passage.
        """
        return max(
            np.max(np.abs(record["voltage"] - reference))
            / np.max(np.abs(reference))
            for records in passages
            for record, reference in zip(
                records,
                self._lab_reference(records, *args, **kwargs),
                strict=True,
            )
        )

    def test_matches_the_lab_frame_sum_on_a_curved_ramp(self):
        """2 and 4 sections, one and two beams, with and without offset."""
        for n_sections in (2, 4):
            energies = self._energies(n_sections, n_turns=5)
            for two_beams in (False, True):
                for delta_f in (0.0, 3e3):
                    with self.subTest(
                        n_sections=n_sections,
                        two_beams=two_beams,
                        delta_f=delta_f,
                    ):
                        passages = self._track(
                            energies,
                            n_sections,
                            two_beams=two_beams,
                            delta_f=delta_f,
                        )
                        for records in passages:
                            np.testing.assert_allclose(
                                [record["time"] for record in records],
                                self._clock(energies, n_sections)[0][
                                    [record["crossing"] for record in records]
                                ],
                                rtol=1e-12,
                            )
                        self.assertLess(
                            self._worst_error(
                                passages, energies, n_sections, delta_f
                            ),
                            2e-5,
                        )
                        # Keeping the frequency of the last passage would
                        # be visibly wrong, except where the two beams
                        # together pass this station at every crossing.
                        if n_sections == 2 and two_beams:  # noqa: PLR2004
                            continue
                        self.assertGreater(
                            self._worst_error(
                                passages,
                                energies,
                                n_sections,
                                delta_f,
                                frozen=True,
                            ),
                            0.05,
                        )

    def test_single_section_keeps_the_frequency_of_its_last_passage(self):
        """With one station the two histories are the same one."""
        energies = self._energies(1, n_turns=5)
        passages = self._track(energies, 1, delta_f=3e3)
        for frozen in (False, True):
            self.assertLess(
                self._worst_error(passages, energies, 1, 3e3, frozen=frozen),
                2e-5,
            )

    def test_without_a_ramp_the_sections_change_nothing(self):
        """At constant energy the section walk is bit-identical to none."""
        energies = np.full(4 * 4, self.E0)

        def ignore_the_sections(solver):
            solver._n_rf_stations_in_ring = 1

        followed = self._track(energies, 4, two_beams=True, delta_f=3e3)
        frozen = self._track(
            energies,
            4,
            two_beams=True,
            delta_f=3e3,
            prepare_solver=ignore_the_sections,
        )
        for records, records_frozen in zip(followed, frozen, strict=True):
            for record, record_frozen in zip(
                records, records_frozen, strict=True
            ):
                np.testing.assert_array_equal(
                    record["voltage"], record_frozen["voltage"]
                )

    def test_wakefield_as_a_ring_element_matches_the_local_one(self):
        """Where the wakefield is mounted does not change the history."""
        energies = self._energies(2, n_turns=4)
        local = self._track(energies, 2)
        separate = self._track(energies, 2, separate_wakefield=True)
        for records, records_separate in zip(local, separate, strict=True):
            for record, record_separate in zip(
                records, records_separate, strict=True
            ):
                np.testing.assert_allclose(
                    record_separate["voltage"],
                    record["voltage"],
                    rtol=0.0,
                    atol=1e-9 * np.max(np.abs(record["voltage"])),
                )

    def test_damping_follows_the_same_frequencies(self):
        """
        The carried wake decays by ``exp(-sum_k omega_k T_k / 2 Q)``.

        A low-harmonic, low-Q resonator on a non-relativistic ramp, where
        the frequency at the current passage would give a damping that is
        off by several per cent.
        """
        self.E0 = 0.2e9
        self.HARMONIC = 21
        quality_factor = 50.0
        energies = self.E0 + 0.04e9 * (np.arange(8) + 1) ** 1.3
        # With two beams the station is passed at every crossing; the
        # deposit before the last one is then from the same beam again.
        # A single station keeps the frequency of its last passage.
        for n_sections, two_beams, n_passages_ago in (
            (1, False, 1),
            (2, False, 1),
            (2, True, 2),
        ):
            with self.subTest(n_sections=n_sections, two_beams=two_beams):
                times, phases, omegas = self._clock(energies, n_sections)
                records = self._track(
                    energies,
                    n_sections,
                    two_beams=two_beams,
                    harmonic=self.HARMONIC,
                    quality_factor=quality_factor,
                )[0]
                now = records[2]["crossing"]
                before = records[2 - n_passages_ago]["crossing"]
                time, wake = records[2]["wakes"][n_passages_ago]
                elapsed = times[now] - times[before]
                accumulated = phases[now] - phases[before]
                alpha = omegas[now] / (2 * quality_factor)
                omega_bar = np.sqrt(omegas[now] ** 2 - alpha**2)
                phase = accumulated - omegas[now] * elapsed + omega_bar * time
                damping = np.exp(
                    -accumulated / (2 * quality_factor)
                    - alpha * (time - elapsed)
                )
                expected = (
                    2
                    * self.SHUNT_IMPEDANCE
                    * alpha
                    * damping
                    * (np.cos(phase) - alpha / omega_bar * np.sin(phase))
                )
                np.testing.assert_allclose(
                    wake,
                    expected,
                    rtol=0.0,
                    atol=1e-8 * np.max(np.abs(expected)),
                )

    def test_walk_covers_exactly_the_time_between_two_passages(self):
        """
        An arrival inside a section ends the last segment there.

        With unequal drifts on the two sides of a station the beams do not
        cross stations at the same time, and the segment in which the next
        beam arrives is cut at its arrival.
        """
        energies = self._energies(2, n_turns=4)
        walks = []

        def check_walk(solver, stations, calculate):
            start = solver._last_reference_time
            first = solver._active_omega is None
            walk = solver._walk_design_rf

            def noted_walk(current_time):
                segments = walk(current_time)
                walks.append((current_time - start, segments))
                return segments

            solver._walk_design_rf = noted_walk
            n_walks = len(walks)
            voltage = calculate()
            solver._walk_design_rf = walk
            self.assertEqual(len(walks) - n_walks, 0 if first else 1)
            return voltage

        self._track(
            energies,
            2,
            two_beams=True,
            first_drift_fraction=0.3,
            on_passage=check_walk,
        )
        self.assertGreater(len(walks), 0)
        for interval, segments in walks:
            durations = [duration for _, duration in segments]
            self.assertGreater(min(durations), 0.0)
            np.testing.assert_allclose(sum(durations), interval, rtol=1e-9)

    def test_walk_leaves_the_other_stations_alone(self):
        """Rebuilding the history does not move another station's RF."""
        energies = self._energies(4, n_turns=3)

        def check_stations(solver, stations, calculate):
            own = solver._parent_wakefield._parent_rf_station
            others = [station for station in stations if station is not own]

            def state():
                return [
                    (
                        float(station.omega_rf_design),
                        station.design_energy_gain,
                        station._turn_counter.value,
                    )
                    for station in others
                ]

            before = state()
            voltage = calculate()
            self.assertEqual(state(), before)
            return voltage

        self._track(energies, 4, two_beams=True, on_passage=check_stations)
