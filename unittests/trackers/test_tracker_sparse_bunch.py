# coding: utf8
"""
Tracking with a SparseBunch profile against tracking with a standard Profile.

The same beam is tracked turn by turn through the whole chain that reads the
profile,

- the profile itself (histogram),
- rf_beam_current (blond.llrf.signal_processing),
- the LHCCavityLoop (blond.llrf.cavity_feedback),
- the interpolated kick of the RingAndRFTracker (blond.trackers.tracker),

once with a SparseBunch (one window centred on each bunch, narrower than its
RF bucket) and once with a standard Profile covering all the bunches, and the
outputs are compared at every turn.

On the grid of the RF buckets (number_of_slices_per_bucket) the bins of the
SparseBunch windows are bins of the standard profile, and as long as every
particle is in a window the two give the same result to rounding. What makes
them differ is tested as well:

- the fine-grid solve of the cavity loop starts from the coarse-grid state one
  bin before the first bin of the profile, so a standard profile that starts
  elsewhere than the first window gives an antenna voltage that differs by
  about 1e-3 (as two standard profiles that start at different bins do);
- with number_of_slices_per_profile the windows are off that grid, and the
  results agree to the interpolation error only;
- a particle outside all windows is not kicked: windows that do not follow
  oscillating bunches (recenter_every) lose particles;
- bunches in adjacent buckets that are displaced towards each other would
  get overlapping windows, which would count and kick the particles they
  share twice: the windows are moved apart instead, and touch.

Author:
Lina Valle
"""

import unittest
import warnings

import numpy as np

from blond.beam.beam import Beam, Proton
from blond.beam.distributions import bigaussian
from blond.beam.profile import CutOptions, Profile
from blond.beam.sparse_profiles import SparseBunch
from blond.input_parameters.rf_parameters import RFStation
from blond.input_parameters.ring import Ring
from blond.llrf.cavity_feedback import (
    LHCCavityLoop,
    LHCCavityLoopCommissioning,
)
from blond.llrf.signal_processing import rf_beam_current
from blond.trackers.tracker import RingAndRFTracker

# LHC at injection
RING_CIRCUMFERENCE = 26658.883  # [m]
SYNCHRONOUS_MOMENTUM = 450e9  # [eV/c]
HARMONIC_NUMBER = 35640
RF_VOLTAGE = 4e6  # [V]
GAMMA_TRANSITION = 53.8

N_MACROPARTICLES = 5000  # per bunch
BUNCH_INTENSITY = 1.5e11
BUNCH_SIGMA_DT = 0.2e-9  # [s]
# Two bunches in adjacent buckets and two isolated ones; not in the first
# bucket, so that no particle is before a standard profile that starts with
# the turn
BUNCH_BUCKETS = (1, 2, 13, 31)
N_SLICES_PER_BUCKET = 256
# Half-width of the windows [rms bunch lengths]: 226 bins of the 256 of a
# bucket
LENGTH_IN_SIGMA = 5.5
# Buckets of the standard profile: past the last bunch, so that the last
# coarse-grid sample of the cavity loop is complete
N_BUCKETS_STANDARD = max(BUNCH_BUCKETS) + 11
N_SAMPLES_COARSE = HARMONIC_NUMBER // 10  # per turn, as the LHCCavityLoop


def build_ring_and_rf(n_turns):
    ring = Ring(
        RING_CIRCUMFERENCE,
        1 / GAMMA_TRANSITION**2,
        SYNCHRONOUS_MOMENTUM,
        particle=Proton(),
        n_turns=n_turns,
    )
    rf_station = RFStation(ring, [HARMONIC_NUMBER], [RF_VOLTAGE], [0.0])
    return ring, rf_station


def build_beam(ring, rf_station, offsets=None, sigma_dt=BUNCH_SIGMA_DT):
    """Copies of the same Gaussian bunch in BUNCH_BUCKETS, bunch i moved by
    offsets[i] [s]."""
    t_rf = rf_station.t_rf[0, 0]
    bunch = Beam(ring, N_MACROPARTICLES, BUNCH_INTENSITY)
    bigaussian(
        ring, rf_station, bunch, sigma_dt=sigma_dt, seed=1234, reinsertion=True
    )
    n_bunches = len(BUNCH_BUCKETS)
    beam = Beam(
        ring, n_bunches * N_MACROPARTICLES, n_bunches * BUNCH_INTENSITY
    )
    for i, bucket in enumerate(BUNCH_BUCKETS):
        block = slice(i * N_MACROPARTICLES, (i + 1) * N_MACROPARTICLES)
        beam.dt[block] = bunch.dt + bucket * t_rf
        beam.dE[block] = bunch.dE
        if offsets is not None:
            beam.dt[block] += offsets[i]
    return beam


def build_sparse_bunch(beam, rf_station, **kwargs):
    bunch_list = np.zeros(HARMONIC_NUMBER)
    bunch_list[list(BUNCH_BUCKETS)] = 1
    kwargs.setdefault("length_in_sigma", LENGTH_IN_SIGMA)
    if "number_of_slices_per_profile" not in kwargs:
        kwargs.setdefault("number_of_slices_per_bucket", N_SLICES_PER_BUCKET)
    return SparseBunch(
        rf_station=rf_station, beam=beam, bunch_list=bunch_list, **kwargs
    )


def build_standard_profile(beam, rf_station, cut_left=0.0):
    """A standard Profile on the grid of the RF buckets, from cut_left (an
    edge of a bin of that grid) to the end of bucket N_BUCKETS_STANDARD."""
    t_rf = rf_station.t_rf[0, 0]
    bin_size = t_rf / N_SLICES_PER_BUCKET
    return Profile(
        beam,
        CutOptions(
            cut_left=cut_left,
            cut_right=N_BUCKETS_STANDARD * t_rf,
            n_slices=N_BUCKETS_STANDARD * N_SLICES_PER_BUCKET
            - int(np.rint(cut_left / bin_size)),
        ),
    )


def first_window_edge(offsets=None):
    """Left edge of the earliest window a SparseBunch sets on the beam."""
    ring, rf_station = build_ring_and_rf(1)
    beam = build_beam(ring, rf_station, offsets)
    profile = build_sparse_bunch(beam, rf_station, tracker_mode="onebyone")
    return float(np.min(profile.cut_left_array))


def track(
    n_turns,
    sparse=None,
    cut_left=0.0,
    cavity_loop=True,
    offsets=None,
    sigma_dt=BUNCH_SIGMA_DT,
):
    """Track the beam for n_turns with a SparseBunch built with the keyword
    arguments `sparse`, or with a standard Profile starting at cut_left when
    `sparse` is None. Returns the outputs of every turn."""
    ring, rf_station = build_ring_and_rf(n_turns)
    beam = build_beam(ring, rf_station, offsets, sigma_dt)
    if sparse is None:
        profile = build_standard_profile(beam, rf_station, cut_left)
    else:
        profile = build_sparse_bunch(beam, rf_station, **sparse)
    profile.track()
    loop = None
    if cavity_loop:
        loop = LHCCavityLoop(
            rf_station,
            profile,
            f_c=rf_station.omega_rf[0, 0] / (2 * np.pi),
            G_gen=1,
            I_gen_offset=0,
            n_cavities=8,
            n_pretrack=1,
            Q_L=20000,
            R_over_Q=45,
            tau_loop=650e-9,
            tau_otfb=1472e-9,
            RFFB=LHCCavityLoopCommissioning(),
        )
    tracker = RingAndRFTracker(
        rf_station,
        beam,
        profile=profile,
        interpolation=True,
        cavity_feedback=loop,
    )
    keys = (
        "dt",
        "dE",
        "bin_centers",
        "n_macroparticles",
        "cut_left",
        "outside",
        "charges_fine",
        "charges_coarse",
        "total_voltage",
        "I_BEAM_FINE",
        "I_BEAM_COARSE",
        "V_ANT_FINE",
        "V_ANT_COARSE",
        "V_corr",
        "phi_corr",
    )
    output = {key: [] for key in keys}
    for turn in range(n_turns):
        profile.track()
        output["bin_centers"].append(np.array(profile.bin_centers))
        output["n_macroparticles"].append(np.array(profile.n_macroparticles))
        if sparse is not None:
            output["cut_left"].append(np.array(profile.cut_left_array))
            output["outside"].append(profile.n_macroparticles_outside)
        fine, coarse = rf_beam_current(
            profile,
            rf_station.omega_rf[0, turn],
            ring.t_rev[turn],
            lpf=False,
            downsample={
                "Ts": ring.t_rev[turn] / N_SAMPLES_COARSE,
                "points": N_SAMPLES_COARSE,
            },
        )
        output["charges_fine"].append(fine)
        output["charges_coarse"].append(coarse)
        tracker.track()
        output["dt"].append(beam.dt.copy())
        output["dE"].append(beam.dE.copy())
        output["total_voltage"].append(np.array(tracker.total_voltage))
        if cavity_loop:
            n_slices = profile.n_slices
            output["I_BEAM_FINE"].append(loop.I_BEAM_FINE.copy())
            output["I_BEAM_COARSE"].append(
                loop.I_BEAM_COARSE[-loop.n_coarse :].copy()
            )
            output["V_ANT_FINE"].append(loop.V_ANT_FINE[-n_slices:].copy())
            output["V_ANT_COARSE"].append(
                loop.V_ANT_COARSE[-loop.n_coarse :].copy()
            )
            output["V_corr"].append(np.array(loop.V_corr))
            output["phi_corr"].append(np.array(loop.phi_corr))
    output["bin_size"] = profile.bin_size
    output["profile"] = profile
    return output


def bins_in_standard(sparse, standard, turn):
    """Indices in the standard profile of the bins of the sparse profile."""
    return np.rint(
        (sparse["bin_centers"][turn] - standard["bin_centers"][turn][0])
        / standard["bin_size"]
    ).astype(int)


def largest_difference(sparse, standard, key, on_bins=False, relative=False):
    """Largest difference over all turns between an output of the sparse
    and of the standard run (taken at the bins of the windows for a
    fine-grid output), relative to the largest standard value on request."""
    worst = 0.0
    for turn in range(len(sparse["dt"])):
        reference = standard[key][turn]
        scale = np.max(np.abs(reference)) if relative else 1.0
        if on_bins:
            reference = reference[bins_in_standard(sparse, standard, turn)]
        worst = max(
            worst, np.max(np.abs(sparse[key][turn] - reference)) / scale
        )
    return worst


class TestSparseBunchAgainstStandardProfile(unittest.TestCase):
    """Bunches at rest in their buckets, a few turns: every particle stays
    in its window, and the SparseBunch on the grid of the RF buckets gives
    the result of the standard Profile that starts at its first window."""

    n_turns = 8
    modes = ("C", "onebyone")
    offsets = None  # of the bunches from the centre of their bucket [s]

    @classmethod
    def setUpClass(cls):
        cls.first_edge = first_window_edge(cls.offsets)
        cls.standard = {}
        cls.sparse = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for cavity_loop in (False, True):
                cls.standard[cavity_loop] = track(
                    cls.n_turns,
                    cut_left=cls.first_edge,
                    cavity_loop=cavity_loop,
                    offsets=cls.offsets,
                )
                for mode in cls.modes:
                    cls.sparse[mode, cavity_loop] = track(
                        cls.n_turns,
                        sparse=dict(tracker_mode=mode),
                        cavity_loop=cavity_loop,
                        offsets=cls.offsets,
                    )
            cls.standard_from_turn_start = track(
                cls.n_turns, cut_left=0.0, offsets=cls.offsets
            )

    def cases(self, cavity_loop=(False, True)):
        for with_loop in cavity_loop:
            for mode in self.modes:
                with self.subTest(tracker_mode=mode, cavity_loop=with_loop):
                    yield (
                        self.sparse[mode, with_loop],
                        self.standard[with_loop],
                    )

    def test_windows_are_narrower_than_the_standard_profile(self):
        """The comparison is not trivial: the windows hold every particle
        with a tenth of the bins."""
        for sparse, standard in self.cases():
            profile = sparse["profile"]
            self.assertLess(
                profile.number_of_slices_per_profile, N_SLICES_PER_BUCKET
            )
            self.assertLess(
                10 * profile.n_slices, standard["profile"].n_slices
            )
            self.assertEqual(max(sparse["outside"]), 0)

    def test_histogram(self):
        for sparse, standard in self.cases():
            for turn in range(self.n_turns):
                bins = bins_in_standard(sparse, standard, turn)
                np.testing.assert_array_equal(
                    sparse["n_macroparticles"][turn],
                    standard["n_macroparticles"][turn][bins],
                )
                np.testing.assert_allclose(
                    sparse["bin_centers"][turn],
                    standard["bin_centers"][turn][bins],
                    rtol=1e-12,
                    atol=0,
                )
                self.assertEqual(
                    sparse["n_macroparticles"][turn].sum(),
                    standard["n_macroparticles"][turn].sum(),
                )

    def test_rf_beam_current(self):
        """rf_beam_current: the fine-grid charges at the bins of the
        windows and the charges on the coarse grid."""
        for sparse, standard in self.cases():
            self.assertLess(
                largest_difference(
                    sparse, standard, "charges_fine", True, True
                ),
                1e-11,
            )
            self.assertLess(
                largest_difference(
                    sparse, standard, "charges_coarse", relative=True
                ),
                1e-12,
            )

    def test_cavity_loop(self):
        """LHCCavityLoop: beam currents, antenna voltages and the
        correction of the RF voltage handed to the tracker."""
        for sparse, standard in self.cases(cavity_loop=(True,)):
            for key, on_bins in (
                ("I_BEAM_COARSE", False),
                ("V_ANT_COARSE", False),
                ("I_BEAM_FINE", True),
                ("V_ANT_FINE", True),
                ("V_corr", True),
            ):
                with self.subTest(array=key):
                    self.assertLess(
                        largest_difference(
                            sparse, standard, key, on_bins, relative=True
                        ),
                        1e-10,
                    )
            self.assertLess(
                largest_difference(sparse, standard, "phi_corr", True), 1e-10
            )

    def test_cavity_loop_acts_on_the_beam(self):
        """The cavity loop comparison is not one of zeros: beam loading
        changes the voltage the bunches see."""
        with_loop = self.standard[True]
        without_loop = self.standard[False]
        self.assertGreater(
            np.max(
                np.abs(
                    with_loop["total_voltage"][-1]
                    - without_loop["total_voltage"][-1]
                )
            ),
            1e-3 * RF_VOLTAGE,
        )

    def test_tracker_voltage(self):
        """RingAndRFTracker: the total voltage at the bins of the windows
        [V]."""
        for sparse, standard in self.cases():
            self.assertLess(
                largest_difference(sparse, standard, "total_voltage", True),
                1e-4,
            )

    def test_tracker_coordinates(self):
        """RingAndRFTracker: the coordinates of every particle at every
        turn. The interpolated kick cancels terms of order 1e10 eV, so the
        two profiles agree to about 1e-6 eV."""
        for sparse, standard in self.cases():
            self.assertLess(largest_difference(sparse, standard, "dE"), 1e-3)
            self.assertLess(largest_difference(sparse, standard, "dt"), 1e-20)

    def test_histogram_modes_agree(self):
        for cavity_loop in (False, True):
            with self.subTest(cavity_loop=cavity_loop):
                one_pass = self.sparse["C", cavity_loop]
                one_by_one = self.sparse["onebyone", cavity_loop]
                for turn in range(self.n_turns):
                    np.testing.assert_array_equal(
                        one_pass["n_macroparticles"][turn],
                        one_by_one["n_macroparticles"][turn],
                    )
                self.assertLess(
                    largest_difference(one_pass, one_by_one, "dE"), 1e-3
                )

    def test_standard_profile_starting_elsewhere(self):
        """A standard profile that starts with the turn, about one RF
        bucket before the first window: the antenna voltage differs by the
        anchoring of the fine-grid solve on the coarse grid, about 1e-3,
        which the particles see as a few keV per turn out of 4 MeV. The
        SparseBunch is as far from this standard profile as the standard
        profile that starts at the first window is."""
        standard = self.standard_from_turn_start
        for mode in self.modes:
            with self.subTest(tracker_mode=mode):
                sparse = self.sparse[mode, True]
                difference = largest_difference(
                    sparse, standard, "V_ANT_FINE", True, True
                )
                self.assertGreater(difference, 1e-9)
                self.assertLess(difference, 5e-3)
                self.assertLess(
                    largest_difference(sparse, standard, "dE"),
                    5e-3 * RF_VOLTAGE * self.n_turns,
                )
                np.testing.assert_allclose(
                    difference,
                    largest_difference(
                        self.standard[True], standard, "V_ANT_FINE", True, True
                    ),
                    rtol=1e-6,
                )

    def test_fixed_number_of_bins_per_window(self):
        """number_of_slices_per_profile: the windows are not on the grid of
        the standard profile, and the results agree to the discretisation
        of the bunch only."""
        n_bins = self.sparse["onebyone", True][
            "profile"
        ].number_of_slices_per_profile
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sparse = track(
                self.n_turns,
                sparse=dict(
                    tracker_mode="onebyone",
                    number_of_slices_per_profile=n_bins,
                ),
                offsets=self.offsets,
            )
        standard = self.standard[True]
        self.assertEqual(max(sparse["outside"]), 0)
        for key in ("charges_coarse", "I_BEAM_COARSE", "V_ANT_COARSE"):
            with self.subTest(array=key):
                difference = largest_difference(
                    sparse, standard, key, relative=True
                )
                self.assertGreater(difference, 1e-9)
                self.assertLess(difference, 2e-3)
        # 4 MeV kick per turn
        self.assertLess(largest_difference(sparse, standard, "dE"), 2e4)
        self.assertLess(largest_difference(sparse, standard, "dt"), 1e-14)


class TestSparseBunchDisplacedAgainstStandardProfile(
    TestSparseBunchAgainstStandardProfile
):
    """The same with bunches away from the centre of their bucket (the two
    in adjacent buckets by the same amount, so that their windows do not
    overlap): the windows are centred on the bunches, not on the buckets."""

    offsets = (0.2e-9, 0.2e-9, -0.25e-9, 0.1e-9)

    def test_windows_are_displaced(self):
        profile = self.sparse["C", True]["profile"]
        t_rf = profile.rf_station.t_rf[0, 0]
        centres = (
            np.array(self.sparse["C", True]["cut_left"][0])
            + 0.5 * profile.window_width
        )
        np.testing.assert_allclose(
            centres - (np.array(BUNCH_BUCKETS) + 0.5) * t_rf,
            self.offsets,
            rtol=0,
            atol=0.02e-9,
        )


class TestSparseBunchFollowsOscillatingBunches(unittest.TestCase):
    """Bunches injected with a phase error oscillate in their buckets, here
    over most of a synchrotron period. Windows that are re-centred on the
    bunches keep every particle and give the result of the standard
    Profile; windows left where they were set lose particles, which are
    then neither in the beam current nor kicked."""

    n_turns = 150
    phase_error = 0.2e-9  # [s], all bunches
    sigma_dt = 0.12e-9
    # 148 bins of the 256 of a bucket
    length_in_sigma = 6.0
    modes = ("C", "onebyone")

    @classmethod
    def setUpClass(cls):
        offsets = [cls.phase_error] * len(BUNCH_BUCKETS)

        def run(cavity_loop, **sparse):
            if sparse:
                sparse.update(
                    length_in_sigma=cls.length_in_sigma,
                    warn_outside_fraction=None,
                )
            return track(
                cls.n_turns,
                sparse=sparse or None,
                cavity_loop=cavity_loop,
                offsets=offsets,
                sigma_dt=cls.sigma_dt,
            )

        cls.standard = {}
        cls.followed = {}
        cls.fixed = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for cavity_loop in (False, True):
                cls.standard[cavity_loop] = run(cavity_loop)
                for mode in cls.modes:
                    cls.followed[mode, cavity_loop] = run(
                        cavity_loop,
                        tracker_mode=mode,
                        recenter_every=1,
                        resize_windows=False,
                    )
                cls.fixed[cavity_loop] = run(cavity_loop, tracker_mode="C")

    def cases(self, cavity_loop=(False, True)):
        for with_loop in cavity_loop:
            for mode in self.modes:
                with self.subTest(tracker_mode=mode, cavity_loop=with_loop):
                    yield (
                        self.followed[mode, with_loop],
                        self.standard[with_loop],
                    )

    def test_windows_follow_the_bunches(self):
        for sparse, _ in self.cases():
            cut_left = np.array(sparse["cut_left"]) / sparse["bin_size"]
            # whole bins, the grid of the RF buckets
            np.testing.assert_allclose(
                cut_left, np.rint(cut_left), rtol=0, atol=1e-6
            )
            # twice the phase error over half a synchrotron period
            excursion = cut_left.max(axis=0) - cut_left.min(axis=0)
            self.assertTrue(
                np.all(
                    excursion > 1.8 * self.phase_error / sparse["bin_size"]
                ),
                msg=f"excursion of the windows: {excursion} bins",
            )
            self.assertEqual(max(sparse["outside"]), 0)
            self.assertLess(
                sparse["profile"].number_of_slices_per_profile,
                0.6 * N_SLICES_PER_BUCKET,
            )

    def test_windows_do_not_overlap(self):
        for sparse, _ in self.cases():
            width = sparse["profile"].window_width
            for cut_left in sparse["cut_left"]:
                gaps = np.diff(np.sort(cut_left)) - width
                self.assertGreaterEqual(gaps.min(), -1e-6 * sparse["bin_size"])

    def test_histogram(self):
        for sparse, standard in self.cases(cavity_loop=(False,)):
            for turn in range(self.n_turns):
                bins = bins_in_standard(sparse, standard, turn)
                np.testing.assert_array_equal(
                    sparse["n_macroparticles"][turn],
                    standard["n_macroparticles"][turn][bins],
                )

    def test_without_cavity_loop_as_the_standard_profile(self):
        """rf_beam_current and the tracker with windows that move: to
        rounding, at every turn."""
        for sparse, standard in self.cases(cavity_loop=(False,)):
            self.assertLess(
                largest_difference(
                    sparse, standard, "charges_fine", True, True
                ),
                1e-11,
            )
            self.assertLess(
                largest_difference(
                    sparse, standard, "charges_coarse", relative=True
                ),
                1e-11,
            )
            self.assertLess(
                largest_difference(sparse, standard, "total_voltage", True),
                1e-4,
            )
            self.assertLess(largest_difference(sparse, standard, "dE"), 1e-2)
            self.assertLess(largest_difference(sparse, standard, "dt"), 1e-20)

    def test_with_cavity_loop_close_to_the_standard_profile(self):
        """The fine-grid solve of the cavity loop starts at the first
        window, which moves, and the one of the standard profile with the
        turn: the antenna voltages differ by that anchoring (about 1e-3,
        see test_standard_profile_starting_elsewhere), which the beam
        accumulates over the turns."""
        for sparse, standard in self.cases(cavity_loop=(True,)):
            self.assertLess(
                largest_difference(sparse, standard, "V_ANT_FINE", True, True),
                5e-3,
            )
            self.assertLess(
                largest_difference(
                    sparse, standard, "I_BEAM_COARSE", relative=True
                ),
                1e-2,
            )
            self.assertLess(
                largest_difference(sparse, standard, "dE"),
                5e-3 * RF_VOLTAGE * self.n_turns,
            )
            self.assertLess(largest_difference(sparse, standard, "dt"), 1e-11)

    def test_histogram_modes_agree(self):
        for cavity_loop in (False, True):
            with self.subTest(cavity_loop=cavity_loop):
                one_pass = self.followed["C", cavity_loop]
                one_by_one = self.followed["onebyone", cavity_loop]
                np.testing.assert_array_equal(
                    np.array(one_pass["cut_left"]),
                    np.array(one_by_one["cut_left"]),
                )
                self.assertLess(
                    largest_difference(one_pass, one_by_one, "dE"), 1e-2
                )

    def test_fixed_windows_lose_particles(self):
        """Without re-centring the bunches leave their windows: the
        particles outside are counted, miss in the beam current and are
        not kicked, so that the beam departs from the standard-profile
        one by far more than with windows that follow."""
        for cavity_loop in (False, True):
            with self.subTest(cavity_loop=cavity_loop):
                fixed = self.fixed[cavity_loop]
                standard = self.standard[cavity_loop]
                n_particles = len(fixed["dt"][0])
                self.assertGreater(max(fixed["outside"]), 0.003 * n_particles)
                turn = int(np.argmax(fixed["outside"]))
                self.assertEqual(
                    fixed["outside"][turn],
                    n_particles - fixed["n_macroparticles"][turn].sum(),
                )
                self.assertEqual(
                    standard["n_macroparticles"][turn].sum(), n_particles
                )
                self.assertGreater(
                    largest_difference(
                        fixed, standard, "charges_coarse", relative=True
                    ),
                    3e-3,
                )
                self.assertGreater(
                    largest_difference(fixed, standard, "dE"),
                    10 * RF_VOLTAGE,
                )


class TestSparseBunchNeighbouringWindows(unittest.TestCase):
    """Two bunches in adjacent buckets that are displaced towards each
    other, closer than the width of a window: the windows are moved apart
    so that they touch instead of overlapping, every particle is counted
    once and kicked once."""

    n_slices_per_bucket = 64
    buckets = (5, 6)
    displacement = 0.15  # [RF buckets]
    modes = ("C", "onebyone")

    def build(self, mode, displaced_at_construction=True, **kwargs):
        ring, rf_station = build_ring_and_rf(1)
        t_rf = rf_station.t_rf[0, 0]
        rng = np.random.default_rng(1)
        bunch = np.clip(rng.normal(0.0, 0.1, N_MACROPARTICLES), -0.4, 0.4)
        beam = Beam(ring, 2 * N_MACROPARTICLES, 2 * BUNCH_INTENSITY)
        signs = (1, -1) if displaced_at_construction else (0, 0)
        for i, bucket in enumerate(self.buckets):
            block = slice(i * N_MACROPARTICLES, (i + 1) * N_MACROPARTICLES)
            beam.dt[block] = (
                bucket + 0.5 + signs[i] * self.displacement + bunch
            ) * t_rf
        beam.dE[:] = 0.0
        bunch_list = np.zeros(HARMONIC_NUMBER)
        bunch_list[list(self.buckets)] = 1
        profile = SparseBunch(
            rf_station=rf_station,
            beam=beam,
            bunch_list=bunch_list,
            number_of_slices_per_bucket=self.n_slices_per_bucket,
            length_in_sigma=4.5,
            tracker_mode=mode,
            **kwargs,
        )
        return rf_station, beam, profile

    def gap(self, profile):
        """Bins between the two windows: negative when they overlap."""
        order = np.argsort(profile.cut_left_array)
        return (
            profile.cut_left_array[order][1]
            - profile.cut_right_array[order][0]
        ) / profile.bin_size

    def assert_windows_touch(self, beam, profile):
        """The windows touch, on the grid, at the middle of the two
        bunches (to a bin), and hold every particle."""
        self.assertAlmostEqual(self.gap(profile), 0.0, delta=1e-6)
        lattice = profile.cut_left_array / profile.bin_size
        np.testing.assert_allclose(lattice, np.rint(lattice), atol=1e-6)
        middle = 0.5 * (
            np.mean(beam.dt[:N_MACROPARTICLES])
            + np.mean(beam.dt[N_MACROPARTICLES:])
        )
        self.assertLessEqual(
            abs(np.max(profile.cut_left_array) - middle),
            1.5 * profile.bin_size,
        )
        for window, cut_left, cut_right in zip(
            profile.profiles_list,
            profile.cut_left_array,
            profile.cut_right_array,
        ):
            self.assertEqual(window.cut_left, cut_left)
            self.assertEqual(window.cut_right, cut_right)
            np.testing.assert_allclose(
                window.bin_centers[0],
                cut_left + 0.5 * profile.bin_size,
                rtol=1e-12,
            )
        profile.track()
        self.assertEqual(profile.n_macroparticles.sum(), beam.n_macroparticles)
        self.assertEqual(profile.n_macroparticles_outside, 0)

    def test_bunches_are_closer_than_the_window_width(self):
        """The condition of the tests below."""
        _, beam, profile = self.build("C")
        distance = np.mean(beam.dt[N_MACROPARTICLES:]) - np.mean(
            beam.dt[:N_MACROPARTICLES]
        )
        self.assertLess(distance, profile.window_width - 5 * profile.bin_size)

    def test_windows_touch_at_construction(self):
        for mode in self.modes:
            with self.subTest(tracker_mode=mode):
                _, beam, profile = self.build(mode)
                self.assert_windows_touch(beam, profile)

    def test_histogram_modes_agree(self):
        histograms = []
        for mode in self.modes:
            _, _, profile = self.build(mode)
            profile.track()
            histograms.append(np.array(profile.n_macroparticles))
        np.testing.assert_array_equal(*histograms)

    def track_standard(self, beam_standard, rf_standard):
        t_rf = rf_standard.t_rf[0, 0]
        standard = Profile(
            beam_standard,
            CutOptions(
                cut_left=0.0,
                cut_right=8 * t_rf,
                n_slices=8 * self.n_slices_per_bucket,
            ),
        )
        standard.track()
        RingAndRFTracker(
            rf_standard, beam_standard, profile=standard, interpolation=True
        ).track()

    def test_every_particle_is_kicked_once(self):
        """Against a standard profile: the same kick, also for the
        particles within half a bin of the edge the two windows share,
        where the voltage is interpolated from one window to the other."""
        rf_standard, beam_standard, _ = self.build("C")
        self.track_standard(beam_standard, rf_standard)
        self.assertGreater(np.min(np.abs(beam_standard.dE)), 0)
        for mode in self.modes:
            with self.subTest(tracker_mode=mode):
                rf_station, beam, profile = self.build(mode)
                profile.track()
                shared_edge = np.sort(profile.cut_left_array)[1]
                at_shared_edge = (
                    np.abs(beam.dt - shared_edge) <= 0.5 * profile.bin_size
                )
                self.assertGreater(np.count_nonzero(at_shared_edge), 0)
                RingAndRFTracker(
                    rf_station, beam, profile=profile, interpolation=True
                ).track()
                np.testing.assert_allclose(
                    beam.dE, beam_standard.dE, rtol=0, atol=1e-3
                )

    def test_outer_half_bins_are_kicked(self):
        """The particles in the first and the last half bin of a window are
        in its histogram and are kicked, with the voltage extrapolated from
        the two outermost bins; those just outside are not."""
        for mode in self.modes:
            with self.subTest(tracker_mode=mode):
                rf_standard, beam_standard, _ = self.build(mode)
                rf_station, beam, profile = self.build(mode)
                bin_size = profile.bin_size
                first = np.min(profile.cut_left_array)
                last = np.max(profile.cut_right_array)
                inside = np.array(
                    [
                        first + 0.05 * bin_size,
                        first + 0.45 * bin_size,
                        last - 0.45 * bin_size,
                        last - 0.05 * bin_size,
                    ]
                )
                outside = np.array(
                    [first - 0.05 * bin_size, last + 0.05 * bin_size]
                )
                for moved in (beam, beam_standard):
                    moved.dt[:4] = inside
                    moved.dt[4:6] = outside
                    moved.dE[:6] = 0.0
                self.track_standard(beam_standard, rf_standard)
                profile.track()
                RingAndRFTracker(
                    rf_station, beam, profile=profile, interpolation=True
                ).track()
                self.assertGreater(np.min(np.abs(beam_standard.dE[:6])), 0)
                # The RF voltage is not linear over the half bin
                np.testing.assert_allclose(
                    beam.dE[:4], beam_standard.dE[:4], rtol=1e-2
                )
                np.testing.assert_array_equal(beam.dE[4:6], 0.0)
                np.testing.assert_allclose(
                    beam.dE[6:], beam_standard.dE[6:], rtol=0, atol=1e-3
                )

    def test_recentring_keeps_the_windows_apart(self):
        """Windows set on bunches at rest, then moved onto bunches that
        have come closer: they stop where they touch."""
        for mode in self.modes:
            with self.subTest(tracker_mode=mode):
                _, beam, profile = self.build(
                    mode,
                    displaced_at_construction=False,
                    recenter_every=1,
                    resize_windows=False,
                )
                profile.track()
                self.assertGreater(self.gap(profile), 5)
                cut_left = profile.cut_left_array.copy()
                t_rf = profile.rf_station.t_rf[0, 0]
                beam.dt[:N_MACROPARTICLES] += self.displacement * t_rf
                beam.dt[N_MACROPARTICLES:] -= self.displacement * t_rf
                for _ in range(3):
                    profile.track()
                    self.assert_windows_touch(beam, profile)
                self.assertGreater(profile.cut_left_array[0], cut_left[0])
                self.assertLess(profile.cut_left_array[1], cut_left[1])

    def test_recentring_releases_the_windows(self):
        """Once the bunches are apart again the windows are centred on
        them again."""
        _, beam, profile = self.build("C", recenter_every=1)
        profile.track()
        t_rf = profile.rf_station.t_rf[0, 0]
        beam.dt[:N_MACROPARTICLES] -= self.displacement * t_rf
        beam.dt[N_MACROPARTICLES:] += self.displacement * t_rf
        profile.track()
        self.assertGreater(self.gap(profile), 5)
        for i in range(2):
            block = slice(i * N_MACROPARTICLES, (i + 1) * N_MACROPARTICLES)
            centre = 0.5 * (
                profile.cut_left_array[i] + profile.cut_right_array[i]
            )
            self.assertLessEqual(
                abs(centre - np.mean(beam.dt[block])), 1.5 * profile.bin_size
            )


if __name__ == "__main__":
    unittest.main()
