# coding: utf8
# Copyright 2014-2017 CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENCE.md.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""
**Module containing all the elements to track the RF frequency, voltage, phase,
and the beam coordinates in phase space.**

:Authors:  **Helga Timko**, **Alexandre Lasheen**, **Danilo Quartullo**
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Union

from ..beam.sparse_profiles import SparseProfileBaseClass

try:
    import cupy as cp

    _cupy_available = True

except ImportError as _cupy_import_error:
    _cupy_available = False


import numpy as np
import scipy
from packaging.version import Version

from blond.utils import precision
from blond.utils.custom_warnings import PerformanceWarning
from ..llrf import cavity_loop_kernels
from ..llrf.cavity_feedback import CavityFeedback
from ..utils import bmath as bm
from ..utils.legacy_support import handle_legacy_kwargs
from . import tracker_kernels

if Version(scipy.__version__) >= Version("1.14"):
    from scipy.integrate import cumulative_trapezoid as cumtrapz
else:
    from scipy.integrate import cumtrapz

if TYPE_CHECKING:  # pragma: no cover
    from typing import Optional, Literal

    from numpy.typing import NDArray as NumpyArray
    from cupy.typing import NDArray as CupyArray

    from ..impedances.impedance import TotalInducedVoltage
    from ..llrf.beam_feedback import BeamFeedback
    from ..beam.profile import Profile
    from ..beam.beam import Beam
    from ..input_parameters.rf_parameters import RFStation

    from ..utils.types import DeviceType

    MainHarmonicOptionType = (
        Literal["lowest_freq", "highest_voltage"] | float | int
    )


class FullRingAndRF:
    """
    *Definition of the full ring and RF parameters in order to be able to have
    a full turn information (used in the hamiltonian for example).*
    """

    @handle_legacy_kwargs
    def __init__(self, ring_and_rf_section: list[RingAndRFTracker]):
        #: *List of the total RingAndRFSection objects*
        self.ring_and_rf_section = ring_and_rf_section

        #: *Total potential well in [V]*
        self.potential_well: NumpyArray | CupyArray | None = None

        #: *Total potential well theta coordinates in [rad]*
        self.potential_well_coordinates: NumpyArray | CupyArray | None = None
        self.total_voltage: NumpyArray | CupyArray | None = None

        #: *Ring circumference in [m]*
        self.ring_circumference: float = 0.0
        for ring_and_rf_section_element in self.ring_and_rf_section:
            self.ring_circumference += (
                ring_and_rf_section_element.rf_params.section_length
            )

        #: *Ring radius in [m]*
        self.ring_radius = self.ring_circumference / (2 * np.pi)
        self._device: DeviceType = "CPU"

    @property
    def RingAndRFSection_list(self):
        warnings.warn(
            "RingAndRFSection_list is deprecated, use ring_and_rf_section",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.ring_and_rf_section

    @RingAndRFSection_list.setter
    def RingAndRFSection_list(self, val):
        warnings.warn(
            "RingAndRFSection_list is deprecated, use ring_and_rf_section",
            DeprecationWarning,
            stacklevel=2,
        )
        self.ring_and_rf_section = val

    def potential_well_generation(
        self,
        turn: int = 0,
        n_points: int = int(1e5),
        main_harmonic_option: MainHarmonicOptionType = "lowest_freq",
        dt_margin_percent: float = 0.0,
        time_array: NumpyArray = None,
    ):
        """Method to generate the potential well out of the RF systems. The
        assumption made is that all the RF voltages are averaged over one turn.
        The potential well is then approximated over one turn, which is not the
        exact potential. This approximation should be fine enough to generate a
        bunch (the mismatch should be small and damped fast enough). The
        default main harmonic is defined to be the lowest one in frequency. The
        user can change this option if it is not the case for his simulations
        (other options are: 'highest_voltage', or inputing directly the value
        of the desired main harmonic). A margin on the time array can be
        applied in order to be able to see the min/max that might be exactly on
        the edges of the frame (by adding a % to the length of the frame, this
        is set to 0 by default. It assumes also that the slippage factor is the
        same in the whole ring.
        """

        voltages = np.array([])
        omega_rf = np.array([])
        phi_offsets = np.array([])

        for RingAndRFSectionElement in self.ring_and_rf_section:
            RF_params = RingAndRFSectionElement.rf_params
            charge = RF_params.particle.charge
            for rf_system in range(RF_params.n_rf):
                voltages = np.append(
                    voltages, RF_params.voltage[rf_system, turn]
                )
                omega_rf = np.append(
                    omega_rf, RF_params.omega_rf[rf_system, turn]
                )
                phi_offsets = np.append(
                    phi_offsets, RF_params.phi_rf[rf_system, turn]
                )

        voltages = np.array(voltages, ndmin=2)
        omega_rf = np.array(omega_rf, ndmin=2)
        phi_offsets = np.array(phi_offsets, ndmin=2)

        if main_harmonic_option == "lowest_freq":
            main_omega_rf = np.min(omega_rf)
        elif main_harmonic_option == "highest_voltage":
            main_omega_rf = np.min(omega_rf[voltages == np.max(voltages)])
        elif isinstance(main_harmonic_option, (int, float)):
            if omega_rf[omega_rf == main_harmonic_option].size == 0:
                # PotentialWellError
                raise RuntimeError(
                    "ERROR in FullRingAndRF: The desired"
                    + " harmonic to compute the potential well"
                    + " does not match the RF parameters..."
                )
            main_omega_rf = np.min(omega_rf[omega_rf == main_harmonic_option])

        slippage_factor = self.ring_and_rf_section[0].rf_params.eta_0[turn]

        if time_array is None:
            time_array_margin = dt_margin_percent * 2 * np.pi / main_omega_rf

            first_dt = -time_array_margin / 2
            last_dt = 2 * np.pi / main_omega_rf + time_array_margin / 2

            time_array = np.linspace(
                float(first_dt), float(last_dt), int(n_points)
            )

        self.total_voltage = np.sum(
            voltages.T * np.sin(omega_rf.T * time_array + phi_offsets.T),
            axis=0,
        )

        eom_factor_potential = (
            np.sign(slippage_factor)
            * charge
            / (RingAndRFSectionElement.rf_params.t_rev[turn])
        )

        potential_well = -cumtrapz(
            eom_factor_potential
            * (
                self.total_voltage
                - (-RingAndRFSectionElement.acceleration_kick[turn])
                / abs(charge)
            ),
            dx=time_array[1] - time_array[0],
            initial=0,
        )

        potential_well = potential_well - np.min(potential_well)

        self.potential_well_coordinates = time_array
        self.potential_well = potential_well

    def track(self):
        """Function to loop over all the RingAndRFSection.track methods"""

        for RingAndRFSectionElement in self.ring_and_rf_section:
            RingAndRFSectionElement.track()

    def to_gpu(self, recursive: bool = True):
        """Function to loop over all the RingAndRFSection.track methods"""
        if not _cupy_available:
            raise _cupy_import_error

        if self._device == "GPU":
            return

        self.potential_well_coordinates = cp.array(
            self.potential_well_coordinates
        )
        self.potential_well = cp.array(self.potential_well)
        self.total_voltage = cp.array(self.total_voltage)

        if recursive:
            for ring_and_rf_section in self.ring_and_rf_section:
                ring_and_rf_section.to_gpu(recursive=recursive)

        self._device: DeviceType = "GPU"

    def to_cpu(self, recursive: bool = True):
        """Function to loop over all the RingAndRFSection.track methods"""
        if not _cupy_available:
            raise _cupy_import_error

        if self._device == "CPU":
            return

        self.potential_well_coordinates = cp.asnumpy(
            self.potential_well_coordinates
        )
        self.potential_well = cp.asnumpy(self.potential_well)
        self.total_voltage = cp.asnumpy(self.total_voltage)

        if recursive:
            for ring_and_rf_section in self.ring_and_rf_section:
                ring_and_rf_section.to_cpu(recursive=recursive)

        self._device: DeviceType = "CPU"


class RingAndRFTracker:
    r"""Class taking care of basic particle coordinate tracking for a given
    RF station and the part of the ring until the next station, see figure.

    .. image:: ring_and_RFstation.png
        :align: center
        :width: 600
        :height: 600

    The time step is fixed to be one turn, but the tracking can consist of
    multiple RingAndRFTracker objects. In this case, the user should make sure
    that the lengths of the stations sum up exactly to the circumference or use
    the FullRingAndRF object in order to let the code pre-process the
    parameters. Each RF station may contain several RF harmonic systems which
    are considered to be in the same location. First, the energy kick of the RF
    station is applied, and then the particle arrival time to the next station
    is updated. The change in RF phase, voltage, and frequency due to control
    loops is tracked as well.

    Parameters
    ----------
    rf_station : class
        A RFStation type class
    counter : [int]
        Inherited from
        :py:attr:`input_parameters.rf_parameters.RFStation.counter`
    acceleration_kick : float array
        Inherited from
        :py:attr:`input_parameters.ring.Ring.delta_E`
        and multiplied by -1
    Beam : class
        A Beam type class
    solver : str
        Type of solver used for the drift equation; use 'simple' for 1st order
        approximation and 'exact' for exact solver
    beam_feedback : class (optional)
        A BeamFeedback type class, beam-based feedback on RF frequency;
        default is None
    noise_feedback : class (optional)
        A NoiseFeedback type class, bunch-length feedback on RF noise;
        default is None
    cavity_feedback : class or list of classes (optional)
        A CavityFeedback type child class, cavity feedback modulating the
        RF voltage bucket-by-bucket in amplitude and phase. Can either be a single object or a list of such objects.
        Default is None.
    periodicity : bool (optional)
        Option to switch periodic solver on/off; default is False (off)
    interpolation : bool (optional)
        Option to use sliced and interpolated voltage for the kicker; default is False.
    """

    @handle_legacy_kwargs
    def __init__(
        self,
        rf_station: RFStation,
        beam: Beam,
        solver: Literal["simple", "exact", "legacy"] = "simple",
        beam_feedback: Optional[BeamFeedback] = None,
        noise_feedback: None = None,  # FIXME type hint, NoiseFeedback class doesnt exist
        cavity_feedback: Optional[CavityFeedback] = None,
        periodicity: bool = False,
        interpolation: bool = False,
        with_xsuite: bool = False,
        profile: Optional[Profile | SparseProfileBaseClass] = None,
        total_induced_voltage: Optional[TotalInducedVoltage] = None,
    ):
        # Set up logging
        # self.logger = logging.getLogger(__class__.__name__)
        # self.logger.info("Class initialized")

        # Imports from RF parameters
        self.rf_params = rf_station
        self.counter = rf_station.counter
        self.acceleration_kick = -rf_station.delta_E
        self.with_xsuite = with_xsuite

        # Other imports
        self.beam = beam
        self.solver = str(solver)
        if self.solver not in ["simple", "exact", "legacy"]:
            # SolverError
            raise RuntimeError(
                "ERROR in RingAndRFTracker: Choice of"
                + " longitudinal solver not recognised!"
            )
        if (
            self.rf_params.alpha_order > 1
        ):  # Force exact solver for higher orders of eta
            self.solver = "exact"

        # Options
        self.beamFB = beam_feedback
        self.noiseFB = noise_feedback
        self.cavityFB = cavity_feedback
        try:
            self.periodicity = bool(periodicity)
        except Exception:
            # PeriodicityError
            raise RuntimeError(
                "ERROR in RingAndRFTracker: Choice of"
                + " periodicity not recognised!"
            )
        try:
            self.interpolation = bool(interpolation)
        except Exception:
            # InterpolationError
            raise RuntimeError(
                "ERROR in RingAndRFTracker: Choice of"
                + " interpolation not recognised!"
            )
        self.profile = profile
        self.totalInducedVoltage = total_induced_voltage
        if (self.interpolation is True) and (self.profile is None):
            # ProfileError
            raise RuntimeError(
                "ERROR in RingAndRFTracker: Please specify a"
                + " Profile object to use the interpolation option"
            )

        if (self.cavityFB is not None) and (self.profile is None):
            # ProfileError
            raise RuntimeError(
                "ERROR in RingAndRFTracker: Please specify a"
                + " Profile object to use the CavityFeedback class"
            )
        if (self.rf_params.empty is True) and (self.periodicity is True):
            # PeriodicityError
            raise RuntimeError(
                "ERROR in RingAndRFTracker: Empty RFStation"
                + " with periodicity not yet implemented!"
            )
        if (self.cavityFB is not None) and (self.interpolation is False):
            self.interpolation = True
            warnings.warn("Setting interpolation to TRUE")
            # self.logger.warning("Setting interpolation to TRUE")

        if (self.cavityFB is not None) and (
            not hasattr(self.cavityFB, "__iter__")
        ):
            self.cavityFB = [self.cavityFB]

    def kick(self, beam_dt: NumpyArray, beam_dE: NumpyArray, index: int):
        r"""Function updating the particle energy due to the RF kick in a given
        RF station. The kicks are summed over the different harmonic RF systems
        in the station. The cavity phase can be shifted by the user via
        phi_offset. The main RF (harmonic[0]) has by definition phase = 0 at
        time = 0 below transition. The phases of all other RF systems are
        defined w.r.t.\ to the main RF. The increment in energy is given by the
        discrete equation of motion:

        .. math::
            \Delta E^{n+1} = \Delta E^n + \sum_{k=0}^{n_{\mathsf{rf}}-1}{e V_k^n \\sin{\\left(\omega_{\mathsf{rf,k}}^n \\Delta t^n + \phi_{\mathsf{rf,k}}^n \\right)}} - (E_s^{n+1} - E_s^n)

        """

        bm.kick(
            beam_dt,
            beam_dE,
            self.rf_params.voltage[:, index],
            self.rf_params.omega_rf[:, index],
            self.rf_params.phi_rf[:, index],
            self.rf_params.particle.charge,
            self.rf_params.n_rf,
            self.acceleration_kick[index],
        )

    def drift(self, beam_dt: NumpyArray, beam_dE: NumpyArray, index: int):
        r"""Function updating the particle arrival time to the RF station
        (drift). If only the zeroth order slippage factor is given, 'simple'
        and 'exact' solvers are available. The 'simple' solver is somewhat
        faster. Otherwise, the solver is automatically 'exact' and calculates
        the frequency slippage up to second order. The corresponding equations
        are (nb: the n indices correspond to the turn number):

        .. math::
            \\Delta t^{n+1} = \\Delta t^{n} + \\frac{L}{C} T_0^{n+1} \\left[ \\left(1+\\sum_{i=0}^{2}{\\alpha_i\\left(\\delta^{n+1}\\right)^{i+1}}\\right)   \\frac{1+\\left(\\Delta E/E_s\\right)^{n+1}}{1+\\delta^{n+1}}    - 1\\right] \quad \\text{(exact)}

        .. math::
            \\Delta t^{n+1} = \\Delta t^{n} + \\frac{L}{C} T_0^{n+1} \\left(\\frac{1}{1 - \\eta(\\delta^{n+1})\\delta^{n+1}} - 1\\right) \quad \\text{(legacy)}

        .. math::
            \\Delta t^{n+1} = \\Delta t^{n} + \\frac{L}{C} T_0^{n+1}\\eta_0\\delta^{n+1} \quad \\text{(simple)}

        The relative momentum needs to be calculated from the relative energy
        and is obtained as follow:

        .. math::
            \\delta = \\sqrt{1+\\beta_s^{-2}\\left[\\left(\\frac{\\Delta E}{E_s}\\right)^2 + 2\\frac{\\Delta E}{E_s}\\right]} - 1 \quad \\text{(exact)}

        .. math::
            \\delta = \\frac{\\Delta E}{\\beta_s^2 E_s} \quad \\text{(simple, legacy)}

        """

        if not self.with_xsuite:
            bm.drift(
                beam_dt,
                beam_dE,
                self.solver,
                self.rf_params.t_rev[index],
                self.rf_params.length_ratio,
                self.rf_params.alpha_order,
                self.rf_params.eta_0[index],
                self.rf_params.eta_1[index],
                self.rf_params.eta_2[index],
                self.rf_params.alpha_0[index],
                self.rf_params.alpha_1[index],
                self.rf_params.alpha_2[index],
                self.rf_params.beta[index],
                self.rf_params.energy[index],
            )

    def _linear_interp_kick_sparse(self, index: int):
        """Interpolated kick with a sparse profile, each window of the
        profile being kicked from its left to its right edge with the
        voltage on the grid of _sparse_profile_kick_grid."""
        kick_times, kick_voltages = self._sparse_profile_kick_grid()
        n_points = kick_times.shape[1]

        if (
            cavity_loop_kernels.NUMBA_AVAILABLE
            and isinstance(self.beam.dt, np.ndarray)
            and isinstance(self.beam.dE, np.ndarray)
        ):
            window_first = kick_times[:, 0]
            window_last = kick_times[:, -1]
            # Windows in time order (injected profiles are appended to
            # profiles_list, so list order is not necessarily time order)
            window = np.argsort(window_first)
            # A single pass over the particles, instead of one pass per
            # window, is the same kick only if no particle can be in two
            # windows. Windows may touch: a particle belongs to the last
            # window starting before it.
            tolerance = (
                1e-6 * (window_last[0] - window_first[0]) / (n_points - 1)
            )
            if np.all(
                window_last[window[:-1]]
                <= window_first[window[1:]] + tolerance
            ):
                tracker_kernels.sparse_linear_interp_kick(
                    self.beam.dt,
                    self.beam.dE,
                    kick_voltages.ravel(),
                    kick_times.ravel(),
                    n_points,
                    window_first[window],
                    window,
                    (n_points - 1) / (window_last - window_first),
                    float(self.beam.particle.charge),
                    float(self.acceleration_kick[index]),
                )
                return

        for i in range(len(kick_times)):
            bm.linear_interp_kick(
                dt=self.beam.dt,
                dE=self.beam.dE,
                voltage=kick_voltages[i],
                bin_centers=kick_times[i],
                charge=self.beam.particle.charge,
                acceleration_kick=self.acceleration_kick[index],
            )

    def rf_voltage_calculation(self):
        """Function calculating the total, discretised RF voltage seen by the
        beam at a given turn. Requires a Profile object.

        """
        voltages = bm.ascontiguousarray(
            self.rf_params.voltage[:, self.counter[0]]
        )
        omega_rf = bm.ascontiguousarray(
            self.rf_params.omega_rf[:, self.counter[0]]
        )
        phi_rf = bm.ascontiguousarray(
            self.rf_params.phi_rf[:, self.counter[0]]
        )
        # TODO: test with multiple harmonics, think about 800 MHz OTFB
        if self.cavityFB is not None:
            # Allocate memory for rf_voltage and reset it to zero
            self.rf_voltage = np.zeros(self.profile.n_slices)

            # Add corrections from cavity feedbacks for the different harmonics
            for ind, feedback in enumerate(self.cavityFB):
                if feedback is not None:
                    self.rf_voltage += (
                        voltages[ind]
                        * feedback.V_corr
                        * bm.sin(
                            omega_rf[ind] * self.profile.bin_centers
                            + phi_rf[ind]
                            + feedback.phi_corr
                        )
                    )
                else:
                    self.rf_voltage += bm.rf_volt_comp(
                        voltages[ind : ind + 1],
                        omega_rf[ind : ind + 1],
                        phi_rf[ind : ind + 1],
                        self.profile.bin_centers,
                    )

            # Add RF voltage from harmonics that do not have a cavity feedback model
            self.rf_voltage += bm.rf_volt_comp(
                voltages[len(self.cavityFB) :],
                omega_rf[len(self.cavityFB) :],
                phi_rf[len(self.cavityFB) :],
                self.profile.bin_centers,
            )
        else:
            self.rf_voltage = bm.rf_volt_comp(
                voltages, omega_rf, phi_rf, self.profile.bin_centers
            )

    def track(self):
        """Tracking method for the section. Applies first the kick, then the
        drift. Calls also RF/beam feedbacks if applicable. Updates the counter
        of the corresponding RFStation class and the energy-related variables
        of the Beam class.

        """
        turn = self.counter[0]

        # Add phase noise directly to the cavity RF phase
        if self.rf_params.phi_noise is not None:
            if self.noiseFB is not None:
                self.rf_params.phi_rf[:, turn] += (
                    self.noiseFB.x * self.rf_params.phi_noise[:, turn]
                )
            else:
                self.rf_params.phi_rf[:, turn] += self.rf_params.phi_noise[
                    :, turn
                ]

        # Add phase modulation directly to the cavity RF phase
        if self.rf_params.phi_modulation is not None:
            if self.beamFB is not None:
                raise NotImplementedError(
                    "Simulations with phi_modulation and beam "
                    "FBs are not yet implemented."
                )
            self.rf_params.phi_rf[:, turn] += self.rf_params.phi_modulation[0][
                :, turn
            ]
            self.rf_params.omega_rf[:, turn] += self.rf_params.phi_modulation[
                1
            ][:, turn]

        # Correction from cavity loop
        if self.cavityFB is not None:
            for feedback in self.cavityFB:
                if feedback is not None:
                    feedback.track()

        # Determine phase loop correction on RF phase and frequency
        if self.beamFB is not None and turn >= self.beamFB.delay:
            self.beamFB.track()

        # Update the RF phase of all systems for the next turn
        # Accumulated phase offset due to beam phase loop or frequency offset
        if self.rf_params.phi_modulation is None:
            # phi_modulation already adjusts the phase internally
            self.rf_params.dphi_rf += (
                2.0
                * np.pi
                * self.rf_params.harmonic[:, turn]
                * (
                    self.rf_params.omega_rf[:, turn]
                    - self.rf_params.omega_rf_d[:, turn]
                )
                / self.rf_params.omega_rf_d[:, turn]
            )

            # Total phase offset
            self.rf_params.phi_rf[:, turn + 1] += self.rf_params.dphi_rf

        if self.periodicity:
            if hasattr(self, "_device") and self._device == "GPU":
                self._kickdrift_considering_periodicity_gpu(turn)
            else:
                self._kickdrift_considering_periodicity(turn)

        else:
            if self.rf_params.empty is False:
                if self.interpolation:
                    self.rf_voltage_calculation()
                    if self.totalInducedVoltage is not None:
                        self.total_voltage = (
                            self.rf_voltage
                            + self.totalInducedVoltage.induced_voltage
                        )
                    else:
                        self.total_voltage = self.rf_voltage

                    if isinstance(self.profile, SparseProfileBaseClass):
                        self._linear_interp_kick_sparse(turn)
                    else:
                        bm.linear_interp_kick(
                            dt=self.beam.dt,
                            dE=self.beam.dE,
                            voltage=self.total_voltage,
                            bin_centers=self.profile.bin_centers,
                            charge=self.beam.particle.charge,
                            acceleration_kick=self.acceleration_kick[turn],
                        )

                else:
                    self.kick(self.beam.dt, self.beam.dE, turn)
                    if self.totalInducedVoltage is not None:
                        bm.linear_interp_kick(
                            dt=self.beam.dt,
                            dE=self.beam.dE,
                            voltage=self.totalInducedVoltage.induced_voltage,
                            bin_centers=self.profile.bin_centers,
                            charge=self.beam.particle.charge,
                            acceleration_kick=0,
                        )

            self.drift(self.beam.dt, self.beam.dE, turn + 1)

        # Updating the beam synchronous momentum etc.
        self.beam.beta = self.rf_params.beta[turn + 1]
        self.beam.gamma = self.rf_params.gamma[turn + 1]
        self.beam.energy = self.rf_params.energy[turn + 1]
        self.beam.momentum = self.rf_params.momentum[turn + 1]

        # Increment by one the turn counter
        self.counter[0] += 1

    def _sparse_profile_kick_grid(self):
        """Grid on which the interpolated kick of a sparse profile is applied.

        The voltage is known at the bin centres, so interpolating between
        them would leave the outer half bin on each side of a window without
        kick, although its particles are in the histogram. The voltage is
        therefore given on a grid of half the bin size running from the left
        to the right edge of each window: bin centres keep their voltage, the
        edges between two bins take the mean of the two bins (which leaves
        the interpolation inside the window unchanged) and the two outer
        edges are

        * the mean of the bins on either side, where another window starts
          at that edge, so that the kick is continuous across touching
          windows and equal to the one of a profile covering both;
        * extrapolated from the two outermost bins otherwise.

        Each window then kicks the particles in [cut_left, cut_right), the
        ones it counts.

        Returns
        -------
        kick_times : 2D array
            Times of the grid points, one row of 2 * n_bins + 1 per window
        kick_voltages : 2D array
            Voltage at the grid points, same shape

        """
        profiles = self.profile.profiles_list
        n_windows = len(profiles)
        n_bins = len(profiles[0].n_macroparticles)
        voltage = np.asarray(self.total_voltage).reshape(n_windows, n_bins)
        cut_left = np.array([profile.cut_left for profile in profiles])
        cut_right = np.array([profile.cut_right for profile in profiles])

        if n_bins > 1:
            left = 1.5 * voltage[:, 0] - 0.5 * voltage[:, 1]
            right = 1.5 * voltage[:, -1] - 0.5 * voltage[:, -2]
        else:
            left = voltage[:, 0].copy()
            right = voltage[:, 0].copy()

        # Windows that touch share the voltage at their common edge
        order = np.argsort(cut_left)
        before, after = order[:-1], order[1:]
        bin_size = (cut_right[0] - cut_left[0]) / n_bins
        touching = (
            np.abs(cut_left[after] - cut_right[before]) < 1e-6 * bin_size
        )
        before, after = before[touching], after[touching]
        shared = 0.5 * (voltage[before, -1] + voltage[after, 0])
        right[before] = shared
        left[after] = shared

        kick_voltages = np.empty(
            (n_windows, 2 * n_bins + 1), dtype=voltage.dtype
        )
        kick_voltages[:, 1::2] = voltage
        kick_voltages[:, 2:-1:2] = 0.5 * (voltage[:, :-1] + voltage[:, 1:])
        kick_voltages[:, 0] = left
        kick_voltages[:, -1] = right

        kick_times = np.linspace(
            cut_left, cut_right, 2 * n_bins + 1, axis=1
        ).astype(voltage.dtype, copy=False)

        return kick_times, kick_voltages

    def _kickdrift_considering_periodicity(self, turn: int):
        """Kick&drift considering t_rev for continuity

        Parameters
        ----------
        turn
            Current turn
        """
        # Distinguish the particles inside the frame from the particles on
        # the right-hand side of the frame.
        self.indices_right_outside = bm.where(
            self.beam.dt > self.rf_params.t_rev[turn + 1]
        )[0]
        self.indices_inside_frame = bm.where(
            self.beam.dt < self.rf_params.t_rev[turn + 1]
        )[0]

        if len(self.indices_right_outside) > 0:
            # Change reference of all the particles on the right of the
            # current frame; these particles skip one kick and drift
            self.beam.dt[self.indices_right_outside] -= self.rf_params.t_rev[
                turn + 1
            ]
            # Synchronize the bunch with the particles that are on the
            # RHS of the current frame applying kick and drift to the
            # bunch
            # After that all the particles are in the new updated frame
            self.insiders_dt = bm.ascontiguousarray(
                self.beam.dt[self.indices_inside_frame]
            )
            self.insiders_dE = bm.ascontiguousarray(
                self.beam.dE[self.indices_inside_frame]
            )
            self.kick(self.insiders_dt, self.insiders_dE, turn)
            self.drift(self.insiders_dt, self.insiders_dE, turn + 1)
            self.beam.dt[self.indices_inside_frame] = self.insiders_dt
            self.beam.dE[self.indices_inside_frame] = self.insiders_dE
            # Check all the particles on the left of the just updated
            # frame and apply a second kick and drift to them with the
            # previous wave after having changed reference.
            self.indices_left_outside = bm.where(self.beam.dt < 0)[0]
        else:
            self.kick(self.beam.dt, self.beam.dE, turn)
            self.drift(self.beam.dt, self.beam.dE, turn + 1)
            # Check all the particles on the left of the just updated
            # frame and apply a second kick and drift to them with the
            # previous wave after having changed reference.
            self.indices_left_outside = bm.where(self.beam.dt < 0)[0]
        if len(self.indices_left_outside) > 0:
            left_outsiders_dt = bm.ascontiguousarray(
                self.beam.dt[self.indices_left_outside]
            )
            left_outsiders_dE = bm.ascontiguousarray(
                self.beam.dE[self.indices_left_outside]
            )
            left_outsiders_dt += self.rf_params.t_rev[turn + 1]
            self.kick(left_outsiders_dt, left_outsiders_dE, turn)
            self.drift(left_outsiders_dt, left_outsiders_dE, turn + 1)
            self.beam.dt[self.indices_left_outside] = left_outsiders_dt
            self.beam.dE[self.indices_left_outside] = left_outsiders_dE

    def _kickdrift_considering_periodicity_gpu(self, turn: int):
        """Kick&drift considering t_rev for continuity

        Notes
        -----
        Same as self._kickdrift_considering_periodicity, but for GPU

        Parameters
        ----------
        turn
            Current turn
        """
        if self.solver != "simple":
            warnings.warn(
                "If you require faster tracking with 'periodicity=True' on the GPU:"
                " Switch solver to 'simple' or rewrite"
                " 'kickdrift_considering_periodicity' to consider different drift equation!",
                PerformanceWarning,
            )
            self._kickdrift_considering_periodicity(turn=turn)

        # parameters to calculate coeff of drift
        T0 = self.rf_params.t_rev[turn + 1]
        length_ratio = self.rf_params.length_ratio
        eta_zero = self.rf_params.eta_0[turn + 1]
        beta = self.rf_params.beta[turn + 1]
        energy = self.rf_params.energy[turn + 1]

        n_rf = self.rf_params.voltage.shape[0]
        from blond.gpu import GPU_DEV

        kickdrift_considering_periodicity = GPU_DEV.mod.get_function(
            "kickdrift_considering_periodicity"
        )
        kickdrift_considering_periodicity(
            args=(
                self.beam.dt,
                self.beam.dE,
                precision.real_t(self.rf_params.t_rev[turn + 1]),
                n_rf,
                self.rf_params.voltage[:, turn],
                self.rf_params.omega_rf[:, turn],
                self.rf_params.phi_rf[:, turn],
                precision.real_t(self.rf_params.particle.charge),
                precision.real_t(self.acceleration_kick[turn]),
                precision.real_t(
                    T0 * length_ratio * eta_zero / (beta * beta * energy)
                ),  # turn+1
                len(self.beam.dt),
            ),
            block=GPU_DEV.block_size,
            grid=GPU_DEV.grid_size,
        )

    def to_gpu(self, recursive=True):
        """
        Transfer all necessary arrays to the GPU
        """
        # Check if to_gpu has been invoked already
        if hasattr(self, "_device") and self._device == "GPU":
            return

        # transfer recursively objects
        if recursive:
            if self.profile is not None:
                self.profile.to_gpu()
            if self.totalInducedVoltage is not None:
                self.totalInducedVoltage.to_gpu()
            if self.beam is not None:
                self.beam.to_gpu()
            if self.beamFB is not None:
                self.beamFB.to_gpu()
            if self.rf_params is not None:
                self.rf_params.to_gpu()

        if hasattr(self, "rf_voltage"):
            self.rf_voltage = self.rf_params.rf_voltage

        # to make sure it will not be called again
        self._device: DeviceType = "GPU"

    def to_cpu(self, recursive=True):
        """
        Transfer all necessary arrays back to the CPU
        """
        # Check if to_cpu has been invoked already
        if hasattr(self, "_device") and self._device == "CPU":
            return

        # transfer recursively objects
        if recursive:
            if self.profile is not None:
                self.profile.to_cpu()
            if self.totalInducedVoltage is not None:
                self.totalInducedVoltage.to_cpu()
            if self.beam is not None:
                self.beam.to_cpu()
            if self.beamFB is not None:
                self.beamFB.to_cpu()
            if self.rf_params is not None:
                self.rf_params.to_cpu()

        import cupy as cp

        if hasattr(self, "rf_voltage"):
            self.rf_voltage = cp.asnumpy(self.rf_voltage)

        # to make sure it will not be called again
        self._device: DeviceType = "CPU"
