# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""
Solvers to calculate the wake potential from impedance sources.

Notes
-----
Authors:
Alexandre Lasheen
Danilo Quartullo,
Juan F. Esteban Mueller
Leonard Thiele
Markus Schwarz
Simon Lauber
"""

from __future__ import annotations

import warnings
from copy import copy, deepcopy
from typing import TYPE_CHECKING

import numpy as np
from scipy.constants import elementary_charge as e
from scipy.fft import next_fast_len

from blond.core.backends.backend import backend
from blond.core.base import AltersReference, DynamicParameter
from blond.core.beam.base import BeamBaseClass
from blond.core.ordering import requires
from blond.generals.warnings_ import PerformanceWarning
from blond.physics.impedances.base import (
    FreqDomain,
    SupportsVectorFittedModel,
    TimeDomain,
    WakeField,
    WakeFieldSolver,
)
from blond.physics.impedances.sources import InductiveImpedance, Resonators
from blond.physics.profiles import (
    DynamicProfileConstCutoff,
    DynamicProfileConstNBins,
    StaticProfile,
)
from blond.physics.profiles_sparse import EquidistantMultiProfile
from blond.physics.rf_station import RFStationBaseClass

if TYPE_CHECKING:  # pragma: no cover
    from cupy.typing import NDArray as CupyArray
    from numpy.typing import NDArray as NumpyArray

    from blond.core.reference_clock.reference_clock import (
        ReferenceCoordinates,
    )
    from blond.core.ring.ring import Ring
    from blond.core.simulation.simulation import Simulation


class InductiveImpedanceSolver(WakeFieldSolver):
    """Wakefield solver specialized for :class:`blond.physics.impedances.sources.InductiveImpedance`."""

    def __init__(self):
        super().__init__()
        self._beam: BeamBaseClass | None = None
        self._Z_over_n: float | None = None
        self._turn_counter: DynamicParameter | None = None
        self._parent_wakefield: WakeField | None = None
        self._simulation: Simulation | None = None

    def on_wakefield_init_simulation(
        self, simulation: Simulation, parent_wakefield: WakeField
    ):
        """
        Lateinit method when WakeField is late-initialized.

        Parameters
        ----------
        simulation
            `Simulation` context manager.
        parent_wakefield
            Wakefield that this solver affiliated to.
        """
        self._parent_wakefield = parent_wakefield
        assert all(
            isinstance(o, InductiveImpedance) for o in parent_wakefield.sources
        )
        impedances: tuple[InductiveImpedance, ...] = parent_wakefield.sources
        self._Z_over_n = float(sum(o.Z_over_n for o in impedances))
        self._turn_counter = simulation.turn_counter
        self._simulation = simulation

    def calc_induced_voltage(
        self, beam: BeamBaseClass
    ) -> NumpyArray | CupyArray:
        """
        Calculate the induced voltage based on the beam profile and beam parameters.

        Parameters
        ----------
        beam
            Simulation object of a particle beam.

        Returns
        -------
        induced_voltage
            Induced voltage, in [V].
        """
        _factor = self._hist_y_to_intensity_factor(
            beam=beam,
            profile=self._parent_wakefield.profile,
        )
        factor = backend.float(
            (_factor / (2 * np.pi))
            * (self._simulation.ring.circumference / beam.reference.velocity)
            / self._parent_wakefield.profile.hist_step
        )
        diff = self._parent_wakefield.profile.gradient_hist_y
        return factor * diff * self._Z_over_n


class PeriodicFreqSolver(WakeFieldSolver):
    """
    General wakefield solver to calculate wake-fields via frequency domain.

    Parameters
    ----------
    t_periodicity
        Periodicity that is assumed for fast fourier transform, in [s].
    allow_next_fast_len
        Allow to slightly change `t_periodicity` for
        faster execution of fft via `scipy.fft.next_fast_len`.
    warn_above_n_time
        Emit a :class:`~blond.generals.warnings_.PerformanceWarning` when the
        FFT length ``n_time = t_periodicity / hist_step`` exceeds this many
        points. A large value usually means the profile is short compared to
        `t_periodicity` and `TimeDomainFftSolver` would be a better fit.
        Set to ``None`` to disable the check. Defaults to ``1_000_000``.

    Attributes
    ----------
    allow_next_fast_len
        Allow to slightly change `t_periodicity` for
        faster execution of fft via `scipy.fft.next_fast_len`.
    expect_profile_change
        If true, reloads internal data on each
        `calc_induced_voltage` for proper updating with
        dynamic parameters.
    warn_above_n_time
        FFT-length threshold above which a performance warning is emitted.
        ``None`` disables the check.

    Notes
    -----
    This solver is intended for the case, that the
    length of the beam profile is in the order of time as one revolution
    around the synchrotron takes ( long profiles).
    """

    def __init__(
        self,
        t_periodicity: float | None = None,
        allow_next_fast_len: bool = False,
        warn_above_n_time: int | None = 1_000_000,
    ):
        super().__init__()
        self.allow_next_fast_len = allow_next_fast_len
        self.warn_above_n_time = warn_above_n_time
        self.expect_profile_change: bool = False
        self.expect_impedance_change = False

        self._t_periodicity = t_periodicity
        self._parent_wakefield: WakeField | None = None
        self._n_time: int | None = None
        self._freq_x: NumpyArray | None = None
        self._freq_y: NumpyArray | None = None

        self._simulation: Simulation | None = None

        self._freq_y_needs_update = True  # at least one update

        self._induced_voltage_buffer = {}

    def on_wakefield_init_simulation(
        self, simulation: Simulation, parent_wakefield: WakeField
    ):
        """
        Lateinit method when WakeField is late-initialized.

        Parameters
        ----------
        simulation
            `Simulation` context manager.
        parent_wakefield
            Wakefield that this solver affiliated to.
        """
        if self._t_periodicity is None:
            self._t_periodicity = simulation.get_t_rev_init()
            print(
                f"Set t_periodicity={self._t_periodicity:.3e} s ("
                f"{(1 / self._t_periodicity):.3e} Hz) for"
                f" {self}"
            )
        self._simulation = simulation
        if parent_wakefield.profile is not None:
            is_static = isinstance(parent_wakefield.profile, StaticProfile)
            is_dynamic = isinstance(
                parent_wakefield.profile,
                DynamicProfileConstCutoff | DynamicProfileConstNBins,
            )
            self._parent_wakefield = parent_wakefield
            self._update_internal_data()

            if is_dynamic:
                if self.expect_profile_change is False:
                    warnings.warn(
                        f"Because you are using"
                        f" a `{type(parent_wakefield.profile)}`,"
                        f" the variable `update_on_calc` is set to"
                        f" True, which might impact performance."
                        f" Set True by yourself to deactivate this warning.",
                        stacklevel=2,
                    )
                    self.expect_profile_change = True
            elif is_static:
                pass
            else:
                raise NotImplementedError(
                    f"Unrecognized type(profile) = {type(parent_wakefield.profile)}"
                )
        else:
            raise Exception(f"{parent_wakefield.profile=}")

        for source in self._parent_wakefield.sources:
            if source.is_dynamic:
                if self.expect_impedance_change is False:
                    warnings.warn(
                        f"Because `{source}` is dynamic,"
                        f" the variable `expect_impedance_change` is set to"
                        f" True, which might impact performance."
                        f" Set True by yourself to deactivate this warning.",
                        stacklevel=2,
                    )
                    self.expect_impedance_change = True
                break

    @property
    def t_periodicity(self) -> float | None:
        """
        Periodicity that is assumed for fast fourier transform in  [s].

        Returns
        -------
        t_periodicity
            Periodicity for FFT, in [s]. ``None`` if it was not given on
            construction and the solver is not initialized yet.
        """
        return self._t_periodicity

    @t_periodicity.setter
    def t_periodicity(self, t_periodicity: float):
        self._t_periodicity = t_periodicity
        self._update_internal_data()
        self._freq_y_needs_update = True

    def _update_internal_data(self):
        """Rebuild internal data model."""
        assert self._parent_wakefield.profile is not None
        self._n_time = int(
            round(
                self._t_periodicity / self._parent_wakefield.profile.hist_step,
                0,
            )
        )
        assert self._n_time >= self._parent_wakefield.profile.n_bins, (
            f"Increase `t_periodicity` so that it is at least"
            f" as long as the beam profile or decrease the profile size."
            f" {self._n_time=}, but {self._parent_wakefield.profile.n_bins=}."
        )
        if self.allow_next_fast_len:
            self._n_time = next_fast_len(
                self._n_time,
                real=True,
            )

        if (self.warn_above_n_time is not None) and (
            self._n_time > self.warn_above_n_time
        ):
            warnings.warn(
                f"`PeriodicFreqSolver` builds an FFT of {self._n_time} points"
                f" every update (n_bins="
                f"{self._parent_wakefield.profile.n_bins}). This is because the"
                f" profile is short compared to t_periodicity="
                f"{self._t_periodicity:.3e} s. Consider a shorter"
                f" `t_periodicity`, or `TimeDomainFftSolver` for short"
                f" profiles. Set `warn_above_n_time=None` to silence this.",
                PerformanceWarning,
                stacklevel=2,
            )

        self._freq_x = backend.fft.rfftfreq(
            self._n_time, d=self._parent_wakefield.profile.hist_step
        ).astype(backend.float)

        self._freq_y_needs_update = True

    def _update_impedance_sources(self, beam: BeamBaseClass) -> None:
        """
        Update `_freq_y` array if `self._freq_y_needs_update=True`.

        Parameters
        ----------
        beam
            Beam class to interact with this element.
        """
        # be lazy
        if not self._freq_y_needs_update:
            return

        if (self._freq_y is None) or (
            self._freq_x.shape != self._freq_y.shape
        ):
            self._freq_y = backend.zeros_like(
                self._freq_x, dtype=backend.complex
            )
        else:
            self._freq_y[:] = 0 + 0j
        for source in (
            self._parent_wakefield.sources
        ):  # todo update only dynamic sources
            if isinstance(source, FreqDomain):
                freq_y = source.get_impedance(
                    freq_x=self._freq_x,
                    simulation=self._simulation,
                    beam=beam,  # FIXME
                    hist_step=self._parent_wakefield.profile.hist_step,
                )
                assert not backend.any(backend.isnan(freq_y)), (
                    f"{type(source).__name__}"
                )

                self._freq_y += backend.array(freq_y, dtype=backend.complex)
                # potentially on gpu
            else:
                raise Exception(
                    "Can only accept impedance that support `FreqDomain`"
                )
        # Factor relating Fourier transform and DFT
        self._freq_y /= self._parent_wakefield.profile.hist_step

        self._freq_y_needs_update = False  # after update, set lazy flag

    def calc_induced_voltage(
        self, beam: BeamBaseClass
    ) -> NumpyArray | CupyArray:
        """
        Calculate the induced voltage based on the beam profile and beam parameters.

        Parameters
        ----------
        beam
            Simulation object of a particle beam.

        Returns
        -------
        induced_voltage
            Induced voltage, in [V].
        """
        if self.expect_profile_change:  # dynamic profiles
            self._update_internal_data()  # might cause performance issues :(
        elif self.expect_impedance_change:
            # always trigger update
            self._freq_y_needs_update = True

        self._update_impedance_sources(beam=beam)

        _factor = self._hist_y_to_intensity_factor(
            beam=beam,
            profile=self._parent_wakefield.profile,
        )

        # `n=self._n_time` is required: the half spectrum is ambiguous
        # about the signal length and irfft defaults to the (wrong for
        # odd `_n_time`) even length `2 * (n_freq - 1)`.
        key = self._n_time
        if key in self._induced_voltage_buffer:
            # use `out` variable of fft to avoid array creation
            if backend.is_gpu:
                # At the time of writing (2025), out is not a keyword argument
                # of cp.fft.rfft, but might be in future.
                out = backend.fft.irfft(
                    self._freq_y
                    * self._parent_wakefield.profile.beam_spectrum(
                        n_fft=self._n_time
                    ),
                    n=self._n_time,
                )
            else:
                out = self._induced_voltage_buffer[key]
                backend.fft.irfft(
                    self._freq_y
                    * self._parent_wakefield.profile.beam_spectrum(
                        n_fft=self._n_time
                    ),
                    n=self._n_time,
                    out=out,
                )

            out *= _factor
            self._induced_voltage_buffer[key] = out
        else:
            # create array and safe it to buffer
            self._induced_voltage_buffer[key] = _factor * backend.fft.irfft(
                self._freq_y
                * self._parent_wakefield.profile.beam_spectrum(
                    n_fft=self._n_time
                ),
                n=self._n_time,
            )
        # calculation in frequency domain must be with full periodicity.
        # The profile and corresponding induced voltage is only a part of
        # the full periodicity and must be thus truncated
        return self._induced_voltage_buffer[key][
            : self._parent_wakefield.profile.n_bins
        ]


class TimeDomainFftSolver(WakeFieldSolver):
    """
    Solver to calculate induced voltage using fftconvolve(wake,profile).

    Parameters
    ----------
    allow_next_fast_len : bool, optional
        If True, use scipy's next_fast_len to optimize FFT length.
        Default is True.

    Notes
    -----
    This method is intended for beam profiles that are only a fraction of
    the synchrotron revolution time (short profiles).
    """

    def __init__(
        self,
        allow_next_fast_len: bool = True,
    ):
        super().__init__()
        self.expect_impedance_change = False
        self._allow_next_fast_len = allow_next_fast_len

        self._parent_wakefield: WakeField | None = None
        self._impedance_from_wake_y: NumpyArray | None = None
        self._simulation: Simulation | None = None

        self._impedance_from_wake_y_needs_update = True  # update at least once

    @requires(["MagneticCycleBase"])  # because InductiveImpedance.get_
    def on_wakefield_init_simulation(
        self, simulation: Simulation, parent_wakefield: WakeField
    ) -> None:
        """
        Lateinit method when WakeField is late-initialized.

        Parameters
        ----------
        simulation
            `Simulation` context manager.
        parent_wakefield
            Wakefield that this solver affiliated to.
        """
        self._simulation = simulation
        if parent_wakefield.profile is not None:
            is_dynamic = isinstance(
                parent_wakefield.profile,
                DynamicProfileConstCutoff | DynamicProfileConstNBins,
            )
            self._parent_wakefield = parent_wakefield
            self._impedance_from_wake_y_needs_update = True

            if is_dynamic and self.expect_impedance_change is False:
                warnings.warn(
                    f"Because you are using"
                    f" a `{type(parent_wakefield.profile)}`,"
                    f" the variable `update_on_calc` is set to"
                    f" True, which might impact performance."
                    f" Set True by yourself to deactivate this warning.",
                    stacklevel=2,
                )
                self.expect_impedance_change = True
            elif isinstance(parent_wakefield.profile, StaticProfile):
                pass
            else:
                raise NotImplementedError(
                    f"Unrecognized type(profile) = {type(parent_wakefield.profile)}"
                )
        else:
            raise Exception(f"{parent_wakefield.profile=}")
        for source in self._parent_wakefield.sources:
            if source.is_dynamic:
                if self.expect_impedance_change is False:
                    warnings.warn(
                        f"Because `{source}` is dynamic,"
                        f" the variable `expect_impedance_change` is set to"
                        f" True, which might impact performance."
                        f" Set True by yourself to deactivate this warning.",
                        stacklevel=2,
                    )
                    self.expect_impedance_change = True
                break

    def _update_impedance_sources(self, beam: BeamBaseClass) -> None:
        """
        Update `_impedance_from_wake_y` array if `self._impedance_from_wake_y_needs_update=True`.

        Parameters
        ----------
        beam
            Beam class to interact with this element.
        """
        if not self._impedance_from_wake_y_needs_update:
            return
        _wake_x = self._parent_wakefield.profile.hist_x
        _wake_x = _wake_x - _wake_x.min()

        n_fft = 2 * len(_wake_x)
        if self._allow_next_fast_len:
            n_fft = next_fast_len(n_fft)

        n_t = (n_fft // 2) + 1

        if (self._impedance_from_wake_y is None) or (
            (n_t,) != self._impedance_from_wake_y.shape  # tuple vs shape-tuple
        ):
            self._impedance_from_wake_y = backend.zeros(
                n_t, dtype=backend.complex
            )
        else:
            self._impedance_from_wake_y[:] = 0 + 0j

        for source in self._parent_wakefield.sources:
            if isinstance(source, TimeDomain):
                # get the wake functions in time
                # but store already fft(wake) for convolution later
                impedance_from_wake_y_tmp = source.get_impedance_from_wake(
                    time=_wake_x,
                    simulation=self._simulation,
                    beam=beam,
                    n_fft=n_fft,
                )
                assert not backend.any(
                    backend.isnan(impedance_from_wake_y_tmp)
                ), f"{type(source).__name__}"
                self._impedance_from_wake_y += backend.array(
                    impedance_from_wake_y_tmp,
                    dtype=backend.complex,
                )
            else:
                raise Exception(
                    "Can only accept impedance that support `TimeDomain`"
                )

        self._impedance_from_wake_y_needs_update = False

    def calc_induced_voltage(
        self, beam: BeamBaseClass
    ) -> NumpyArray | CupyArray:
        """
        Calculate the induced voltage based on the beam profile and beam parameters.

        Parameters
        ----------
        beam
            Simulation object of a particle beam.

        Returns
        -------
        induced_voltage
            Induced voltage, in [V].
        """
        if self.expect_impedance_change:
            self._impedance_from_wake_y_needs_update = True
        self._update_impedance_sources(beam=beam)

        _factor = self._hist_y_to_intensity_factor(
            beam=beam,
            profile=self._parent_wakefield.profile,
        )
        # Calculate the convolution of the wake and the beam
        # Usually this would be np.convolve(wake, beam).
        # This can be also done via fftconvolve.
        # Using ifft(fft(wake) * fft(beam)).
        # fft(wake)  is already precalculated in the memory.
        n_fft = 2 * len(self._parent_wakefield.profile.hist_x)
        if self._allow_next_fast_len:
            n_fft = next_fast_len(n_fft)
        # `n=n_fft` is required: `next_fast_len` may return an odd
        # length, which irfft cannot infer from the half spectrum.
        induced_voltage = _factor * backend.fft.irfft(
            self._impedance_from_wake_y
            * self._parent_wakefield.profile.beam_spectrum(n_fft=n_fft),
            n=n_fft,
        )

        # The convolution result is n_fft samples long; the caller
        # (`WakeField.calc_induced_voltage`) truncates it to the
        # `n_bins` samples covered by the profile.
        return induced_voltage


class SingleTurnResonatorConvolutionSolver(WakeFieldSolver):
    """
    Calculates the induced voltage by convolution of a wake with the bunch.

    Notes
    -----
    This solver is only compatible with
    :class:`~blond.physics.impedances.sources.Resonators` sources.
    """

    def __init__(self):
        super().__init__()
        self._wake_function_vals: NumpyArray | None = None
        self._wake_function_time: NumpyArray | None = None
        self._wake_function_vals_needs_update = True  # initialization

        self._parent_wakefield: WakeField | None = None

    def on_wakefield_init_simulation(
        self, simulation: Simulation, parent_wakefield: WakeField
    ) -> None:
        """
        Lateinit method when WakeField is late-initialized.

        Parameters
        ----------
        simulation
            `Simulation` context manager.
        parent_wakefield
            Wakefield that this solver affiliated to.
        """
        if parent_wakefield.profile is None:
            raise ValueError("Parent wakefield needs to have a profile.")
        self._parent_wakefield = parent_wakefield
        self._wake_function_vals_needs_update = True

        if not isinstance(parent_wakefield.profile, StaticProfile):
            raise RuntimeError(
                f"Expected `StaticProfile` but got {type(parent_wakefield.profile)=}."
            )

        for source in self._parent_wakefield.sources:
            if source.is_dynamic or not isinstance(source, Resonators):
                raise RuntimeError(
                    f"Expected `Resonators` and not source.is_dynamic, but got {type(source)=}."
                )

    def _update_potential_sources(self, zero_pinning: bool = False) -> None:
        """
        Update the internal wake kernels.

        Update `_wake_function_time`  and `_wake_function_vals` arrays
        if `self._wake_function_vals_needs_update=True`

        The time axis is chosen based on the profile in `_parent_wakefield.profile`

        Parameters
        ----------
        zero_pinning
            Causes values <= self._parent_wakefield.profile.hist_step * np.finfo(float).eps * len(self._wake_function_time)
            to be pinned to exactly zero. This prevents issues with the heaviside function around the 0 timestamp.
        """
        if not self._wake_function_vals_needs_update:
            return
        hist_step = self._parent_wakefield.profile.hist_step
        arr_len = len(self._parent_wakefield.profile.hist_x)
        if self._parent_wakefield.profile.hist_y[0] != 0.0:
            warnings.warn(
                "particle detected in leading edge bin, simulation might become unstable",
                stacklevel=1,
            )
        elif self._parent_wakefield.profile.hist_y[-1] != 0.0:
            warnings.warn(
                "particle detected in trailing edge bin, simulation might become unstable",
                stacklevel=1,
            )
        self._wake_function_time = backend.linspace(
            -(arr_len - 1) * hist_step,
            arr_len * hist_step,
            int(2 * arr_len - 1),
            endpoint=False,
        )  # necessary for boundary effects
        if zero_pinning:
            self._wake_function_time[
                backend.abs(self._wake_function_time)
                <= self._parent_wakefield.profile.hist_step
                * np.finfo(float).eps
                * len(self._wake_function_time)
            ] = 0.0
        self._wake_function_vals = backend.zeros_like(self._wake_function_time)
        for source in self._parent_wakefield.sources:
            self._wake_function_vals += source.get_wake(
                self._wake_function_time
            )

        self._wake_function_vals_needs_update = False  # avoid repeated update

    def calc_induced_voltage(
        self, beam: BeamBaseClass
    ) -> NumpyArray | CupyArray:
        """
        Calculate the induced voltage with the beam profile and parameters.

        Parameters
        ----------
        beam
            Simulation object of a particle beam.

        Returns
        -------
        induced_voltage
            Induced voltage in [V].
        """
        if self._wake_function_vals_needs_update:
            self._update_potential_sources()

        # Direction-signed charge: a counter-rotating beam's gap current has
        # the same sign as the co-rotating one; plain particle charge for
        # co-rotating beams (see WakeField._track kick convention).
        _charge_per_macroparticle = (
            -1 * beam.signed_charge_with_direction() * e
        ) * (
            beam.intensity
            * self._parent_wakefield.profile.hist_y_to_density_factor
        )

        return _charge_per_macroparticle * backend.convolve(
            self._wake_function_vals,
            self._parent_wakefield.profile.hist_y,
            mode="valid",
        )


class MultiPassResonatorSolver(WakeFieldSolver):
    """
    Calculates the multi-turn wake function.

    Solver, which saves the profiles of past passes and sums the
    wake fields of all previous and the current pass together.

    Parameters
    ----------
    decay_fraction_threshold
        Until which fraction of the decay will the profile
        still be considered for multi-pass wake calculation.
    allow_delta_t_zero
        Debugging flag to allow two beams to calculate the induced
        voltage at the same time, i.e. to deposit at the same reference
        time (``delta_t = 0``). Coincident passages of two
        counter-rotating beams then get **wrong** kicks, not merely
        order-dependent ones: the first-tracked beam misses the other's
        simultaneous cross-wake entirely, and the second takes the full
        ``W(0)`` of the first where the beam-loading theorem gives
        ``W(0)/2``. For two equal coincident charges the kicks come out
        as ``0.5`` and ``1.5`` times the correct value -- the sum
        survives, the split does not -- so the two beams differ
        spuriously and swapping the track order swaps which one is
        under-kicked. Symmetrising it is a deliberate non-goal; a
        coincident deposit therefore emits a second, runtime
        ``UserWarning`` saying the result is wrong (once per solver).
        The flag suits single-beam use, or serves as a
        numerical-tolerance escape for equal arrival times, but it is not
        a meeting-azimuth two-beam model; see the *Counter-rotating
        beams* warning in ``docs/feedbacks/mucol_cavity_feedback.rst``.
        Constructing with ``True`` emits a ``UserWarning``.
        Default is False.
    delta_f
        Static frequency offset in [Hz]. A pure offset, in *both* modes,
        and never the thing that decides whether the resonator retunes:

        * with ``retune_to_rf=True`` the centre frequency is the design
          frequency of that pass plus ``delta_f``, recomputed on every
          pass;
        * with ``retune_to_rf=False`` the centre frequency is the
          **constructed** centre frequency plus ``delta_f``, applied
          exactly once at late init. A fixed-frequency resonator
          deliberately offset from nominal -- a detuned higher-order
          mode, say -- is an ordinary configuration.

        Default is ``0.0``, no offset.
    retune_to_rf
        Whether the resonator follows the parent RF station's design
        frequency. Retuning happens if and only if this is ``True``;
        nothing about ``delta_f`` switches it on or off. ``True`` is the
        accelerating *fundamental* mode: the resonance is the design RF
        of every ring section plus ``delta_f``, also between two
        passages, and the carried wake is given the phase and damping
        accumulated over those sections (see *Resonance history* below).
        ``False`` (the default) is the
        fixed-frequency (higher-order-mode) case: the resonator keeps its
        constructed centre frequency, offset once by ``delta_f``, no
        parent RF station is required, and the phase-clock rotation stays
        off. Under a fast ramp that fixed-frequency path has a residual
        against an analytic fixed-frequency reference which is NOT a
        solver error; see the *Frame-time fidelity* note below for the
        lever that removes it.

    Attributes
    ----------
    retune_to_rf
        Whether the resonance follows the parent RF station's design
        frequency through every ring section. Set from the constructor
        argument of the same name, and from nothing else.
    delta_f
        The frequency offset in [Hz], as a plain float. Applied on every
        pass when ``retune_to_rf`` is true, once at late init when it is
        false.
    _constructed_center_frequency
        Centre frequency in [Hz] of the offset resonance *as
        constructed*, snapshotted the first time the fixed-frequency
        offset is applied and ``None`` until (and unless) that happens.
        The offset is always computed from this snapshot rather than
        added to the resonator's current value, so re-running the
        late-init hook cannot accumulate it.
    _wake_function_vals
        List of wake function values: 0th entry being from the current pass,
        subsequent entries from previous passes.
    _wake_function_time
        Time axes corresponding to _wake_function_vals.

    _past_profiles
        List of previously passed profiles: 0th entry being from the current pass,
        subsequent entries from previous passes.
    _past_profile_times
        time axes corresponding to _past_profiles.

    Notes
    -----
    **``retune_to_rf`` and ``delta_f`` are orthogonal.** The first states
    the tracking mode, the second is a frequency offset that is
    meaningful in either mode; neither is inferred from the other. In the
    fixed-frequency mode the offset is applied to the resonance the
    solver manages -- ``sources[0]._center_frequencies[0]``, the same
    entry the retuning path writes -- once, in
    :meth:`on_wakefield_init_simulation`, before the storage time is
    derived from the resulting decay time.

    **Resonance history with retuning.** One cavity has one resonance.
    With ``retune_to_rf=True`` it is
    ``omega_k = omega_rf_design(beta_k) + 2 pi delta_f`` in ring section
    ``k``, where ``beta_k`` is the design velocity there. Between two
    passages of the parent station the design energy steps at every RF
    station in between, so the phase the resonator accumulates is
    ``Phi = sum_k omega_k T_k`` over the sections, ``T_k`` being their
    duration. The wake of a stored deposit is evaluated at the frequency
    ``omega`` of the current passage and rotated by the rest,
    ``delta_phi = Phi - omega sum_k T_k``. The sections are rebuilt at
    every passage by walking a copy of the reference of the beam that
    deposited last through the ring, in the direction of that beam, up to
    the arrival of the current one (``_walk_design_rf``): the same
    elements and energy programme the cavity feedback rebuilds its coarse
    grid from. An element that changes the energy along its length
    (:class:`~blond.physics.drifts.DriftSubstepped`) counts as one
    section at the frequency it ends on.

    The damping ``exp(-omega t / 2 Q)`` follows the same history, by the
    factor ``exp(-delta_phi / 2 Q)``. With a single RF station the design
    RF only changes at the passages, and the frequency of the last passage
    holds for the whole interval.

    **Multiple resonances with retuning.** Only the first frequency of the
    first source is retuned, and only that source's carried wake is
    rotated by the phase clock; further sources keep their constructed
    frequencies and are added unrotated, so a retuned fundamental and
    fixed-frequency modes in separate sources superpose exactly. With
    ``retune_to_rf=True`` the first source must therefore hold the retuned
    resonance alone: initialization raises ``ValueError`` if it holds
    several, since their wakes cannot be evaluated apart.

    **Frame-time fidelity (fixed-frequency wakes under a fast ramp).** With
    ``retune_to_rf=False`` the resonator does not retune, so the carried-wake
    phase is just ``omega_0`` times the gap between arrival times and the
    accumulated-phase rotation below is identically zero: the only thing
    that sets the accuracy is how precisely the *reference clock* reports
    those arrival times. That clock is advanced by the drifts, and
    :class:`~blond.physics.drifts.DriftSimple` advances it with a single
    ``beta`` across the whole arc (``beta`` steps only at the cavity). That
    is self-consistent with the localised-energy model, but coarse once
    ``beta`` moves within a turn: at 4 GeV single-section it is off by
    ~0.22 ``t_rf`` over five turns, which is radians of wake phase, and the
    solver faithfully reproduces the wake of the times it is given. The fix
    is a finer frame, not a resonator change -- use
    :class:`~blond.physics.drifts.DriftSubstepped`, which adapts the
    reference energy several times across each arc; with enough sub-steps
    this solver matches the analytic fixed-frequency reference to machine
    precision every turn. Negligible wherever ``beta`` is effectively
    constant. The *fundamental* mode is the other case: it follows the RF, so
    it needs the retuning path (``retune_to_rf=True``) and its phase-clock
    rotation, not a finer frame.

    A cross-direction wake interaction -- a counter-rotating pass crossing an
    opposite-direction pass in the stored history -- requires every source to
    define its counter-rotating shunt ``R_CR``
    (``shunt_impedances_counter_witness``); :meth:`calc_induced_voltage`
    raises otherwise. A *lone* counter-rotating beam's own wake is
    ``R_CR``-independent (the XOR direction test selects the ordinary
    same-direction wake), so it needs no ``R_CR`` and does not raise. Note
    that :class:`MultiPoleSparseSolve` differs: it fails fast for *any*
    counter-rotating beam with ``R_CR`` unset (it bakes the cross-sign array
    up front and cannot cheaply single out the lone-beam case).
    """

    # Elements of the ring, found from the ring itself already.
    skip_find_instances_attributes = ["_elements_ahead"]

    def __init__(
        self,
        decay_fraction_threshold: float = 0.001,
        allow_delta_t_zero: bool = False,
        delta_f: float = 0.0,
        retune_to_rf: bool = False,
    ):
        # This import is here because of sphinx warning
        # `list assignment index out of range [autodoc]`
        from collections import deque

        super().__init__()

        # ``retune_to_rf`` states the MODE and nothing else: the
        # resonator is re-centred on the parent RF station's design
        # frequency on every pass if and only if it is True. ``delta_f``
        # states the OFFSET and nothing else, and applies in either mode
        # -- on top of the design frequency when retuning, on top of the
        # constructed centre frequency (once, at wakefield init) when
        # not. The two are orthogonal; neither is inferred from the other.
        self.retune_to_rf: bool = bool(retune_to_rf)
        self.delta_f: float = float(delta_f)
        # Snapshot of the constructed centre frequency, taken lazily by
        # ``_apply_fixed_frequency_offset``; see the class Attributes.
        self._constructed_center_frequency: float | None = None

        self._last_reference_time: float | None = None

        self._maximum_storage_time: float | None = None
        self._decay_fraction_threshold = decay_fraction_threshold

        self._parent_wakefield: WakeField | None = None

        # define wake function values and corresponding time axis
        self._past_profiles: deque[NumpyArray] = deque()
        self._past_profile_times: deque[NumpyArray] = deque()
        self._past_charge_per_macroparticle: deque[float] = deque()
        self._past_profiles_counter_rotation_flag: deque[bool] = deque()

        self._wake_function_vals: deque[NumpyArray] = deque()
        self._wake_function_time: deque[NumpyArray] = deque()

        # Phase-clock state for the accumulated-phase correction under a retuned
        # (accelerating) resonator. ``_phase_clock`` integrates ``omega dt``
        # over the ring sections;
        # per stored profile we keep its value and the reference time at deposit,
        # so the carried wake can be rotated by the phase the real, frequency-
        # ramping cavity accrues beyond evaluating it at the current frequency.
        self._past_profile_deposit_phase: deque[float] = deque()
        self._past_profile_deposit_time: deque[float] = deque()
        self._phase_clock: float = 0.0
        self._active_omega: float | None = None

        # What rebuilds the design RF between two passages, see
        # ``_walk_design_rf``. The ring is read at late init; a solver
        # wired by hand keeps the frequency of its last passage.
        self._n_rf_stations_in_ring: int = 0
        self._n_ring_sections: int = 0
        # Per direction of rotation (index `is_counter_rotating`), the
        # elements in the order the beam meets them behind this solver,
        # each with whether it lies behind the start of the next turn.
        self._elements_ahead: tuple[
            tuple[tuple[AltersReference, bool], ...], ...
        ] = ((), ())
        self._last_reference: ReferenceCoordinates | None = None
        self._last_turn: int | None = None
        self._last_is_counter_rotating: bool = False

        self._allow_delta_t_zero = allow_delta_t_zero
        # One-shot latch for the runtime warning below: a meeting-azimuth
        # station is coincident on every turn for every beam, so warning
        # per passage would bury the message and pay the warnings-filter
        # machinery inside the tracking loop.
        self._coincident_deposit_warned = False

        if allow_delta_t_zero:
            warnings.warn(
                "allow_delta_t_zero=True permits coincident (delta_t = 0)"
                " passages, and two coincident counter-rotating beams then"
                " receive order-dependent kicks that are simply wrong: each"
                " beam is kicked inside its own track call, so the"
                " first-tracked beam misses the other's simultaneous"
                " cross-wake -- it sees W(0)/2 where the second-tracked"
                " beam sees W(0) -- and swapping the track order swaps"
                " which beam is under-kicked by the whole mutual term."
                " The flag is meant for single-beam use, or as a"
                " numerical-tolerance escape for equal arrival times; it"
                " is not a meeting-azimuth two-beam model, and a deposit"
                " that really is coincident warns again at that point."
                " See the 'Counter-rotating beams' warning in"
                " docs/feedbacks/mucol_cavity_feedback.rst.",
                UserWarning,
                stacklevel=2,
            )

    def _determine_storage_time(self):
        """
        Determine the maximum storage time, in [s].

        Sum up the contributions of all resonators and
        determine how long they should be stored in time.
        """
        if self._parent_wakefield is None:
            raise RuntimeError(
                "Parent wakefield must be present before this function can be called."
            )
        for source in self._parent_wakefield.sources:
            # Guarding against non-resonator sources is done in on_wakefield_init_simulation
            storage_time = source.get_decay_time(
                self._decay_fraction_threshold
            )

            self._maximum_storage_time = max(
                self._maximum_storage_time, storage_time
            )

    def on_wakefield_init_simulation(
        self, simulation: Simulation, parent_wakefield: WakeField
    ) -> None:
        """
        Lateinit method when WakeField is late-initialized.

        Parameters
        ----------
        simulation
            `Simulation` context manager.
        parent_wakefield
            Wakefield that this solver affiliated to.
        """
        # Ring circumference [m], read only by the ``retune_to_rf``
        # retuning path. Deliberately created here and not defaulted in
        # ``__init__``: a solver driven by hand-wired scaffolding that
        # skips late-init must fail loudly on the missing attribute
        # rather than silently retune against a ``None`` circumference.
        self._circumference = simulation.ring.circumference

        if backend.float(0).dtype.itemsize * 8 < 64:  # noqa: PLR2004
            raise RuntimeError(
                "MultiPassResonatorSolver does only run with 64 bit backends."
            )  # pragma: no cover (only 64 bit backends now available)

        if parent_wakefield.profile is None:
            raise ValueError("Parent wakefield needs to have a profile.")
        self._parent_wakefield = parent_wakefield

        self._maximum_storage_time = 0
        self._last_reference_time = -np.finfo(float).eps

        if not isinstance(parent_wakefield.profile, StaticProfile):
            raise RuntimeError(
                f"Expected `StaticProfile` but got {type(parent_wakefield.profile)=}."
            )

        for source in self._parent_wakefield.sources:
            if source.is_dynamic or not isinstance(source, Resonators):
                raise RuntimeError(
                    f"Expected `Resonators` and not source.is_dynamic, but got {type(source)=}."
                )

        n_retuned_source_modes = len(
            self._parent_wakefield.sources[0]._center_frequencies
        )
        if self.retune_to_rf and n_retuned_source_modes > 1:
            raise ValueError(
                f"retune_to_rf=True with {n_retuned_source_modes} "
                "resonance frequencies in the first source: only the first "
                "of them is retuned, and its carried-wake phase rotation "
                "can only be applied to it if its wake is evaluated apart "
                "from the other modes. Put the retuned resonance alone in "
                "the first Resonators source and the fixed-frequency modes "
                "in further sources (or in a separate solver)."
            )

        if self.retune_to_rf:
            self._map_elements_ahead(ring=simulation.ring)

        self._apply_fixed_frequency_offset()

        self._determine_storage_time()

    def _map_elements_ahead(self, ring: Ring) -> None:
        """
        List the reference-altering elements behind this solver.

        Parameters
        ----------
        ring
            Ring holding the parent wakefield, either as an element or as
            the local wakefield of its RF station.

        Raises
        ------
        ValueError
            If a ring with several RF stations holds neither the parent
            wakefield nor its RF station.
        """
        elements = tuple(ring.elements.elements)
        self._n_rf_stations_in_ring = sum(
            isinstance(element, RFStationBaseClass) for element in elements
        )
        if self._n_rf_stations_in_ring <= 1:
            return
        self._n_ring_sections = len(ring.section_lengths)

        wakefield = self._parent_wakefield
        # A local wakefield acts before its station changes the energy, so
        # the station itself is the first element ahead of it.
        for host in (wakefield, wakefield._parent_rf_station):
            host_index = next(
                (i for i, element in enumerate(elements) if element is host),
                None,
            )
            if host_index is not None:
                break
        else:
            raise ValueError(
                "retune_to_rf=True needs the wakefield or its parent RF "
                "station to be an element of the ring, to follow the "
                "design RF from one passage to the next."
            )

        def elements_ahead(ordered, index):
            return tuple(
                (element, is_next_turn)
                for part, is_next_turn in (
                    (ordered[index:], False),
                    (ordered[:index], True),
                )
                for element in part
                if isinstance(element, AltersReference)
            )

        self._elements_ahead = (
            elements_ahead(elements, host_index),
            elements_ahead(elements[::-1], len(elements) - 1 - host_index),
        )

    def _apply_fixed_frequency_offset(self) -> None:
        """
        Offset the non-retuning resonator by ``delta_f``, exactly once.

        Only for ``retune_to_rf=False``: the retuning path re-derives the
        centre frequency (design frequency plus ``delta_f``) on every
        pass and needs no help here. The offset is written to the same
        entry that path writes, ``sources[0]._center_frequencies[0]``,
        and is always computed from
        ``_constructed_center_frequency`` -- a snapshot of the value the
        resonator was built with -- so running this hook again cannot
        stack a second offset on top of the first.

        A zero offset short-circuits before any arithmetic touches the
        centre frequency, so ``delta_f=0.0`` leaves the resonator exactly
        as constructed rather than as "constructed + 0.0".
        """
        if self.retune_to_rf or self.delta_f == 0.0:
            return

        resonators = self._parent_wakefield.sources[0]
        if self._constructed_center_frequency is None:
            self._constructed_center_frequency = float(
                resonators._center_frequencies[0]
            )
        resonators._center_frequencies[0] = (
            self._constructed_center_frequency + self.delta_f
        )

    def _remove_fully_decayed_wake_profiles(
        self, indexes_to_check: int = 2
    ) -> None:
        """
        Go through wake functions and remove all arrays above storage time.

        Goes through _wake_function_time from the back (oldest profile)
        and removes all arrays from it, which are beyond
        ``self._maximum_storage_time``. only the last
        ``indexes_to_check`` entries are checked.

        Parameters
        ----------
        indexes_to_check
            Number of indices in the list, that get checked. This is the number of indices, which starts from the back.
        """
        if len(self._past_profiles) == 0:
            return
        for _ in range(indexes_to_check):
            if len(self._past_profiles) == 0:
                return
            if (
                np.min(self._past_profile_times[-1])
                > self._maximum_storage_time
            ):  # this assumes, that the time is increasing
                # throughout the array, which is ensured, when
                # the time is shifted
                self._past_profile_times.pop()
                self._past_profiles.pop()
                self._past_profiles_counter_rotation_flag.pop()
                self._wake_function_time.pop()
                self._wake_function_vals.pop()
                self._past_profile_deposit_phase.pop()
                self._past_profile_deposit_time.pop()
                self._past_charge_per_macroparticle.pop()
            else:
                return

    def _previous_passage_time(
        self, is_counter_rotating: bool
    ) -> float | None:
        """
        Reference time the given beam last deposited its profile at.

        The stored deposits are tagged with the rotation direction of the
        beam that made them, so the most recent entry carrying the same
        tag is that beam's own previous passage. Deposit times are
        absolute and never shifted, so the difference to the current
        reference time is the beam's passage interval.

        Parameters
        ----------
        is_counter_rotating
            Rotation direction of the beam about to deposit.

        Returns
        -------
        previous_passage_time
            Reference time of that beam's previous passage, in [s], or
            `None` if it has not deposited yet -- either because this is
            its first passage or because its earlier deposits have all
            decayed out of storage.
        """
        # The two deques are parallel by construction (appended together
        # per deposit, popped together on decay). `strict=False` keeps a
        # partially populated solver -- as unit tests build -- resolvable
        # rather than raising from inside a lookup.
        for flag, deposit_time in zip(
            self._past_profiles_counter_rotation_flag,
            self._past_profile_deposit_time,
            strict=False,
        ):
            if flag == is_counter_rotating:
                return deposit_time
        return None

    def _update_past_profile_times_wake_times(
        self, current_time, is_counter_rotating: bool = False
    ):
        """
        Advance the times in the past profile arrays.

        Advance the times in the past profile arrays by delta_t = current_time - self._last_reference_time and
        set self._last_reference_time to current_time afterwards.

        Parameters
        ----------
        current_time
            Simulation time at the moment of calling, has to be > self._last_reference_time.
        is_counter_rotating
            Rotation direction of the beam that is about to deposit. Only
            used to pick the passage interval the span guard judges; the
            shift applied to the stored arrays is unaffected.
        """
        delta_t = current_time - self._last_reference_time
        assert (delta_t > 0) or self._allow_delta_t_zero, (
            f"delta t was not > 0({delta_t})"
        )  # TODO: performance = ?
        # A coincident deposit is not merely order-dependent, it is wrong
        # for BOTH passages, and nothing downstream repairs it. The
        # passage already kicked at this reference time had its induced
        # voltage returned before this profile existed, so it missed the
        # whole mutual term; this passage in turn reads that earlier
        # deposit as an ordinary stored past one and takes its full W(0)
        # where the beam-loading theorem gives W(0) / 2. For two equal
        # coincident charges the kicks come out as 0.5 and 1.5 times the
        # correct W(0) * Q: the sum survives, the split does not, so the
        # artefact appears as a spurious differential between the two
        # beams -- precisely the quantity a two-beam study measures.
        # Symmetrising this (deposit both coincident profiles, then
        # evaluate either kick) is a deliberate non-goal, so the run says
        # so out loud instead. Guarded on a stored profile: with nothing
        # deposited yet there is no earlier kick to have missed anything,
        # and `<= 0` rather than `== 0` because the flag's documented
        # purpose includes absorbing float noise on equal arrival times,
        # which can land marginally negative.
        if (
            delta_t <= 0
            and len(self._past_profiles) != 0
            and not self._coincident_deposit_warned
        ):
            self._coincident_deposit_warned = True
            warnings.warn(
                "Coincident (delta_t <= 0) deposit at reference time"
                f" {float(current_time)} s: the induced voltage computed"
                " from here on is wrong, not merely order-dependent. The"
                " passage already kicked at this time never saw this"
                " profile, and this passage takes the full W(0) of that"
                " earlier deposit where the beam-loading theorem gives"
                " W(0) / 2 -- for two equal coincident beams the kicks"
                " come out as 0.5 and 1.5 times the correct value, so the"
                " beams differ spuriously and swapping the track order"
                " swaps which one is under-kicked. This is a known,"
                " unfixed limitation of allow_delta_t_zero=True, not a"
                " tolerance to tune: there is no correct model here."
                " Keep stations off the beams' meeting azimuths instead;"
                " see the 'Counter-rotating beams' warning in"
                " docs/feedbacks/mucol_cavity_feedback.rst. Warned once"
                " per solver.",
                UserWarning,
                stacklevel=2,
            )
        # The stored past profiles are shifted by delta_t on every deposit,
        # so a profile wider than the interval between two deposits *of the
        # same beam* overlaps that beam's own previous deposit and the same
        # charge is summed twice into the induced voltage. Nothing else here
        # detects that: the assert above only rejects a non-positive clock.
        # The span judged is deliberately NOT delta_t: delta_t is the
        # inter-deposit gap, which is shorter than a passage interval
        # whenever the element is first reached mid-turn (no previous
        # deposit exists at all then) or whenever two counter-rotating
        # beams deposit alternately -- overlapping deposits there hold
        # different beams' charge, which is the cross-wake this solver
        # exists to model. So the guard uses the depositing beam's own
        # previous passage and is skipped when it has none.
        # This is otherwise the same invariant the re-binning consumers
        # check, so it goes through the profile's own guard rather than a
        # second span spelled differently here: the window is
        # `profile_duration` (the outer-edge span, cut_right - cut_left), not
        # the first-to-last-bin-centre distance this used to compute, which
        # understated it by one hist_step. Cost on a GPU backend is two
        # extra scalar device reads per passage (cut_left/cut_right are
        # cached_property, as hist_step already was), negligible against the
        # per-passage wake convolution below.
        previous_passage_time = self._previous_passage_time(
            is_counter_rotating
        )
        if previous_passage_time is not None:
            profile = self._parent_wakefield.profile
            profile.check_fits_in_span(
                float(current_time - previous_passage_time),
                span_description="the time between two consecutive passages",
                consumer=type(self).__name__,
            )
        for prof_ind, profile_time in enumerate(self._past_profile_times):
            profile_time += delta_t  # NOQA # TODO test PLW2901 `for` loop variable `profile_time` overwritten by assignment target
            self._wake_function_time[prof_ind] += delta_t

        self._last_reference_time = current_time

    def _update_past_profile_wake_functions(self, zero_pinning: bool = False):
        """
        Update the wake functions according to the new timestamps.

        The arrays are expected to be cleaned before, such that they don't
        include arrays past self._maximum_storage_time.

        Parameters
        ----------
        zero_pinning
            Clips small values to zero.
            Causes ``values <= self._parent_wakefield.profile.hist_step * np.finfo(float).eps * len(self._wake_function_time)``
            to be pinned to exactly zero.
            This prevents issues with the heaviside function
            around the 0 timestamp.
        """
        for prof_ind in range(len(self._past_profiles)):
            if (
                prof_ind == 0
            ):  # current profile does not yet have arrays initialized
                if self._parent_wakefield.profile.hist_y[0] != 0.0:
                    warnings.warn(
                        "particle detected in leading edge bin, simulation might become unstable",
                        stacklevel=1,
                    )
                elif self._parent_wakefield.profile.hist_y[-1] != 0.0:
                    warnings.warn(
                        "particle detected in trailing edge bin, simulation might become unstable",
                        stacklevel=1,
                    )
                hist_step = self._parent_wakefield.profile.hist_step
                arr_len = len(self._parent_wakefield.profile.hist_x)
                self._wake_function_time.appendleft(
                    backend.linspace(
                        -(arr_len - 1) * hist_step,
                        arr_len * hist_step,
                        int(2 * arr_len - 1),
                        endpoint=False,
                    )
                )  # necessary for boundary effects
                if zero_pinning:
                    near_floating_point_precision_mask = backend.abs(
                        self._wake_function_time[prof_ind]
                    ) <= hist_step * np.finfo(float).eps * len(
                        self._wake_function_time[prof_ind]
                    )
                    self._wake_function_time[prof_ind][
                        near_floating_point_precision_mask
                    ] = 0.0
                self._wake_function_vals.appendleft(
                    backend.zeros_like(self._wake_function_time[prof_ind])
                )
            else:
                self._wake_function_vals[prof_ind] = backend.zeros_like(
                    self._wake_function_vals[prof_ind]
                )
            # now that everything is initialized, same operation for all arrays
            need_rotation = (
                self.retune_to_rf and self._active_omega is not None
            )
            if need_rotation:
                # Rotate the carried wake of the retuned (ramping) resonance
                # by the phase it accrues beyond evaluating it at the
                # current frequency: delta_phi = sum_k omega_k T_k -
                # omega_now * elapsed. It is zero with no acceleration
                # (omega constant) and for the current pass, so single-pass
                # / static behaviour is unchanged.
                delta_phi = (
                    self._phase_clock
                    - self._past_profile_deposit_phase[prof_ind]
                ) - self._active_omega * (
                    self._last_reference_time
                    - self._past_profile_deposit_time[prof_ind]
                )
            # exclusive OR, only if directionality of current profile and
            # past profile differ, its actually counter-rotating; the first
            # one is always corotating, as it's the one of the current turn
            is_counter_rotating = (
                self._past_profiles_counter_rotation_flag[prof_ind]
                ^ self._past_profiles_counter_rotation_flag[0]
            )
            wake_time = self._wake_function_time[prof_ind]
            for source_index, source in enumerate(
                self._parent_wakefield.sources
            ):
                wake = (
                    source.get_wake_counter_rotation(wake_time)
                    if is_counter_rotating
                    else source.get_wake(wake_time)
                )
                # Only the retuned resonance -- alone in the first source,
                # checked at init -- rotates; the other sources keep their
                # constructed frequencies, and their wakes are exact as
                # evaluated.
                if need_rotation and source_index == 0:
                    wake_quadrature = (
                        source.get_wake_counter_rotation_quadrature(wake_time)
                        if is_counter_rotating
                        else source.get_wake_quadrature(wake_time)
                    )
                    wake = wake * np.cos(delta_phi) - wake_quadrature * np.sin(
                        delta_phi
                    )
                    # the damping follows the same frequencies
                    wake *= np.exp(
                        -delta_phi / (2 * float(source._quality_factors[0]))
                    )
                self._wake_function_vals[prof_ind] += wake

    def _design_center_frequency(self, beta: float) -> float:
        """
        Resonance frequency at a given design velocity.

        Parameters
        ----------
        beta
            Reference velocity as a fraction of the speed of light.

        Returns
        -------
        center_frequency
            Design RF of the parent station plus ``delta_f``, in [Hz].
        """
        return (
            self._parent_wakefield._parent_rf_station.calc_omega_rf_design(
                beam_beta=beta,
                ring_circumference=self._circumference,
            )
            / (2 * np.pi)
            + self.delta_f
        )

    def _walk_design_rf(
        self, current_time: float
    ) -> list[tuple[float, float]]:
        """
        Rebuild the resonance between the last passage and now.

        A copy of the reference of the beam that passed last is tracked
        through the elements behind this solver, in the direction of that
        beam. The energy after an RF station is read from the energy
        programme rather than by tracking the station, which would change
        the state of an element this solver does not own.

        Parameters
        ----------
        current_time
            Reference time of the current passage, in [s]. The last
            segment ends here, also when a beam of the other direction
            arrives inside a section.

        Returns
        -------
        segments
            Angular resonance frequency [rad/s] and duration [s] of every
            segment, in time order.

        Raises
        ------
        RuntimeError
            If a whole turn does not advance the reference time.
        """
        reference = copy(self._last_reference)
        is_counter_rotating = self._last_is_counter_rotating
        turn = self._last_turn
        # The walked time and the one of the beam are sums of the same
        # terms; two beams may order them differently.
        tolerance = 1e-12 * abs(current_time)
        segments: list[tuple[float, float]] = []
        while True:
            turn_start_time = reference.time
            for element, is_next_turn in self._elements_ahead[
                is_counter_rotating
            ]:
                if isinstance(element, RFStationBaseClass):
                    if element._magnetic_cycle is not None:
                        section = element.section_index
                        reference.total_energy = (
                            element._magnetic_cycle.get_target_total_energy(
                                turn_i=turn + is_next_turn,
                                section_i=(
                                    self._n_ring_sections - section - 1
                                    if is_counter_rotating
                                    else section
                                ),
                                reference_time=reference.time,
                                particle_type=reference.particle_type,
                            )
                        )
                    continue
                start_time = reference.time
                element.track_reference(reference)
                is_last = reference.time >= current_time - tolerance
                end_time = current_time if is_last else reference.time
                if end_time > start_time:
                    omega = (
                        2
                        * np.pi
                        * float(self._design_center_frequency(reference.beta))
                    )
                    segments.append((omega, end_time - start_time))
                if is_last:
                    return segments
            if reference.time <= turn_start_time:
                raise RuntimeError(
                    "The elements of the ring do not advance the reference "
                    "time, so the design RF between two passages cannot be "
                    "rebuilt."
                )
            turn += 1

    def _phase_since_last_passage(self, current_time: float) -> float:
        """
        Phase the retuned resonance accumulated since the last passage.

        Parameters
        ----------
        current_time
            Reference time of the current passage, in [s].

        Returns
        -------
        phase
            ``sum_k omega_k T_k`` over the ring sections in between, in
            [rad].
        """
        interval = current_time - self._last_reference_time
        if self._n_rf_stations_in_ring > 1 and interval > 0:
            segments = self._walk_design_rf(current_time)
            if any(omega != self._active_omega for omega, _ in segments):
                return sum(omega * duration for omega, duration in segments)
        return self._active_omega * interval

    def _update_potential_sources(self, beam: BeamBaseClass) -> None:
        """
        Update `_wake_function_time`  and `_wake_function_vals` arrays.

        The time axis is chosen based on
        the profile in `_parent_wakefield.profile`

        Parameters
        ----------
        beam
            Beam class to interact with this element.
        """
        current_time = beam.reference.time
        # Integrate omega dt over the interval just elapsed, at the design RF
        # of every ring section in between.
        if self._active_omega is not None:
            self._phase_clock += self._phase_since_last_passage(current_time)
        self._update_past_profile_times_wake_times(
            current_time, is_counter_rotating=beam.is_counter_rotating
        )
        self._remove_fully_decayed_wake_profiles()

        if len(self._past_profiles) != 0:  # ensure same time axis for profiles
            past_hist_step = float(self._past_profile_times[-1][1]) - float(
                self._past_profile_times[-1][0]
            )
            # TODO: big time jumps lead to problematic casting --> do we care about this?
            new_hist_step = float(
                self._parent_wakefield.profile.hist_x[1]
            ) - float(self._parent_wakefield.profile.hist_x[0])

            assert np.isclose(new_hist_step, past_hist_step, atol=0), (
                "Profile bin size needs to be constant: hist_step might be too small with casting to delta_t precision."
                f"{new_hist_step=} {past_hist_step=}"
            )
        self._past_profile_times.appendleft(
            backend.copy(self._parent_wakefield.profile.hist_x)
        )
        self._past_profiles.appendleft(
            backend.copy(self._parent_wakefield.profile.hist_y)
        )
        self._past_profiles_counter_rotation_flag.appendleft(
            beam.is_counter_rotating
        )
        self._past_profile_deposit_phase.appendleft(self._phase_clock)
        self._past_profile_deposit_time.appendleft(current_time)
        # Retune the resonator to track the (accelerating) beam's RF design
        # frequency, offset by delta_f. Only done in the retuning mode;
        # otherwise the resonator keeps its configured centre frequency
        # (and no parent RF station is required).
        if self.retune_to_rf:
            if self._n_rf_stations_in_ring > 1:
                # where the next passage starts to rebuild the design RF
                self._last_reference = copy(beam.reference)
                self._last_is_counter_rotating = bool(beam.is_counter_rotating)
                self._last_turn = (
                    self._parent_wakefield._parent_rf_station._turn_counter
                ).value
            dummy_reference = deepcopy(beam.reference)
            self._parent_wakefield._parent_rf_station.track_reference(
                dummy_reference, is_counter_rotating=beam.is_counter_rotating
            )
            self._parent_wakefield.sources[0]._center_frequencies[0] = (
                self._design_center_frequency(dummy_reference.beta)
            )
            # Remember the now-active angular frequency for the phase clock.
            self._active_omega = float(
                self._parent_wakefield.sources[0]._omega[0]
            )
        self._update_past_profile_wake_functions()

    def calc_induced_voltage(
        self, beam: BeamBaseClass
    ) -> NumpyArray | CupyArray:
        """
        Calculate the voltage induced by the beam profile.

        The function will call ``_update_potential_sources`` and
        then compute the induced voltage based on all profiles
        which are in the `_past_profiles` array.

        Parameters
        ----------
        beam
            Instance on which the induced voltage is to be calculated, important for reference time.

        Returns
        -------
        induced_voltage
            Induced voltage in [V].
        """
        self._update_potential_sources(beam)

        # Direction-signed charge: the deposited (persisted) gap current of a
        # counter-rotating beam has the same sign as the co-rotating one
        # (for an asymmetric fundamental mode, R_CR = -R, the loading of
        # both beams then adds constructively) and each beam's self-wake
        # decelerates it. Direction-dependent mode geometry beyond this
        # universal factor is carried per mode by
        # ``shunt_impedances_counter_witness`` (the co/counter wake
        # selection below; the parameter is the shunt the counter-rotating
        # witness experiences, its direction sign included. Pick that sign
        # by the behaviour you need -- R_CR = -R makes an opposite-charge
        # (collider) pair add up, R_CR = +R makes a same-charge pair add
        # up; the underlying parity convention is NOT defined anywhere in
        # this code base, and nothing validates the sign. See the warning
        # on Resonators.shunt_impedances_counter_witness.) Plain particle
        # charge for co-rotating beams.
        _charge_per_macroparticle = (
            -1 * beam.signed_charge_with_direction() * e
        ) * (
            beam.intensity
            * self._parent_wakefield.profile.hist_y_to_density_factor
        )
        self._past_charge_per_macroparticle.appendleft(
            _charge_per_macroparticle
        )

        wake_sum = backend.zeros_like(
            self._past_profiles[0], dtype=backend.float
        )
        for prof_ind in range(
            len(self._past_profiles)
        ):  # TODO: speedgain through circular shifting with numpy arrays instead of dequeue --> deque not usable with numba
            convolve_result = backend.convolve(
                self._wake_function_vals[prof_ind],
                self._past_profiles[prof_ind],
                mode="valid",
            )
            wake_sum += (
                backend.float(self._past_charge_per_macroparticle[prof_ind])
                * convolve_result
            )
        return wake_sum


class ContinuousMultiTurnTimeDomainSolver(WakeFieldSolver):
    """
    A solver for multi-turn wakefields, where the profile spans the entire revolution time.

    This class calculates the wakefield in cases where the
    profile spans the entire revolution time of the ring.
    The profiles from multiple turns are considered in a
    continuous manner, with neighboring profiles connected
    seamlessly across turns.

    Parameters
    ----------
    n_turns
        Number of turns that the multi-turn wake consists of.

    Notes
    -----
    Expects the parent wakefield to use a `StaticProfile`.
    This also means, that the length of a single turn should change only
    insignificantly during the runtime of the simulation, because it is
    assumed that the profile of the first turn is also a valid full turn
    representation of the last turn.
    """

    def __init__(self, n_turns: int) -> None:
        # This import is here because of sphinx warning
        # `list assignment index out of range [autodoc]`
        from collections import deque

        self._n_wakes_full_turn = n_turns

        self._parent_wakefield: WakeField | None = None
        self._wake_kernel: NumpyArray | CupyArray | None = None
        self._simulation: Simulation | None = None

        self._previous_wakes = deque(maxlen=n_turns)

    def _check_source_ducktypes(self):
        """Check that the sources implement ``get_wake``."""
        for source in self._parent_wakefield.sources:
            source: TimeDomain  # type hint what what we expect
            if not hasattr(source, "get_wake"):
                raise AttributeError(
                    f"The {source=} should implement `TimeDomain.get_wake`."
                )

    def on_wakefield_init_simulation(
        self, simulation: Simulation, parent_wakefield: WakeField
    ) -> None:
        """
        Lateinit method when WakeField is late-initialized.

        Parameters
        ----------
        simulation
            `Simulation` context manager.
        parent_wakefield
            `WakeField` that this solver affiliated to.
        """
        self._parent_wakefield = parent_wakefield
        self._simulation = simulation
        self._assert_profile_length_correct()
        self._check_source_ducktypes()

    def _update_wake_kernel(self) -> None:
        """
        Update the wakefield kernel that is used for convolution with the beam profile.

        Notes
        -----
        Expects the parent wakefield to use a `StaticProfile`.
        """
        # The assumptions below work only with static profiles.
        # This could be rewritten if necessary.
        width = (
            self._parent_wakefield.profile.cut_right
            - self._parent_wakefield.profile.cut_left
        )

        t_max = self._n_wakes_full_turn * width
        total_bins = (
            self._n_wakes_full_turn * self._parent_wakefield.profile.n_bins
        )
        time_axis = backend.linspace(0, t_max, total_bins + 1)

        wake_kernel = None  # This needs to be derived
        for source in self._parent_wakefield.sources:
            source: TimeDomain  # type hint what the we expect
            wake_kernel_tmp = source.get_wake(time_axis)

            if wake_kernel is None:
                wake_kernel = wake_kernel_tmp
            else:
                wake_kernel += wake_kernel_tmp

        self._wake_kernel = wake_kernel

    def _assert_profile_length_correct(self):
        """
        Check that the length of the profile corresponds to one full turn.

        Raises
        ------
        AssertionError
            If the profile length does not correspond to one turn.
        """
        if not isinstance(self._parent_wakefield.profile, StaticProfile):
            warnings.warn(
                f"Expected StaticProfile, but"
                f" got {type(self._parent_wakefield.profile)=}",
                UserWarning,
                stacklevel=2,
            )
        profile = self._parent_wakefield.profile

        # todo check that the time of n_revolutions matches n * length_profile
        t_rev = self._simulation.get_t_rev_init()
        # Checked unconditionally: `get_t_rev_init` casts with `float()` on
        # its only return path, so the `isinstance(t_rev, float)` gate that
        # used to wrap this could never be false -- it only made a mandatory
        # check read as optional. This solver needs the window to equal one
        # turn, so it checks both directions itself; `profile_duration` is
        # the shared spelling of the window length that `check_fits_in_span`
        # also compares, so the two cannot drift apart.
        assert abs(profile.profile_duration - t_rev) < profile.hist_step, (
            f"Expected profile length of {t_rev} s, but got "
            f"{profile.profile_duration} s."
        )

    def calc_induced_voltage(
        self, beam: BeamBaseClass
    ) -> NumpyArray | CupyArray:
        """
        Calculate the induced voltage in this turn based on the last profiles.

        Parameters
        ----------
        beam
            Simulation object of a particle beam.

        Returns
        -------
        induced_voltage
            The induced voltage, in [V].
        """
        if self._wake_kernel is None:
            self._update_wake_kernel()

        _factor = self._hist_y_to_intensity_factor(
            beam=beam, profile=self._parent_wakefield.profile
        )

        # The speed of this function can be improved.
        # But: first correct, then fast!
        # Could use buffered fft convolution for example.

        induced_voltage_this_turn = _factor * backend.fftconvolve(
            self._parent_wakefield.profile.hist_y,
            self._wake_kernel,
            mode="full",
        )
        self._previous_wakes.appendleft(induced_voltage_this_turn)
        bins_per_profile = self._parent_wakefield.profile.n_bins

        def sel_current_profile(i: int) -> slice:
            return slice(
                i * bins_per_profile,  # start
                (i + 1) * bins_per_profile,  # stop
            )

        i = 0
        induced_voltage = self._previous_wakes[i][sel_current_profile(i)]

        for i in range(1, len(self._previous_wakes)):
            induced_voltage += self._previous_wakes[i][sel_current_profile(i)]

        return induced_voltage


class MultiPoleSparseSolve(WakeFieldSolver):
    """
    Solver that uses a vector-fitted pole-residue model to calculate the induced voltage.

    See Also
    --------
    blond.physics.impedances.base.SupportsVectorFittedModel : Interface for wakefield sources that can provide the poles and residues this solver consumes.

    Notes
    -----
    Tracking *any* counter-rotating beam requires every source to define its
    counter-rotating shunt ``R_CR`` (``shunt_impedances_counter_witness``);
    :meth:`calc_induced_voltage` raises otherwise. Unlike
    :class:`MultiPassResonatorSolver`, this fail-fast is eager even for a lone
    counter-rotating beam (whose own wake is in fact ``R_CR``-independent):
    the pole-residue sign array is baked up front, so any sign resolves it and
    is bit-identical for a lone beam.
    """

    def __init__(
        self,
    ) -> None:
        self._poles: NumpyArray | CupyArray | None = None
        self._residues: NumpyArray | CupyArray | None = None
        self._profile: EquidistantMultiProfile | StaticProfile | None = None
        self._parent_wakefield: WakeField | None = None
        self._voltage: NumpyArray | CupyArray | None = None
        self.last_reference_time: float | None = None

        self._charge_per_macroparticle: float | None = None  # in Coulomb

        # counter rotation feature for muon collider
        self._counterrotating_pole_signs: NumpyArray | CupyArray | None = None
        # Whether any contributing source left its counter-rotating shunt
        # (R_CR) unset. Such a source silently defaults its per-pole cross
        # sign to +1; tracking a counter-rotating beam through it would give
        # a silently-wrong cross-beam coupling, so we fail fast instead (see
        # calc_induced_voltage). Set once the sources are finalized.
        self._any_source_missing_shunt_cr: bool = False

    def on_wakefield_init_simulation(
        self, simulation: Simulation, parent_wakefield: WakeField
    ) -> None:
        """
        Lateinit method when WakeField is late-initialized.

        Parameters
        ----------
        simulation
            `Simulation` context manager.
        parent_wakefield
            `WakeField` that this solver affiliated to.

        Raises
        ------
        TypeError
            If the profile is neither an `EquidistantMultiProfile` nor a
            `StaticProfile`.
        """
        profile = parent_wakefield.profile
        if not isinstance(profile, (EquidistantMultiProfile, StaticProfile)):
            raise TypeError(
                "Expected `EquidistantMultiProfile` or `StaticProfile`,"
                f" but got {type(profile)=}."
            )
        self._parent_wakefield = parent_wakefield
        self._profile = profile

    def _finalize_solver(self, beam):
        poles = []
        residues = []
        counter_rotation_pole_flip = []
        assert self._parent_wakefield is not None
        any_source_missing_shunt_cr = False
        for source in self._parent_wakefield.sources:
            vector_source: SupportsVectorFittedModel = source

            poles_, residues_, cr_signs_ = vector_source.get_vectorfit()

            # A source with no counter-rotating shunt (R_CR) reports its cross
            # sign as the +1 default (asymmetric fundamental mode); record it
            # so calc_induced_voltage can refuse a counter-rotating beam
            # rather than apply that silent default. A source that does not
            # participate in the R_CR convention at all is treated the same
            # (its cross sign is likewise undefined for counter-rotation).
            shunt_cr = getattr(
                source, "_shunt_impedances_counter_witness", None
            )
            if shunt_cr is None:
                any_source_missing_shunt_cr = True

            poles.extend(poles_)
            residues.extend(residues_)
            counter_rotation_pole_flip.extend(cr_signs_)

        self._any_source_missing_shunt_cr = any_source_missing_shunt_cr

        self._poles = backend.array(poles, dtype=complex)
        self._residues = backend.array(residues, dtype=complex)
        self._counterrotating_pole_signs = backend.array(
            counter_rotation_pole_flip, dtype=backend.float
        )
        assert len(self._counterrotating_pole_signs) == len(self._poles)
        assert len(self._residues) == len(self._poles)

        profile_hist_x = (
            self._parent_wakefield.profile._continuous_memory_hist_x
            if type(self._parent_wakefield.profile) is EquidistantMultiProfile
            else self._parent_wakefield.profile.hist_x
            # todo unify profile
            #  and sparse profile once the `assert_linspace`
            #  is added
        )
        self._voltage = backend.zeros(
            len(profile_hist_x),
            dtype=backend.float,
        )
        self._states = backend.zeros(len(self._poles) + 1, complex)
        bin_dt = float(profile_hist_x[1] - profile_hist_x[0])
        # Initialise to the LEFT EDGE of the first bin so that t_jump = 0
        # on the first call (C++ now uses edge-based rather than centre-based
        # state semantics; see poles.cpp for details).
        self._states[-1] = profile_hist_x[0] - bin_dt / 2.0

        self._voltage_threaded = backend.zeros(
            (backend.specials.get_max_threads(), len(self._voltage))
        )
        self._update_on_bin = backend.unique(
            self._profile._bucket_index_to_memory_index
            if type(self._profile) is EquidistantMultiProfile
            else backend.array([0], dtype=np.int32)
        )

    def calc_induced_voltage(
        self, beam: BeamBaseClass
    ) -> NumpyArray | CupyArray:
        """
        Calculate the induced voltage in this turn based on the last profiles.

        Parameters
        ----------
        beam
            Simulation object of a particle beam.

        Returns
        -------
        induced_voltage
            The induced voltage, in [V].
        """
        profile_hist_y = (  # TODO: remove when assert linspace is implemented in other locations and api is same for both
            self._profile._continuous_memory_hist_y
            if type(self._profile) is EquidistantMultiProfile
            else self._profile.hist_y
        )
        profile_dts = (
            self._profile._continuous_memory_hist_x
            if type(self._profile) is EquidistantMultiProfile
            else self._profile.hist_x
        )

        if self._poles is None:
            self._finalize_solver(beam=beam)
            assert self._update_on_bin[0] == 0, "First bin must always update."
            assert int(self._update_on_bin[-1]) < len(profile_hist_y) - 1, (
                "The last bin must not update, the kernels read "
                "`profile_dts[update_bin + 1]`."
            )
        else:
            # The last entry of `_states` is not a pole state but the running
            # reference time of the convolution (real part only). Each turn it
            # is shifted back by the time elapsed since the previous call, so
            # the pole decays are computed relative to the current profile.
            passed_time = beam.reference.time - self.last_reference_time
            self._states[-1] -= complex(passed_time)
            assert self._states[-1].real <= profile_dts[0]

        # Direction-signed charge, consistent with MultiPassResonatorSolver:
        # the injected gap current of a counter-rotating beam has the same
        # sign as the co-rotating one; per-pole direction geometry is carried
        # by ``counterrotating_pole_signs`` in the kernel.
        self._charge_per_macroparticle = (
            -(1 * beam.signed_charge_with_direction() * e)
            * beam.intensity
            * self._parent_wakefield.profile.hist_y_to_density_factor
        )

        # Fail fast on a counter-rotating beam whose sources never defined
        # their counter-rotating shunt (R_CR): the per-pole cross sign would
        # silently default to +1 (asymmetric fundamental mode), the
        # sign-OPPOSITE of the symmetric-mode (R_CR = +R) case, giving a
        # silently-wrong cross-beam coupling. This mirrors the RuntimeError
        # MultiPassResonatorSolver raises for the same misconfiguration.
        #
        # Deliberately gated on the CURRENT beam's direction only, so
        # co-rotating runs (the common case) are unaffected. A lone
        # counter-rotating beam's own wake is in fact R_CR-independent (the
        # kernel applies the cross sign at both inject and readout, so it
        # cancels), but the pole-residue solver bakes the sign array up front
        # and cannot cheaply tell that case apart from genuine cross-beam
        # coupling -- so it errs toward failing fast. Setting
        # shunt_impedances_counter_witness to any sign resolves it (and is
        # bit-identical for a lone beam).
        if beam.is_counter_rotating and self._any_source_missing_shunt_cr:
            raise RuntimeError(
                "shunt_impedances_counter_witness (R_CR) needs to be set on "
                "every source before tracking a counter-rotating beam through "
                "MultiPoleSparseSolve. Leaving it unset silently defaults the "
                "counter-rotating cross-coupling sign to +1 (an asymmetric "
                "fundamental mode), which is the sign-opposite of the "
                "symmetric-mode (R_CR = +R) case."
            )

        backend.specials.wake_from_pole_residue(
            profile=profile_hist_y,
            profile_dts=profile_dts,
            poles=self._poles,
            residues=self._residues,
            is_counterrotating_beam=beam.is_counter_rotating,
            counterrotating_pole_signs=self._counterrotating_pole_signs,
            states=self._states,
            voltage=self._voltage,
            voltage_threaded=self._voltage_threaded,
            update_on_bin=self._update_on_bin,
            factor=self._charge_per_macroparticle,
        )
        self.last_reference_time = copy(beam.reference.time)
        return self._voltage
