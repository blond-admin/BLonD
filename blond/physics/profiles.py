# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""Collection of implementations to calculate the beam profile."""

from __future__ import annotations

import dataclasses
import math
import warnings
from abc import abstractmethod
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from blond.acc_math.empiric.empiric import gauss_fit, multi_gauss_fit
from blond.core.backends.backend import backend
from blond.core.base import BeamPhysicsRelevant
from blond.core.helpers import int_from_float_with_warning
from blond.generals.cupy_.no_cupy_import import copy_to_cpu, is_cupy_array

if TYPE_CHECKING:  # pragma: no cover
    from typing import Any

    from cupy.typing import NDArray as CupyArray  # type: ignore
    from numpy.typing import NDArray as NumpyArray

    from blond.core.beam.base import BeamBaseClass
    from blond.core.simulation.simulation import Simulation


def _n_bins_covering(width: float, hist_step: float) -> int:
    """
    Count the bins of `hist_step` needed to cover `width`.

    A whole number of steps must not get an extra bin from float rounding.

    Parameters
    ----------
    width
        Width to cover, in [s].
    hist_step
        Size of a single histogram bin, in [s].

    Returns
    -------
    n_bins
        Number of bins in the histogram.
    """
    n_steps = width / hist_step
    if math.isclose(n_steps, round(n_steps)):
        return round(n_steps)
    return math.ceil(n_steps)


class ProfileBaseClass(BeamPhysicsRelevant):
    """
    Base class to implement calculation of beam profiles.

    Parameters
    ----------
    section_index
        Section index to group elements into sections.
    name
        User given name of the element.

    Attributes
    ----------
    hist_y_to_density_factor
        This factor is used to reproduce the behaviour
        of np.hist(..., density=True).
        Intended use: ``density = hist_y * hist_y_to_density_factor``
    """

    def __init__(
        self, section_index: int = 0, name: str | None = None
    ) -> None:
        super().__init__(
            section_index=section_index,
            name=name,
        )
        self.hist_y_to_density_factor: float | None = None
        #: Latch for the incomplete-capture warning, so that a window
        #: mistake is reported once instead of once per passage. See
        #: :meth:`_warn_if_beam_not_captured`.
        self._beam_capture_warning_emitted: bool = False
        #: Passages seen by that check, which runs on passages 1, 2, 4, 8, ...
        self._n_capture_check_passages: int = 0

        self._beam_spectrum_buffer: dict[int, NumpyArray] = {}

        # Set by `_set_window`, see `ProfileGeometry`.
        self._geometry: ProfileGeometry | None = None

    def _set_window(
        self, cut_left: float, cut_right: float, n_bins: int
    ) -> None:
        """
        Set the histogram window and allocate the according arrays.

        Parameters
        ----------
        cut_left
            Left outer edge of the histogram, in [s].
        cut_right
            Right outer edge of the histogram, in [s].
        n_bins
            Number of bins in the histogram.
        """
        cut_left = float(cut_left)
        cut_right = float(cut_right)
        hist_x, hist_y = ProfileBaseClass.get_arrays(
            cut_left=cut_left, cut_right=cut_right, n_bins=int(n_bins)
        )

        self._geometry = ProfileGeometry(  # frozen to not misalign via updates
            cut_left=cut_left,
            cut_right=cut_right,
            hist_x=hist_x,
            hist_y=hist_y,
        )

    def _bind_arrays(
        self,
        hist_x: NumpyArray | CupyArray,
        hist_y: NumpyArray | CupyArray,
    ) -> None:
        """
        Replace the histogram arrays by others holding the same geometry.

        Intended to bind the profile to externally owned memory, e.g. a
        view into one continuous array.

        Parameters
        ----------
        hist_x
            X-axis of histogram, in [s], equal to the current `hist_x`.
        hist_y
            Y-axis of histogram.
        """
        geometry = self._geometry
        assert hist_y.dtype == geometry.hist_y.dtype
        assert np.allclose(
            copy_to_cpu(hist_x),
            copy_to_cpu(geometry.hist_x),
            rtol=0.0,
            atol=1e-6 * geometry.hist_step,  # in [s], default atol is 1e-8
        ), "`hist_x` must keep the geometry, use `_set_window` to change it"
        self._geometry = dataclasses.replace(
            geometry, hist_x=hist_x, hist_y=hist_y
        )

    def on_init_simulation(self, simulation: Simulation, **kwargs) -> None:
        """
        Lateinit method when `simulation.__init__` is called.

        Parameters
        ----------
        simulation
            `Simulation` context manager.
        **kwargs
            Configure parameters collected by the MRO chain.
        """
        super().on_init_simulation(simulation=simulation, **kwargs)

    def configure_run(
        self,
        *,
        beam: BeamBaseClass,
        n_turns: int,
        **kwargs: dict[str, Any],
    ) -> None:
        """
        Validate histogram arrays at run start.

        Parameters
        ----------
        beam
            The beam being simulated.
        n_turns
            Number of turns for this run.
        **kwargs
            Simulation-extracted values; passed to the next MRO level.
        """
        super().configure_run(beam=beam, n_turns=n_turns, **kwargs)
        assert self._geometry is not None

    def plot(self, **kwargs_plot: dict[str, Any]) -> list[Any]:
        """
        Plot the current histogram.

        Parameters
        ----------
        **kwargs_plot
            Keyword arguments for `matplotlib.pyplot.plot`.

        Returns
        -------
        artists
            The plotting artists.
        """
        from blond.generals.cupy_.no_cupy_import import AllowPlotting

        with AllowPlotting():
            artists = plt.plot(self.hist_x, self.hist_y, **kwargs_plot)
        return artists

    @property  # as readonly attributes
    def hist_x(self) -> NumpyArray | CupyArray:
        """
        Return x-axis of histogram, in [s], i.e. `bin_centers`.

        Returns
        -------
        hist_x
            X-axis of histogram, in [s], i.e. `bin_centers`.
        """
        return self._geometry.hist_x  # type: ignore

    @property  # as readonly attributes
    def hist_y(self) -> NumpyArray | CupyArray:
        """
        Return y-axis of histogram.

        Returns
        -------
        hist_y
            Y-axis of histogram.
        """
        return self._geometry.hist_y  # type: ignore

    @property  # as readonly attributes
    def n_bins(self) -> int:
        """
        Number of bins in the histogram.

        Returns
        -------
        n_bins
            Number of bins in the histogram.
        """
        return self._geometry.n_bins  # type: ignore

    @property  # not cached, `hist_y` is written in place from outside
    def gradient_hist_y(self) -> NumpyArray | CupyArray:
        """
        Derivative of the histogram.

        Returns
        -------
        gradient_hist_y
            Derivative of the histogram.
        """
        geometry = self._geometry
        return backend.gradient(
            geometry.hist_y,  # type: ignore
            geometry.hist_step,  # type: ignore
            edge_order=2,
        )

    @property  # as readonly attributes
    def hist_step(self) -> float:
        """
        Size of a single histogram bin.

        Returns
        -------
        hist_step
            Size of a single histogram bin.
        """
        return self._geometry.hist_step  # type: ignore

    @property  # as readonly attributes
    def cut_left(self) -> float:
        """
        Left outer edge of the histogram.

        Returns
        -------
        cut_left
            Left outer edge of the histogram.
        """
        return self._geometry.cut_left  # type: ignore

    @property  # as readonly attributes
    def cut_right(self) -> float:
        """
        Right outer edge of the histogram.

        Returns
        -------
        cut_right
            Right outer edge of the histogram.
        """
        return self._geometry.cut_right  # type: ignore

    @property  # as readonly attributes
    def bin_edges(self) -> NumpyArray | CupyArray:
        """
        Get the edges from cut_left to cut_right of the histogram.

        Returns
        -------
        bin_edges
            Edges from cut_left to cut_right of the histogram.
        """
        return self._geometry.bin_edges  # type: ignore

    @property
    def profile_duration(self) -> float:
        """
        Total time span covered by the profile window, in [s].

        This is the *outer-edge* span: `cut_left` and `cut_right` lie
        half a bin beyond the first and last bin centre, so it equals
        `n_bins * hist_step` -- exactly one `hist_step` more than the
        first-to-last-centre distance `(len(hist_x) - 1) * hist_step`.
        It is the only spelling of "how long is this profile" used for
        the span check; measuring between bin centres instead would
        understate the window by one bin and move the threshold.

        Returns
        -------
        profile_duration
            Time span between `cut_left` and `cut_right`, in [s].
        """
        return self.cut_right - self.cut_left

    def check_fits_in_span(
        self,
        span: float,
        *,
        span_description: str = "the segment it is mapped onto",
        tolerance: float | None = None,
        consumer: str = "",
    ) -> None:
        """
        Check the profile window is not longer than a given time span.

        The single span guard for every consumer that has to place the
        profile window inside a time span it does not control. In each
        case `span` is the same physical quantity: the interval between
        two consecutive passages of the consuming element -- the section
        transit time for a per-section element, which is the full
        revolution period when the element is passed once per turn.

        A longer window destroys charge, by one of two mechanisms:

        * A consumer that *re-bins* the window onto a fixed grid covering
          `span` (the cavity feedback's coarse grid) folds two parts of
          the beam more than `span` apart onto the same cell, and the
          charge of one silently replaces the other -- reproduced at
          exactly 50 % loss.
        * A consumer that *stores* the profile per passage
          (`MultiPassResonatorSolver`) shifts its past deposits forward
          each time. A window longer than the passage interval overlaps
          the same beam's previous deposit, so over the overlap the same
          charge is summed twice into the induced voltage. Its `span` is
          therefore the interval between two passages of one and the same
          beam, not the gap between consecutive deposits: interleaved
          deposits of two counter-rotating beams carry different charge
          and legitimately overlap, and a first deposit has nothing to
          overlap at all, so that consumer skips the check there.

        Physically a bunch -- or bunch train -- longer than the distance
        to the next RF station cannot be represented there at all, since
        it would be upstream and downstream of the station at the same
        time. Both mechanisms lose charge outright, so both raise.

        Parameters
        ----------
        span
            Time span the profile is mapped onto, in [s]. A span that
            does not exceed `tolerance` -- including zero and any
            epsilon-scale sentinel a caller uses to satisfy a
            strictly-positive clock assertion -- is not judged at all: it
            carries no resolvable passage, and a degenerate or coincident
            clock is a separate failure that its own guard reports.
        span_description
            Human-readable name of `span`, used in the error message.
        tolerance
            Allowed overshoot, in [s]; also the floor below which `span`
            is treated as no passage at all. Defaults to one histogram
            bin (`hist_step`), so a window built to match `span` exactly
            -- e.g. the full-turn profile a multi-turn wake requires --
            is accepted despite floating-point noise. One bin is also the
            exact allowance the *storing* consumer needs, so the same
            default serves both families: `profile_duration` is the
            outer-edge span, one `hist_step` wider than the
            first-to-last-bin-centre extent the stored deposits actually
            carry charge over, so two consecutive deposits separated by
            `span` first coincide in absolute time at
            ``profile_duration == span + hist_step``.
        consumer
            Name of the calling element, quoted in the message so the
            user can tell which consumer is affected.

        Raises
        ------
        ValueError
            If the profile window is longer than `span` + `tolerance`.
        """
        if tolerance is None:
            tolerance = self.hist_step
        if span <= tolerance:
            return
        if self.profile_duration <= span + tolerance:
            return

        consumer_note = f" in {consumer}" if consumer else ""
        raise ValueError(
            f"The profile window{consumer_note} "
            f"({self.profile_duration:.3g} s, cut_left={self.cut_left} s, "
            f"cut_right={self.cut_right} s) is longer than "
            f"{span_description} ({span:.3g} s)."
        )

    def weighted_avg_dt(self) -> float:
        """
        Bunch center of weight, in [s].

        calculates the bunch position by calculating
        the average of `hist_x` (time coordinate)
        weighted by `hist_y` (number of particles).

        Returns
        -------
        weighted_avg_dt
            Bunch center of weight, in [s].
        """
        geometry = self._geometry
        return backend.average(
            geometry.hist_x,  # type: ignore
            weights=geometry.hist_y,  # type: ignore
        )

    def sigma_weighted_avg_dt(self) -> float:
        r"""
        Bunch length (:math:`1 \sigma`), in [s].

        Calculates the :math:`1 \sigma` bunch length by
        determining the std about the weighted average
        calculated as in `weighted_avg_dt`.

        Returns
        -------
        sigma_weighted_avg_dt
            Bunch length (:math:`1 \sigma`), in [s].
        """
        hist_x = self._geometry.hist_x  # type: ignore
        hist_y = self._geometry.hist_y  # type: ignore
        average = backend.average(hist_x, weights=hist_y)
        variance = backend.average(
            backend.square(hist_x - average), weights=hist_y
        )
        return backend.sqrt(variance)

    def singlebunch_gauss_fit(self) -> NumpyArray:
        """
        Perform a gaussian fit on a profile with a single bunches.

        Returns the amplitude, the mean and the standard deviation
        of the fitted gaussian curve the bunch.

        Returns
        -------
        params
            Amplitude, mean and standard deviation the bunch.
        """
        _hist_x = self._geometry.hist_x  # type: ignore
        _hist_y = self._geometry.hist_y  # type: ignore

        if is_cupy_array(_hist_x):
            _hist_x = _hist_x.get()
            _hist_y = _hist_y.get()

        return gauss_fit(_hist_x, _hist_y)

    def multibunch_gauss_fit(self, n_bunches: int) -> NumpyArray:
        """
        Perform a gaussian fit on a profile with multiple bunches.

        Returns the amplitude, the mean and the standard deviation of the fitted
        gaussian curve for each bunch.

        Parameters
        ----------
        n_bunches
            Number of bunches.

        Returns
        -------
        params
            Amplitude, mean and standard deviation for each bunch.
            Shape (n_bunches, 3).
        """
        _hist_x = self._geometry.hist_x  # type: ignore
        _hist_y = self._geometry.hist_y  # type: ignore

        if is_cupy_array(_hist_x):
            _hist_x = _hist_x.get()
            _hist_y = _hist_y.get()

        return multi_gauss_fit(_hist_x, _hist_y, n_bunches)

    def _track(self, beam: BeamBaseClass) -> None:
        """
        Main simulation routine to be called in the mainloop.

        Parameters
        ----------
        beam
            Beam class to interact with this element.
        """
        if beam.is_distributed:
            raise NotImplementedError(
                "Implement histogram on distributed array"
            )
        geometry = self._geometry
        if beam.common_array_size > 0:
            beam._dt.histogram(  # MPI aware histogram calculation
                geometry.n_bins,  # type: ignore
                range=(
                    geometry.cut_left,  # type: ignore
                    geometry.cut_right,  # type: ignore
                ),
                out=geometry.hist_y,  # type: ignore
            )
            # this factor is used to reproduce the behaviour
            # of np.hist(..., density=True)
            self.hist_y_to_density_factor = 1.0 / beam.common_array_size
            self._warn_if_beam_not_captured()
        else:
            geometry.hist_y[:] = 0  # type: ignore
            self.hist_y_to_density_factor = 0.0

    def _warn_if_beam_not_captured(self) -> None:
        """
        Warn once if the window does not hold the whole beam.

        ``beam._dt.histogram`` discards every particle outside
        ``[cut_left, cut_right]`` silently, so a window that is too
        narrow, or a beam that has drifted out of it, leaves the
        histogram carrying less charge than the beam does. Nothing
        downstream can detect that: consumers scale ``hist_y`` by
        ``hist_y_to_density_factor`` and by ``beam.intensity``, both of
        which describe the *whole* beam, so the missing charge shows up
        as a quietly wrong induced voltage rather than as an error.

        The check belongs here because the profile is the only object
        that owns both the window and the histogram. Consumers -- the
        cavity feedback's beam current, the wake solvers -- inherit it by
        using a profile at all, and cannot each forget it.

        Notes
        -----
        The check runs on passages 1, 2, 4, 8, ... of this profile, not on
        every one: it brings the histogram sum to the host, which on a GPU
        backend is a synchronisation, so a beam drifting out of the window
        is reported at most twice as late as its first incomplete passage,
        for ~20 checks in a million passages.

        The warning is latched in ``_beam_capture_warning_emitted``, so
        one bad window costs one message rather than one per passage: a
        per-section element on a multi-section ring is tracked
        ``n_sections`` times per turn, which would otherwise bury the
        report under thousands of identical lines. The latch is per
        instance, so each profile that is affected still reports itself
        once.

        An empty beam does not reach this method. It leaves the density
        factor at ``0.0``, which is a captured fraction of zero by
        arithmetic while saying nothing about the window.
        """
        if self._beam_capture_warning_emitted:
            return
        # Passages 1, 2, 4, 8, ...: the sum below syncs the device, so it
        # must not run on every passage. A beam drifting out is still
        # reported, at most twice as late.
        self._n_capture_check_passages += 1
        passage = self._n_capture_check_passages
        if passage & (passage - 1):
            return
        factor = self.hist_y_to_density_factor
        if factor is None or factor == 0.0:
            return
        captured_fraction = float(backend.sum(self.hist_y)) * factor
        if np.isclose(captured_fraction, 1.0, rtol=0, atol=1e-6):
            return
        self._beam_capture_warning_emitted = True
        warnings.warn(
            f"Only {captured_fraction:.6f} of the beam's macroparticles "
            f"are inside the profile window [{self.cut_left} s, "
            f"{self.cut_right} s] of {self.name or type(self).__name__}. "
            "The charge outside is dropped by the histogram and is "
            "invisible to every consumer of this profile, which will "
            "therefore treat the beam loading incorrectly. Widen the "
            "window, or move the beam inside it. Reported once per "
            "profile.",
            stacklevel=2,
        )

    @staticmethod
    def get_arrays(
        cut_left: float, cut_right: float, n_bins: int
    ) -> tuple[NumpyArray, NumpyArray] | tuple[CupyArray, CupyArray]:
        """
        Helper method to initialize beam profiles.

        Parameters
        ----------
        cut_left
            Left outer edge of the histogram.
        cut_right
            Right outer edge of the histogram.
        n_bins
            Number of bins in the histogram.

        Returns
        -------
        hist_x
            X-axis of histogram, in [s], i.e. `bin_centers`.
        hist_y
            Y-axis of histogram.
        """
        step = (cut_right - cut_left) / n_bins
        offset = step / 2
        hist_x = backend.linspace(
            cut_left + offset, cut_right - offset, n_bins, dtype=backend.float
        )
        hist_y = backend.zeros(n_bins, dtype=backend.float)
        return hist_x, hist_y

    @property  # as readonly attributes
    def cutoff_frequency(self) -> float:
        """
        Cutoff frequency if the profile is fourier transformed, in [Hz].

        Returns
        -------
        cutoff_frequency
            Cutoff frequency if the profile is fourier transformed, in [Hz].
        """
        return 1 / (2 * self._geometry.hist_step)  # type: ignore

    def beam_spectrum(self, n_fft: int | None) -> NumpyArray | CupyArray:
        """
        Calculate fourier transform of the profile.

        Parameters
        ----------
        n_fft
            Number of FFT points.

        Returns
        -------
        spectrum
            Fourier transform of the profile.
        """
        hist_y = self._geometry.hist_y  # type: ignore
        no_array_buffer = n_fft not in self._beam_spectrum_buffer
        if no_array_buffer:
            self._beam_spectrum_buffer[n_fft] = backend.fft.rfft(
                hist_y,
                n_fft,
            )
        # recycle array, but overwrite data (preventing new array allocation)
        elif backend.is_gpu:
            # At the time of writing (2025), out is not a keyword argument
            # of cp.fft.rfft, but might be in future.
            self._beam_spectrum_buffer[n_fft] = backend.fft.rfft(
                hist_y,
                n_fft,
            )
        else:
            backend.fft.rfft(
                hist_y,
                n_fft,
                out=self._beam_spectrum_buffer[n_fft],  # type: ignore
            )

        return self._beam_spectrum_buffer[n_fft]


class StaticProfile(ProfileBaseClass):
    """
    Calculation of beam profile that doesn't change its parameters.

    Parameters
    ----------
    cut_left
        Left outer edge of the histogram, in [s].
    cut_right
        Right outer edge of the histogram, in [s].
    n_bins
        Number of bins in the histogram.
    section_index
        Section index to group elements into sections.
    name
        User given name of the element.
    """

    def __init__(
        self,
        cut_left: float,
        cut_right: float,
        n_bins: int,
        section_index: int = 0,
        name: str | None = None,
    ) -> None:
        super().__init__(
            section_index=section_index,
            name=name,
        )
        self._set_window(cut_left=cut_left, cut_right=cut_right, n_bins=n_bins)

    @staticmethod
    def from_cutoff(
        cut_left: float,
        cut_right: float,
        cutoff_frequency: float,
        **static_profile_kwargs,
    ) -> StaticProfile:
        """
        Initialization method from `cutoff_frequency` in [Hz].

        Parameters
        ----------
        cut_left
            Left outer edge of the histogram.
        cut_right
            Right outer edge of the histogram.
        cutoff_frequency
            Cutoff frequency if the profile is fourier transformed, in [Hz].
        **static_profile_kwargs
            Additional keyword arguments for StaticProfile initialization.

        Returns
        -------
        static_profile
            Profile that doesn't change its parameters.
        """
        dt = 1 / (2 * cutoff_frequency)
        n_bins = _n_bins_covering(cut_right - cut_left, dt)
        return StaticProfile(
            cut_left=cut_left,
            cut_right=cut_right,
            n_bins=n_bins,
            **static_profile_kwargs,
        )

    @staticmethod
    def from_rad(
        cut_left_rad: float,
        cut_right_rad: float,
        n_bins: int,
        t_period: float,
        **static_profile_kwargs,
    ) -> StaticProfile:
        """
        Initialization method in [rad].

        Parameters
        ----------
        cut_left_rad
            Left outer edge of the histogram, in [rad].
        cut_right_rad
            Right outer edge of the histogram, in [rad].
        n_bins
            Number of bins in the histogram.
        t_period
            Period according to radian, in [s].
        **static_profile_kwargs
            Additional keyword arguments for StaticProfile initialization.

        Returns
        -------
        static_profile
            Profile that doesn't change its parameters.
        """
        rad_to_frac = 1 / (2 * np.pi)
        cut_left = cut_left_rad * rad_to_frac * t_period
        cut_right = cut_right_rad * rad_to_frac * t_period
        return StaticProfile(
            cut_left=cut_left,
            cut_right=cut_right,
            n_bins=n_bins,
            **static_profile_kwargs,
        )


class DynamicProfile(ProfileBaseClass):
    """
    Profile that can change its parameters during runtime.

    Parameters
    ----------
    section_index
        Section index to group elements into sections.
    name
        User given name of the element.
    """

    def __init__(
        self, section_index: int = 0, name: str | None = None
    ) -> None:
        super().__init__(
            section_index=section_index,
            name=name,
        )

    def on_run_simulation(
        self,
        simulation: Simulation,
        beam: BeamBaseClass,
        n_turns: int,
        **kwargs: dict[str, Any],
    ) -> None:
        """
        Lateinit method when `simulation.run_simulation` is called.

        Parameters
        ----------
        simulation
            `Simulation` context manager.
        beam
            Simulation `Beam` object.
        n_turns
            Number of turns to simulate.
        **kwargs
            Simulation-extracted kwargs collected by the MRO chain.
        """
        super().on_run_simulation(simulation, beam, n_turns, **kwargs)

    def configure_run(
        self,
        *,
        beam: BeamBaseClass,
        n_turns: int,
        **kwargs: dict[str, Any],
    ) -> None:
        """
        Update histogram limits from the beam at run start.

        Parameters
        ----------
        beam
            The beam being simulated.
        n_turns
            Number of turns for this run.
        **kwargs
            Simulation-extracted values; passed to the next MRO level.
        """
        self.update_attributes(beam=beam)
        # super call after attribute updates, because it also checks
        # whether the attributes are set correctly.
        super().configure_run(beam=beam, n_turns=n_turns, **kwargs)

    @abstractmethod  # pragma: no cover
    def update_attributes(self, beam: BeamBaseClass) -> None:
        """
        Update the histogram limits and according arrays.

        Parameters
        ----------
        beam
            Simulation `Beam` object.
        """
        pass

    def _track(self, beam: BeamBaseClass) -> None:
        """
        Main simulation routine to be called in the mainloop.

        Parameters
        ----------
        beam
            Beam class to interact with this element.
        """
        self.update_attributes(beam=beam)
        super()._track(beam=beam)


class DynamicProfileConstCutoff(DynamicProfile):
    """
    Profile that changes its width, keeping a constant cutoff frequency.

    Parameters
    ----------
    timestep
        Time step, in [s] to keep the cutoff constant.
    section_index
        Section index to group elements into sections.
    name
        User given name of the element.
    """

    def __init__(
        self,
        timestep: float,
        section_index: int = 0,
        name: str | None = None,
    ) -> None:
        super().__init__(
            section_index=section_index,
            name=name,
        )
        self.timestep = timestep

    def update_attributes(self, beam: BeamBaseClass) -> None:
        """
        Update the histogram limits and according arrays.

        Parameters
        ----------
        beam
            Simulation `Beam` object.
        """
        cut_left = beam.dt_min  # TODO caching of attribute access
        cut_right = beam.dt_max  # TODO caching of attribute access
        n_bins = _n_bins_covering(cut_right - cut_left, self.timestep)
        self._set_window(cut_left=cut_left, cut_right=cut_right, n_bins=n_bins)


class DynamicProfileConstNBins(DynamicProfile):
    """
    Profile that changes its width, keeping a constant bin number.

    Parameters
    ----------
    n_bins
        Number of bins in the histogram.
    section_index
        Section index to group elements into sections.
    name
        User given name of the element.
    """

    def __init__(
        self, n_bins: int, section_index: int = 0, name: str | None = None
    ) -> None:
        super().__init__(
            section_index=section_index,
            name=name,
        )
        # fixed, it sizes every window
        self._n_bins = int_from_float_with_warning(
            n_bins, warning_stacklevel=2
        )

    @property  # as readonly attributes
    def n_bins(self) -> int:
        """
        Number of bins in the histogram, known before the first window.

        Returns
        -------
        n_bins
            Number of bins in the histogram.
        """
        return self._n_bins

    def update_attributes(self, beam: BeamBaseClass) -> None:
        """
        Update the histogram limits and according arrays.

        Parameters
        ----------
        beam
            Simulation `Beam` object.
        """
        cut_left = beam.dt_min  # TODO caching of attribute access
        cut_right = beam.dt_max  # TODO caching of attribute access
        self._set_window(
            cut_left=cut_left, cut_right=cut_right, n_bins=self.n_bins
        )


# Defined last: Sphinx documents `hist_y_to_density_factor` twice when a
# class with annotated fields precedes `ProfileBaseClass`.
@dataclasses.dataclass(frozen=True, eq=False)
class ProfileGeometry:
    """
    Histogram window of a profile and the arrays sized by it.

    Frozen, so the fields can't disagree: a profile changes its geometry
    only by replacing it as a whole, via `ProfileBaseClass._set_window`
    (new window) or `ProfileBaseClass._bind_arrays` (same window, other
    memory). Don't construct it elsewhere, `_set_window` builds `hist_x`
    from the edges. The edges are stored, not re-derived from `hist_x`,
    which would round them and drop the edge particles.

    The values of `hist_y` change every turn, in place.
    """

    #: Left outer edge of the histogram, in [s].
    cut_left: float
    #: Right outer edge of the histogram, in [s].
    cut_right: float
    #: X-axis of histogram, in [s], i.e. `bin_centers`.
    hist_x: NumpyArray | CupyArray
    #: Y-axis of histogram.
    hist_y: NumpyArray | CupyArray

    def __post_init__(self) -> None:
        """Validate the geometry, stripped by `python -O`."""
        assert self.cut_left < self.cut_right, (
            f"{self.cut_left=} must be left of {self.cut_right=}"
        )
        assert len(self.hist_x.shape) == 1
        assert self.hist_x.shape == self.hist_y.shape
        # reads two values of `hist_x`, i.e. two device->host syncs on GPU
        assert self._hist_x_matches_edges(), (
            "`hist_x` must be the bin centers between the edges"
        )

    def _hist_x_matches_edges(self) -> bool:
        """
        Check that the outer entries of `hist_x` are the outer centers.

        Returns
        -------
        matches
            Whether `hist_x` starts and ends half a bin inside the edges.
        """
        hist_step = self.hist_step
        tolerance = 1e-6 * hist_step  # of a bin, independent of the offset
        return math.isclose(
            float(self.hist_x[0]),
            self.cut_left + hist_step / 2,
            rel_tol=0.0,
            abs_tol=tolerance,
        ) and math.isclose(
            float(self.hist_x[-1]),
            self.cut_right - hist_step / 2,
            rel_tol=0.0,
            abs_tol=tolerance,
        )

    @property
    def n_bins(self) -> int:
        """
        Number of bins in the histogram.

        Returns
        -------
        n_bins
            Number of bins in the histogram.
        """
        return len(self.hist_y)

    @property
    def hist_step(self) -> float:
        """
        Size of a single histogram bin, in [s].

        Returns
        -------
        hist_step
            Size of a single histogram bin, in [s].
        """
        return (self.cut_right - self.cut_left) / self.n_bins

    @property
    def bin_edges(self) -> NumpyArray | CupyArray:
        """
        Get the edges from `cut_left` to `cut_right`, in [s].

        Returns
        -------
        bin_edges
            Edges from `cut_left` to `cut_right` of the histogram, in [s].
        """
        return backend.linspace(
            self.cut_left,
            self.cut_right,
            self.n_bins + 1,
            dtype=backend.float,
        )
