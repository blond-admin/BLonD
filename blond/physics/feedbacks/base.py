# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""
Collection of implementations to model longitudinal feedbacks.

Notes
-----
Authors:
Birk Karlsen Baeck
Simon Lauber
Helga Timko
Leonard Thiele
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from blond.core.base import BeamPhysicsRelevant
from blond.core.ordering import requires

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable

    from numpy.typing import NDArray as NumpyArray

    from blond.core.beam.base import BeamBaseClass
    from blond.core.simulation.simulation import Simulation
    from blond.physics.profiles import ProfileBaseClass
    from blond.physics.rf_station import (
        MultiHarmonicRFStation,
        RFStationBaseClass,
        SingleHarmonicRFStation,
    )

T = TypeVar("T")


class FeedbackBaseClass(BeamPhysicsRelevant):
    """
    Baseclass for implementation of feedback elements.

    Parameters
    ----------
    section_index
        Section index of the feedback.
    name
        Name of the feedback.
    **kwargs
        Additional keyword arguments for method
        resolution order of inheriting elements.
    """

    def __init__(
        self,
        section_index: int = 0,
        name: str | None = None,
        **kwargs,
    ):
        super().__init__(section_index=section_index, name=name, **kwargs)


class LocalFeedback(FeedbackBaseClass):
    """
    Baseclass for implementation of local feedback elements.

    This will be attached to a specific multi- or single-harmonic
    cavity, which will act on the beam.

    Parameters
    ----------
    profile
        Profile the feedback should act on.
    name
        Name of the feedback.
    """

    def __init__(
        self,
        profile: ProfileBaseClass,
        name: str | None = None,
    ):
        super().__init__(
            name=name,
        )
        self._parent_rf_station: (
            SingleHarmonicRFStation | MultiHarmonicRFStation | None
        ) = None

        self.relative_voltage_correction: NumpyArray | None = None
        """Relative correction to the setpoint voltage stemming from the feedback, has to be defined on the profile time grid."""
        self.phase_correction: NumpyArray | None = None
        """Correction to the rf phase, has to be defined on the profile time grid."""

        self.profile = profile

    @property
    def parent_rf_station(
        self,
    ) -> MultiHarmonicRFStation | SingleHarmonicRFStation | None:
        """
        The RF station this feedback is installed on.

        Returns
        -------
        parent_rf_station
            The owning station, or ``None`` before
            :meth:`set_parent_rf_station` has run.
        """
        return self._parent_rf_station

    def set_parent_rf_station(
        self, rf_station: MultiHarmonicRFStation | SingleHarmonicRFStation
    ) -> None:
        """
        Set the parent RF station on initialization of the rf_station.

        Parameters
        ----------
        rf_station
            Cavity to be the parent rf station.

        Raises
        ------
        NotImplementedError
            If `rf_station` is a ``MultiHarmonicRFStation`` and this
            feedback carries a phase loop (a
            :class:`~blond.physics.feedbacks.station_phase_loop.StationPhaseLoop`).
            The station has one scalar ``phi_rf_loop``; a feedback tracked
            after another one would move it once the earlier feedback
            has already formed its corrections in the old frame.
        ValueError
            If `rf_station` is not an RF station.
        """
        from blond.physics.rf_station import (  # no cyclic import
            MultiHarmonicRFStation,
            SingleHarmonicRFStation,
        )

        assert self._parent_rf_station is None, (
            "This feedback has already one owner!"
        )
        if not isinstance(
            rf_station, SingleHarmonicRFStation | MultiHarmonicRFStation
        ):
            raise ValueError(
                f"Local feedbacks can only be initialized with SingleHarmonicRFStation "
                f"or MultiHarmonicRFStation but not {type(rf_station)}"
            )
        if (
            isinstance(rf_station, MultiHarmonicRFStation)
            and getattr(self, "phase_loop", None) is not None
        ):
            raise NotImplementedError(
                f"{self} carries a phase loop and cannot be attached to "
                "a MultiHarmonicRFStation: the station has one scalar "
                "phi_rf_loop, so the feedbacks of the harmonics tracked "
                "before the loop's own would be reconstructed in the "
                "wrong frame. Use a SingleHarmonicRFStation, or remove "
                "the phase loop."
            )
        self._parent_rf_station = rf_station
        self._section_index = self._parent_rf_station.section_index

    @abstractmethod  # pragma: no cover
    def _track(self, beam: BeamBaseClass) -> None:
        """
        Main simulation routine to be called in the mainloop.

        Parameters
        ----------
        beam
            Beam class to interact with this element.
        """
        pass


class GlobalFeedback(FeedbackBaseClass):
    """
    Baseclass for implementation of global feedback elements.

    Parameters
    ----------
    profile
        Profile on which the feedback should work, needs to be tracked before.
    section_index
        Section index of the feedback.
    name
        Name of the feedback.
    **kwargs
        Additional keyword arguments for method
        resolution order of inheriting elements.
    """

    def __init__(
        self,
        profile: ProfileBaseClass,
        section_index: int = 0,
        name: str | None = None,
        **kwargs,
    ):
        super().__init__(
            section_index=section_index,
            name=name,
            **kwargs,
        )
        self.profile = profile
        self.cavities: list[RFStationBaseClass] | None = None

    # Use `requires` to automatically sort execution order of
    # `element.on_init_simulation` for all elements
    @requires(["RFStationBaseClass"])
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
        from blond.physics.rf_station import RFStationBaseClass

        super().on_init_simulation(
            simulation,
            cavities=simulation.ring.elements.get_elements(
                RFStationBaseClass, recursive=False
            ),
            **kwargs,
        )

    def configure(
        self,
        *,
        cavities: list[SingleHarmonicRFStation | MultiHarmonicRFStation],
        **kwargs,
    ) -> None:
        """
        Store the RF station list.

        Parameters
        ----------
        cavities
            List of RF stations in the ring section.
        **kwargs
            Passed to the next level in the MRO chain.
        """
        super().configure(**kwargs)
        self.cavities = cavities

    def get_from_all_rf_stations(
        self,
        accessor: Callable[[RFStationBaseClass], T],
        rf_station_list: list[RFStationBaseClass] | None = None,
    ) -> NumpyArray:
        """
        Call `accessor` on all rf station instances.

        This method calls a certain attribute or method from all
        RF station instances associated with this beam feedback instance.

        Parameters
        ----------
        accessor
            A callable that takes an RF station instance and returns the
            desired value, e.g. `lambda rf: rf.get_main_harmonic_cavity_feedback()`
            or `lambda rf: rf.some_attribute`.
        rf_station_list
            List of rf station objects. If no list is passed, then the list of rf stations
            associated with the global feedback instance will be used.

        Returns
        -------
        output_per_station
            Array containing the output of the method or attribute from
            each rf station.
        """
        cavity_list = (
            self.cavities if rf_station_list is None else rf_station_list
        )
        return np.array([accessor(obj) for obj in cavity_list])
