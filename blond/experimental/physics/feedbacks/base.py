# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

from blond.core.base import BeamPhysicsRelevant
from blond.core.ordering import requires
from blond.generals.late_init import InitialisedInternally, SetBy, is_filled

# Shared with the `blond.physics` feedbacks this module duplicates.
from blond.physics.feedbacks.base import _BY_ATTACH

if TYPE_CHECKING:  # pragma: no cover
    from blond.core.beam.base import BeamBaseClass
    from blond.core.simulation.simulation import Simulation
    from blond.physics.profiles import ProfileBaseClass
    from blond.physics.rf_station import (
        MultiHarmonicRFStation,
        RFStationBaseClass,
        SingleHarmonicRFStation,
    )


class FeedbackBaseClass(BeamPhysicsRelevant):
    def __init__(
        self,
        section_index: int = 0,
        name: str | None = None,
    ):
        super().__init__(section_index=section_index, name=name)


class LocalFeedback(FeedbackBaseClass):
    _parent_rf_station: InitialisedInternally[
        SingleHarmonicRFStation | MultiHarmonicRFStation
    ] = InitialisedInternally(_BY_ATTACH)

    def __init__(
        self,
        profile: ProfileBaseClass,
        section_index: int = 0,
        name: str | None = None,
    ):
        super().__init__(
            section_index=section_index,
            name=name,
        )
        self.profile = profile

    def set_parent_rf_station(self, rf_station: RFStationBaseClass):
        assert not is_filled(lambda: self._parent_rf_station), (
            "This feedback has already one owner!"
        )
        self._parent_rf_station = rf_station

    @abstractmethod  # pragma: no cover
    def _track(self, beam: BeamBaseClass) -> None:
        """
        Main simulation routine to be called in the mainloop

        Parameters
        ----------
        beam
            Beam class to interact with this element
        """
        pass


RFFeedback = LocalFeedback  # just an alias name


class GlobalFeedback(FeedbackBaseClass):
    """
    Baseclass for implementation of global feedback elements.

    Attributes
    ----------
    cavities
        All RF stations of the ring the feedback acts on, collected
        when the `Simulation` is initialised.
    """

    cavities: InitialisedInternally[list[RFStationBaseClass]] = (
        InitialisedInternally(SetBy.SIMULATION)
    )

    def __init__(
        self,
        profile: ProfileBaseClass,
        section_index: int = 0,
        name: str | None = None,
    ):
        super().__init__(
            section_index=section_index,
            name=name,
        )
        self.profile = profile

    # Use `requires` to automatically sort execution order of
    # `element.on_init_simulation` for all elements
    @requires(["SingleHarmonicRFStation", "MultiHarmonicRFStation"])
    def on_init_simulation(self, simulation: Simulation, **kwargs) -> None:
        """
        Lateinit method when `simulation.__init__` is called

        simulation
            `Simulation` context manager
        **kwargs
            Configure parameters collected by the MRO chain.
        """
        super().on_init_simulation(
            simulation,
            cavities=simulation.ring.elements.get_elements(
                SingleHarmonicRFStation, recursive=False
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


BeamFeedback = GlobalFeedback  # just an alias name


class GroupedFeedback(FeedbackBaseClass):
    def __init__(
        self,
        profile: ProfileBaseClass,
        cavities: list[SingleHarmonicRFStation | MultiHarmonicRFStation],
        section_index: int = 0,
        name: str | None = None,
    ):
        super().__init__(
            section_index=section_index,
            name=name,
        )
        self.profile = profile
        self.cavities = cavities
