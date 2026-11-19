# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""
Base class for the implementation of buffers for local rf feedback systems.

Notes
-----
Authors:
Birk Emil Karlsen-Baeck
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from numpy.typing import NDArray as NumpyArray


class TwoTurnArray:
    """
    Wrapper for a NumPy Array of dimension (2, N) array representing [previous turn, current turn].

    The class is intended to be used with local feedback systems.
    Indices live on a single two-turn axis running from ``-n_samples`` to
    ``n_samples - 1``: non-negative indices read from the current turn,
    negative indices reach back into the previous turn, as if the current
    turn were preceded by the previous one. Unlike NumPy, negative indices
    therefore do *not* wrap around to the end of the current turn.

    Slices follow the same axis and only support a step of 1. For example,
    with ``n_samples = 4``, ``array[-2:2]`` returns the last two samples of
    the previous turn followed by the first two of the current turn, and
    ``array[0:-1]`` is empty because its stop lies before its start.
    Slices within a single turn return a view; slices crossing the turn
    boundary return a copy. Writing is only allowed into the current turn.

    Parameters
    ----------
    n_samples
        Number of samples per turn.
    dtype
        The data-type stored in the array.
    """

    __slots__ = ("_data",)

    def __init__(self, n_samples: int, dtype=np.float64):
        self._data = np.zeros((2, n_samples), dtype=dtype)

    @property
    def n_samples(self) -> int:
        """
        Number of samples per turn.

        Returns
        -------
        n_samples
            Number of samples of each turn.
        """
        return self._data.shape[1]

    @property
    def prev(self) -> NumpyArray:
        """
        The array of the previous turn.

        Returns
        -------
        prev
            The array of values from the previous turn.
        """
        return self._data[0]

    @prev.setter
    def prev(self, array: NumpyArray):
        """
        Set the values of the previous-turn array.

        Parameters
        ----------
        array
            Array of values to set the previous-turn array with.
        """
        self._data[0] = array

    @property
    def curr(self) -> NumpyArray:
        """
        The array of the current turn.

        Returns
        -------
        prev
            The array of values from the current turn.
        """
        return self._data[1]

    @curr.setter
    def curr(self, array: NumpyArray):
        """
        Set the values of the current-turn array.

        Parameters
        ----------
        array
            Array of values to set the current-turn array with.
        """
        self._data[1] = array

    def shift(self) -> None:
        """Shift the current turn into the previous."""
        self._data[0] = self._data[1]

    @property
    def full(self) -> NumpyArray:
        """
        Flat array spanning the previous and current turn.

        Returns
        -------
        full
            Array spanning the previous and current turn.
        """
        return np.concatenate(self._data)

    def __getitem__(self, key: int | np.integer | slice):
        """
        Get elements from the current turn.

        Negative values for the key correspond to values
        indices in the previous turn.

        Parameters
        ----------
        key
            The key for obtaining the values on the array.

        Returns
        -------
        values
            The values corresponding to the key.
        """
        n = self.n_samples
        if isinstance(key, (int, np.integer)):
            if key >= 0:
                return self.curr[key]
            idx = n + key
            if idx < 0:
                raise IndexError(
                    f"index {key} reaches back further than one turn of history"
                )
            return self.prev[idx]

        if isinstance(key, slice):
            start, stop = self._normalize_slice(key)
            if stop <= start:
                return self.curr[:0]
            if start >= 0:
                return self.curr[start:stop]
            if stop <= 0:
                return self.prev[n + start : n + stop]
            # boundary-crossing slice: only concatenate the region needed
            return np.concatenate((self.prev[n + start :], self.curr[:stop]))

        raise TypeError(f"unsupported index type: {type(key)}")

    def _normalize_slice(self, key: slice) -> tuple[int, int]:
        """
        Resolve and validate a slice on the two-turn index axis.

        Parameters
        ----------
        key
            The slice to resolve. Only a step of 1 is supported.

        Returns
        -------
        start
            First index of the slice, in [-n_samples, n_samples].
        stop
            Index one past the end of the slice, in [-n_samples, n_samples].

        Raises
        ------
        IndexError
            If the slice has a step other than 1, or if it reaches back
            further than one turn or past the end of the current turn.
        """
        n = self.n_samples
        if key.step not in (None, 1):
            raise IndexError(
                f"TwoTurnArray only supports slices with step 1, not "
                f"{key.step}"
            )
        start = 0 if key.start is None else key.start
        stop = n if key.stop is None else key.stop
        if not (-n <= start <= n and -n <= stop <= n):
            raise IndexError(
                f"slice {start}:{stop} is outside the two-turn range "
                f"[{-n}, {n}]"
            )
        return start, stop

    def get_window(self, ind: int, n_taps: int) -> NumpyArray:
        """
        Get the samples relevant for a FIR filter.

        Parameters
        ----------
        ind
            The last index of to apply the filter from.
        n_taps
            The number of taps of the FIR filter.

        Returns
        -------
        result
            Array of values from ind - n_taps + 1 up to ind.
        """
        lo = ind - n_taps + 1
        if lo >= 0:
            return self.curr[lo : ind + 1]
        return np.concatenate((self.prev[lo:], self.curr[: ind + 1]))

    def __setitem__(self, key, value) -> None:
        """
        Set elements in the two-turn array.

        Parameters
        ----------
        key
            The key of the elements you want to change. Only indices in
            the current turn (non-negative) can be written.
        value
            The new values of the elements corresponding to the key.

        Raises
        ------
        IndexError
            If the key refers to the previous turn.
        """
        if isinstance(key, (int, np.integer)) and key < 0:
            raise IndexError("cannot write into previous-turn history")
        if isinstance(key, slice) and (
            (key.start is not None and key.start < 0)
            or (key.stop is not None and key.stop < 0)
        ):
            raise IndexError("cannot write into previous-turn history")
        self.curr[key] = value

    def __len__(self) -> int:
        """
        The length of the turns.

        Returns
        -------
        n_samples
            The length of each turn in number of samples.
        """
        return self.n_samples

    def __repr__(self) -> str:
        """
        Printable representation of the TwoTurnArray.

        Returns
        -------
        info_string
            String showing previous and current turn elements.
        """
        return f"TwoTurnArray(prev={self.prev!r}, curr={self.curr!r})"


@dataclass
class BufferBase(ABC):
    """
    Base class for the buffer container used for the LocalFeedbacks.

    This class is intended to be used to store the buffers of a certain
    time-resolution inside the local feedbacks.

    Attributes
    ----------
    v_setpoint
        The setpoint voltage [V] buffer of the feedback system.
    v_ant
        Buffer containing the RF voltage measured by the antenna [V].
    i_beam
        Buffer containing the RF component of the beam current [A].
    i_gen
        Buffer containing the forward current [A] of the generator.
    """

    # Base parameters
    samples_per_turn: int

    # Base buffers needed for any CavityFeedback class
    v_setpoint: NumpyArray | TwoTurnArray = field(init=False)
    v_ant: NumpyArray | TwoTurnArray = field(init=False)
    i_beam: NumpyArray | TwoTurnArray = field(init=False)
    i_gen: NumpyArray | TwoTurnArray = field(init=False)

    def __post_init__(self):
        """Initialize the buffers."""
        self.v_setpoint = self._make_array(dtype=complex)
        self.v_ant = self._make_array(dtype=complex)
        self.i_beam = self._make_array(dtype=complex)
        self.i_gen = self._make_array(dtype=complex)

    @abstractmethod  # pragma: no cover
    def _make_array(self, dtype) -> NumpyArray | TwoTurnArray:
        """
        Return the array for a buffer with a certain data-type.

        Parameters
        ----------
        dtype
            The data-type the buffer should store.
        """
        raise NotImplementedError

    def shift(self):
        """Roll every two-turn array: curr -> prev, ready for a new curr."""
        for f in dataclasses.fields(self):
            val = getattr(self, f.name)
            if isinstance(val, TwoTurnArray):
                val.shift()


@dataclass
class OneTurnBufferBase(BufferBase):
    """
    Base class for buffers spanning a single turn used for the LocalFeedbacks.

    This class is intended to be used to store the buffers of a certain
    time-resolution inside the local feedbacks.

    Attributes
    ----------
    v_setpoint
        The setpoint voltage [V] buffer of the feedback system.
    v_ant
        Buffer containing the RF voltage measured by the antenna [V].
    i_beam
        Buffer containing the RF component of the beam current [A].
    i_gen
        Buffer containing the forward current [A] of the generator.
    """

    def _make_array(self, dtype) -> NumpyArray:
        """
        Return the array for a buffer with a certain data-type.

        Parameters
        ----------
        dtype
            The data-type the buffer should store.

        Returns
        -------
        array
            An array object initialized with the correct number of samples
            and data type.

        Notes
        -----
        These arrays will span a single turn only.
        """
        return np.zeros(self.samples_per_turn, dtype=dtype)


@dataclass
class TwoTurnBufferBase(BufferBase):
    """
    Base class for buffers spanning two turns used for the LocalFeedbacks.

    This class is intended to be used to store the buffers of a certain
    time-resolution inside the local feedbacks.

    Attributes
    ----------
    v_setpoint
        The setpoint voltage [V] buffer of the feedback system.
    v_ant
        Buffer containing the RF voltage measured by the antenna [V].
    i_beam
        Buffer containing the RF component of the beam current [A].
    i_gen
        Buffer containing the forward current [A] of the generator.
    """

    def _make_array(self, dtype) -> TwoTurnArray:
        """
        Return the array for a buffer with a certain data-type.

        Parameters
        ----------
        dtype
            The data-type the buffer should store.

        Returns
        -------
        array
            An array object initialized with the correct number of samples
            and data type.

        Notes
        -----
        These arrays will span two turns.
        """
        return TwoTurnArray(self.samples_per_turn, dtype=dtype)
