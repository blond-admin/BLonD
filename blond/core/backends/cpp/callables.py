# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""Holds `CppSpecials` and helper functions."""

from __future__ import annotations

import ctypes as ct
import inspect
import os
import sys
import warnings
import weakref
from typing import TYPE_CHECKING

import numpy as np

from blond.core.backends.backend import INDEX_DTYPE, Specials, backend
from blond.core.backends.cpp.compile import add_dll_directory_once
from blond.core.backends.cpp.compiled_dir_handler import (
    build_options_valid,
    cpp_compiled_dir,
    load_build_options,
)
from blond.core.backends.flags import BeamFlags
from blond.generals.compiled_cache import mark_used

if TYPE_CHECKING:  # pragma: no cover
    from ctypes import CDLL

    from numpy.typing import NDArray as NumpyArray

# Upper bound on the number of cached array-pointer entries; the cache is
# cleared wholesale once it grows past this to keep memory bounded.
_PTR_CACHE_MAX_SIZE = 4096

# ctypes twin of `INDEX_DTYPE`, matching `index_t` in `blond_common.h`.
c_index_t = np.ctypeslib.as_ctypes_type(INDEX_DTYPE)


def check_index_abi(library: CDLL) -> None:
    """
    Assert the compiled ``index_t`` matches Python's ``INDEX_DTYPE``.

    ``blond_common.h`` and
    :data:`~blond.core.backends.backend.INDEX_DTYPE` declare the
    macro-particle index type independently of one another, and ctypes
    validates nothing about the widths it passes. A mismatch therefore
    does not raise: the kernel reads or writes adjacent memory and the
    damage surfaces later as corrupted particle data. Comparing both
    declarations once, when the library is loaded, turns that into a loud
    failure at a point where the cause is still obvious.

    Parameters
    ----------
    library
        The freshly loaded ``libblond``, with its ``restype`` already set.

    Raises
    ------
    RuntimeError
        If the library predates the ABI exports, which means it was built
        before the 64-bit index change and cannot be checked at all.
    AssertionError
        If the width or the signedness of the two declarations disagree.
    """
    try:
        cpp_size = int(library.blond_index_t_size())
        cpp_is_signed = bool(library.blond_index_t_is_signed())
    except AttributeError as exc:  # pragma: no cover - stale library
        raise RuntimeError(
            "libblond exports no blond_index_t_size/blond_index_t_is_signed,"
            " so its index_t ABI cannot be verified against INDEX_DTYPE."
            " The library predates the 64-bit index change; rebuild it with"
            " `blond-compile-cpp`."
        ) from exc

    python_dtype = np.dtype(INDEX_DTYPE)
    assert cpp_size == python_dtype.itemsize == ct.sizeof(c_index_t), (
        f"index_t ABI mismatch: libblond was compiled with a {cpp_size}-byte"
        f" index_t, but Python passes {python_dtype.itemsize}-byte"
        f" {python_dtype.name} (ctypes {ct.sizeof(c_index_t)} bytes)."
        " Rebuild the C++ backend with `blond-compile-cpp` after changing"
        " INDEX_DTYPE in blond/core/backends/backend.py."
    )
    assert cpp_is_signed == (python_dtype.kind == "i"), (
        "index_t ABI mismatch: libblond's index_t is"
        f" {'signed' if cpp_is_signed else 'unsigned'} but INDEX_DTYPE is"
        f" {python_dtype.name}. Width alone is not enough -- the two must"
        " also agree in signedness, or negative sentinels and loop counters"
        " are reinterpreted."
    )


# Largest length a C ``int`` can hold; see `_get_len`.
_C_INT_MAX = 2 ** (8 * ct.sizeof(ct.c_int) - 1) - 1


def _get_len(x: NumpyArray) -> ct.c_int:
    """
    Return the length of ``x`` as a ``c_int``.

    Only for short arrays (bins, harmonics, poles); arrays that scale
    with the number of macroparticles use ``_get_beam_len``.

    ctypes does no overflow checking, so a too long array would silently
    wrap to a negative count. Uses ``assert`` on purpose so ``python -O``
    strips the check.

    Parameters
    ----------
    x
        Array whose length is passed to the C++ kernel.

    Returns
    -------
    ct.c_int
        ``len(x)`` wrapped as a ctypes ``c_int``.
    """
    len_ = len(x)
    assert len_ <= _C_INT_MAX, (
        f"Array length {len_} overflows the C int (max {_C_INT_MAX}) this"
        " kernel argument is declared as. Particle counts must be passed"
        " with `_get_beam_len` (index_t) instead."
    )
    return ct.c_int(len_)


def c_real(
    scalar: float, floattype: type[np.float64]
) -> ct.c_float | ct.c_double:
    """Convert input to default precision."""
    if floattype == np.float32:
        raise TypeError("32-bit float and 64-bit complex have been removed.")
    elif floattype == np.float64:
        return ct.c_double(scalar)
    else:
        raise ValueError(floattype)


def c_real_t(
    floattype: type[np.float64],
) -> type[ct.c_float | ct.c_double]:
    """Get default precision."""
    if floattype == np.float32:
        raise TypeError("32-bit float and 64-bit complex have been removed.")
    elif floattype == np.float64:
        return ct.c_double
    else:
        raise ValueError(floattype)


def _resolve_cpp_basepath(folder: str) -> str:
    """
    Resolve the ``compiled/<hash>`` directory to load the backend from.

    Prefers the directory built for the last compile's saved options, if
    those are still usable and the directory exists.  Otherwise, falls
    back to the default-options directory with a warning.

    Parameters
    ----------
    folder
        The backend source folder (the directory of this module).

    Returns
    -------
    basepath
        The ``compiled/<hash>`` directory to load ``libblond_*`` from.
    """
    # TODO: decide whether a corrupt/invalid file should
    # automatically recompile or raise an exception.
    build_options = load_build_options(folder)

    valid = False
    if build_options is not None:
        # Use kwargs of cpp_compiled_dir (minus "folder") to check
        # cache validity
        expected_keys = [
            name
            for name in inspect.signature(cpp_compiled_dir).parameters
            if name != "folder"
        ]
        valid = build_options_valid(build_options, expected_keys)

    if valid:
        # The last compile's options are still usable on this machine:
        # rendezvous with the directory built for them.
        basepath = cpp_compiled_dir(folder, **build_options)

        if not os.path.isdir(basepath):
            warnings.warn(
                "The directory for the previously compiled C++ backend "
                f"(built with options: {build_options}) is missing; "
                "falling back to the default build options.",
                UserWarning,
                stacklevel=2,
            )
            basepath = cpp_compiled_dir(folder)

    else:
        if build_options is not None:
            warnings.warn(
                "Saved C++ build options are missing expected fields, or "
                "reference a compiler/library path that is no longer "
                "available on this machine; falling back to the default "
                "build options.",
                UserWarning,
                stacklevel=2,
            )
        basepath = cpp_compiled_dir(folder)

    return basepath


def _get_platform() -> str:
    """
    Identify the running OS family for library-loading purposes.

    Returns
    -------
    platform
        ``"posix"`` or ``"win"``.

    Raises
    ------
    ValueError
        If neither ``posix`` nor ``win`` is detected.
    """
    if "posix" in os.name:
        platform = "posix"
    elif "win" in sys.platform:
        platform = "win"
    else:
        raise ValueError(f"Supporting 'win' and 'posix', not {sys.platform}.")
    return platform


def _make_libblond_path(folder: str, path_suffix: str) -> tuple[str, str]:
    """
    Build the default (non-``LIBBLOND``-override) path to the compiled lib.

    Parameters
    ----------
    folder
        The backend source folder (the directory of this module).
    path_suffix
        ``f"{precision}{parallel_suffix}"``, e.g. ``"double"``.

    Returns
    -------
    basepath
        The ``compiled/<hash>`` directory the library was resolved to.
    libblond_path
        Full path to the ``libblond_*`` shared library/DLL.
    """
    basepath = _resolve_cpp_basepath(folder)
    platform = _get_platform()
    if platform == "posix":
        libblond_path = os.path.join(basepath, f"libblond_{path_suffix}.so")
    elif platform == "win":
        libblond_path = os.path.join(basepath, f"libblond_{path_suffix}.dll")

    return basepath, libblond_path


def _get_libblond(libblond_path: str) -> CDLL:
    """
    Load the compiled library at ``libblond_path`` via ``ctypes``.

    Parameters
    ----------
    libblond_path
        Path to the ``libblond_*`` shared library/DLL to load.

    Returns
    -------
    libblond
        The loaded ``ctypes.CDLL`` handle.
    """
    platform = _get_platform()
    if platform == "posix":
        _LIBBLOND = ct.CDLL(str(libblond_path))
    elif platform == "win":
        if hasattr(os, "add_dll_directory"):
            # Cached: repeated backend loads must not keep appending
            # to the DLL search path (see add_dll_directory_once).
            add_dll_directory_once(os.path.dirname(libblond_path))
            _LIBBLOND = ct.CDLL(str(libblond_path), winmode=0)
        else:
            _LIBBLOND = ct.CDLL(str(libblond_path))

    return _LIBBLOND


def reload_cpp_backend(  # NOQA: PLR0915
    floattype: type[np.float64], parallel: bool = True
) -> type[Specials]:
    """
    Load and link the according C++ backend.

    Parameters
    ----------
    floattype
        Float type to compile the backend for.
        32 or 64 bit.
    parallel
        If True, loads the parallel OMP computing backend.

    Returns
    -------
    CppSpecials
        The `CppSpecials` class.

    """
    parallel_suffix = "" if parallel else "_noOMP"
    precision = "double"

    # Validate up front; only ``double``/float64 is supported. These raise
    # TypeError, which is unrelated to the load failures handled below.
    if floattype == np.float32:
        raise TypeError("32-bit float and 64-bit complex have been removed.")
    elif floattype != np.float64:
        raise TypeError(floattype)
    elif precision != "double":
        raise TypeError(
            "Only double precision (64 Bit) callables are "
            f"available, requested precision is {precision}"
        )

    # Resolved once, up front, so a failed load doesn't need to leak state
    # out of an exception -- `load_libblond` below only reads these.
    folder = os.path.dirname(os.path.abspath(__file__))
    libblond_path_ = os.environ.get("LIBBLOND", None)
    if libblond_path_ is not None and libblond_path_.strip() == "":
        raise ValueError(
            "LIBBLOND is set but empty; unset it to use the default "
            "library or set it to a valid path."
        )

    if libblond_path_ is None:
        path_suffix = precision + parallel_suffix
        basepath, libblond_path = _make_libblond_path(folder, path_suffix)
    else:
        basepath = None
        libblond_path = os.path.abspath(libblond_path_)

    def load_libblond() -> CDLL:
        """
        Loads the resolved ``libblond_path``, refreshing its LRU stamp.

        Returns
        -------
        CDLL
            The loaded compiled library.
        """
        _LIBBLOND = _get_libblond(libblond_path)
        if basepath is not None:
            # Refresh the LRU stamp on the hashed cache dir we loaded from
            # (skipped when an explicit LIBBLOND path bypassed it).
            mark_used(basepath)
        return _LIBBLOND

    # FileNotFoundError is an OSError subclass; catching OSError covers both.
    try:
        _LIBBLOND = load_libblond()
    except OSError:
        from blond.core.backends.cpp.compile import compile_cpp_library

        print(
            "C++ backend was not found.. Trying to compile parallel backend."
        )
        compile_cpp_library()
        try:
            _LIBBLOND = load_libblond()
        except OSError as exc:
            raise OSError(
                "`load_libblond` failed. Has the backend been compiled?\n"
                f"{__file__.replace('callables.py', 'compile.py')}:1"  # :1 to
                # make PyCharm automatically link the correct file
            ) from exc

    # Building a ctypes pointer from a numpy array (`x.ctypes.data_as(...)`)
    # constructs a fresh numpy `_ctypes` helper and a new ctypes object on every
    # call -- ~2 us each, which dominates the cost of small/medium kernels once
    # you pass several arrays. In a simulation the same array objects are reused
    # every turn (buffers updated in place; BLonD never resizes kernel arrays),
    # so cache the `c_void_p` keyed by array identity.
    #
    # Safety: a numpy array never relocates its data buffer while alive, so a
    # cached address stays valid for that array's lifetime. We store a `weakref`
    # (not a strong ref, so caching never keeps an array -- or a beam -- alive)
    # and re-validate `ref() is x` on every hit, which makes a recycled `id()`
    # after garbage collection a cache miss rather than a stale pointer.
    _pointer_cache: dict[int, tuple] = {}

    def _get_pointer(x: NumpyArray) -> ct.c_void_p:
        """
        Return a cached ``c_void_p`` to ``x``'s data buffer.

        Parameters
        ----------
        x
            Array whose data buffer address is needed. The cache holds only a
            weak reference to it, so the caller must keep ``x`` alive while
            using the returned pointer.

        Returns
        -------
        ct.c_void_p
            Pointer to ``x``'s data buffer, reused from the cache when ``x``
            has been seen before.
        """
        _id = id(x)
        entry = _pointer_cache.get(_id)
        if entry is not None and entry[0]() is x:
            pointer = entry[1]
        else:
            pointer = ct.c_void_p(
                x.ctypes.data
            )  # int address -> pointer; does not pin x
            if len(_pointer_cache) >= _PTR_CACHE_MAX_SIZE:  # bound cache size
                _pointer_cache.clear()
            _pointer_cache[_id] = (weakref.ref(x), pointer)
        return pointer

    def _get_beam_len(x: NumpyArray) -> ct.c_int64:
        """
        Return the length of ``x`` as the C++ ``index_t``.

        Parameters
        ----------
        x
            Array whose length, e.g. the number of macroparticles, is passed
            to the C++ kernel.

        Returns
        -------
        ct.c_int64
            ``len(x)`` wrapped as `c_index_t`.
        """
        return c_index_t(len(x))

    def _is_valid(*pairs: tuple[NumpyArray, type]) -> bool:
        """
        Assert each ``(array, dtype)`` has that dtype and is C-contiguous.

        The C++ kernels are compiled for a fixed dtype and read raw,
        contiguous buffers, so a wrong dtype or a non-contiguous array would
        crash or silently corrupt results. Uses ``assert`` on purpose so
        ``python -O`` strips the checks from the hot path.

        Parameters
        ----------
        *pairs
            One or more ``(array, dtype)`` tuples; each ``array`` must have
            the given ``dtype`` and be C-contiguous.
        """
        valid = True
        for arr, dtype in pairs:
            if (arr.dtype != dtype) or (not arr.flags.c_contiguous):
                valid = False
                break
        return valid

    _LIBBLOND.beam_phase.restype = c_real_t(floattype)
    _LIBBLOND.sum_1d_array.restype = c_real_t(floattype)
    _LIBBLOND.dot_product_1d_array.restype = c_real_t(floattype)
    _LIBBLOND.move_flagged_elements_to_end.restype = c_index_t
    _LIBBLOND.blond_omp_get_max_threads.restype = ct.c_int
    _LIBBLOND.blond_omp_get_max_threads.argtypes = []
    _LIBBLOND.blond_index_t_size.restype = ct.c_int
    _LIBBLOND.blond_index_t_size.argtypes = []
    _LIBBLOND.blond_index_t_is_signed.restype = ct.c_int
    _LIBBLOND.blond_index_t_is_signed.argtypes = []

    # Before any kernel is handed an index, confirm the library agrees with
    # INDEX_DTYPE about what an index is. Cheap (two calls, once per load)
    # and the only thing standing between a stale .dll and silent memory
    # corruption inside the particle loops.
    check_index_abi(_LIBBLOND)

    # The array pointers are cached by the shared `_get_pointer` above; like every
    # other callable here we pass already-typed ctypes objects, so no `argtypes`
    # are needed (measured: setting them adds ~0.5 us of redundant per-arg
    # type-checking).
    # TODO: Refactor this file to float64 only.
    complextype = np.complex64 if floattype == np.float32 else np.complex128

    class CppSpecials(Specials):
        @staticmethod
        def get_max_threads() -> int:
            """
            Return the max number of threads this backend's kernels may use.

            Returns
            -------
            max_threads
                Maximum number of threads this backend's kernels may use.
            """
            return int(_LIBBLOND.blond_omp_get_max_threads())

        @staticmethod
        def beam_phase(
            hist_x: NumpyArray,
            hist_y: NumpyArray,
            alpha: float,
            omega_rf: float,
            phi_rf: float,
            bin_size: float,
        ) -> float:
            assert _is_valid((hist_x, floattype), (hist_y, floattype))
            assert len(hist_x) >= 2, (  # noqa: PLR2004
                "beam_phase requires at least two bins for the trapezoidal "
                f"rule, got {len(hist_x)}"
            )

            # Relies on `_LIBBLOND.beam_phase.restype` set above; without it
            # the C double is read as an int. The cast only matches the
            # `floattype` scalar the other backends return.
            return floattype(
                _LIBBLOND.beam_phase(
                    _get_pointer(hist_x),  # bin_centers
                    _get_pointer(hist_y),  # profile
                    c_real(alpha, floattype),  # alpha
                    c_real(omega_rf, floattype),  # omega_rf
                    c_real(phi_rf, floattype),  # phi_rf
                    c_real(bin_size, floattype),  # bin_size
                    ct.c_int(len(hist_x)),  # n_bins
                )
            )

        @staticmethod
        def histogram(
            array_read: NumpyArray,
            array_write: NumpyArray,
            start: float,
            stop: float,
        ) -> None:
            assert _is_valid((array_read, floattype), (array_write, floattype))

            # Cast Python floats to backend floattype
            start = floattype(start)
            stop = floattype(stop)

            _LIBBLOND.histogram(
                _get_pointer(array_read),
                _get_pointer(array_write),
                c_real(start, floattype),
                c_real(stop, floattype),
                ct.c_int(len(array_write)),
                _get_beam_len(array_read),
            )

        @staticmethod
        def kick_interpolated(
            dt: NumpyArray,
            dE: NumpyArray,
            voltage: NumpyArray,
            bin_centers: NumpyArray,
            charge: float,
            acceleration_kick: float,
            first_left_cut: float | None = None,
            left_cut_distance: float | None = None,
            cut_width: float | None = None,
            bins_per_profile: int | None = None,
            filling_pattern: NumpyArray | None = None,
            bucket_index_to_memory_index: NumpyArray | None = None,
        ) -> None:
            assert _is_valid(
                (dt, floattype),
                (dE, floattype),
                (voltage, floattype),
                (bin_centers, floattype),
            )

            charge = floattype(charge)
            acceleration_kick = floattype(acceleration_kick)

            if first_left_cut is None:
                n_slices = len(bin_centers)
                assert n_slices >= 2, (  # noqa: PLR2004
                    "kick_interpolated needs at least 2 bins to "
                    f"interpolate across, got {n_slices}"
                )
                _LIBBLOND.linear_interp_kick(
                    _get_pointer(dt),
                    _get_pointer(dE),
                    _get_pointer(voltage),
                    _get_pointer(bin_centers),
                    c_real(charge, floattype),
                    ct.c_int(len(bin_centers)),
                    _get_beam_len(dt),
                    c_real(acceleration_kick, floattype),
                )
                return

            assert filling_pattern.dtype == np.bool_
            assert bucket_index_to_memory_index.dtype == np.int32
            assert filling_pattern.flags.c_contiguous
            assert bucket_index_to_memory_index.flags.c_contiguous

            _LIBBLOND.linear_interp_kick_sparse(
                _get_pointer(dt),
                _get_pointer(dE),
                _get_pointer(voltage),
                _get_pointer(bin_centers),
                c_real(charge, floattype),
                ct.c_int(len(bin_centers)),
                _get_beam_len(dt),
                c_real(acceleration_kick, floattype),
                c_real(floattype(first_left_cut), floattype),
                c_real(floattype(left_cut_distance), floattype),
                c_real(floattype(cut_width), floattype),
                ct.c_int(bins_per_profile),
                ct.c_int(len(filling_pattern)),
                _get_pointer(filling_pattern),
                _get_pointer(bucket_index_to_memory_index),
            )

        @staticmethod
        def loss_box(
            e_max: float,
            e_min: float,
            t_min: float,
            t_max: float,
            dt: NumpyArray,
            dE: NumpyArray,
            flags: NumpyArray,
        ) -> None:
            assert _is_valid(
                (dt, floattype),
                (dE, floattype),
                (flags, np.int32),
            )

            _LIBBLOND.loss_box(
                c_real(e_max, floattype),
                c_real(e_min, floattype),
                c_real(t_min, floattype),
                c_real(t_max, floattype),
                _get_pointer(dt),
                _get_pointer(dE),
                _get_pointer(flags),
                ct.c_int(BeamFlags.LOST.value),
                _get_beam_len(dt),
            )

        @staticmethod
        def kick_single_harmonic(
            dt: NumpyArray,
            dE: NumpyArray,
            voltage: float,
            omega_rf: float,
            phi_rf: float,
            charge: float,
            acceleration_kick: float,
        ) -> None:
            assert _is_valid((dt, floattype), (dE, floattype))

            # Cast Python floats to backend floattype
            charge = floattype(charge)
            voltage = floattype(voltage)
            omega_rf = floattype(omega_rf)
            phi_rf = floattype(phi_rf)
            acceleration_kick = floattype(acceleration_kick)

            _LIBBLOND.kick_single_harmonic(
                _get_pointer(dt),
                _get_pointer(dE),
                c_real(charge, floattype),
                c_real(voltage, floattype),
                c_real(omega_rf, floattype),
                c_real(phi_rf, floattype),
                _get_beam_len(dt),
                c_real(acceleration_kick, floattype),
            )

        @staticmethod
        def kick_multi_harmonic(
            dt: NumpyArray,
            dE: NumpyArray,
            voltage: NumpyArray,
            omega_rf: NumpyArray,
            phi_rf: NumpyArray,
            charge: float,
            n_rf: int,
            acceleration_kick: float,
        ) -> None:
            assert _is_valid(
                (dt, floattype),
                (dE, floattype),
                (voltage, floattype),
                (omega_rf, floattype),
                (phi_rf, floattype),
            )

            # Cast Python floats to backend floattype
            charge = floattype(charge)
            acceleration_kick = floattype(acceleration_kick)

            _LIBBLOND.kick_multi_harmonic(
                _get_pointer(dt),
                _get_pointer(dE),
                ct.c_int(n_rf),
                c_real(charge, floattype),
                _get_pointer(voltage),
                _get_pointer(omega_rf),
                _get_pointer(phi_rf),
                _get_beam_len(dt),
                c_real(acceleration_kick, floattype),
            )

        @staticmethod
        def sum_1d_array(array: NumpyArray) -> float:
            assert _is_valid((array, floattype))
            # Relies on `_LIBBLOND.sum_1d_array.restype` set above.
            return floattype(
                _LIBBLOND.sum_1d_array(
                    _get_pointer(array), _get_beam_len(array)
                )
            )

        @staticmethod
        def dot_product_1d_array(
            array_1: NumpyArray,
            array_2: NumpyArray,
        ) -> float:
            assert _is_valid((array_1, floattype), (array_2, floattype))
            assert len(array_1) == len(array_2)

            # Relies on `_LIBBLOND.dot_product_1d_array.restype` set above.
            return floattype(
                _LIBBLOND.dot_product_1d_array(
                    _get_pointer(array_1),
                    _get_pointer(array_2),
                    _get_beam_len(array_2),
                )
            )

        @staticmethod
        def drift_simple(
            dt: NumpyArray,
            dE: NumpyArray,
            T: float,
            eta_0: float,
            beta: float,
            energy: float,
        ) -> None:
            assert _is_valid((dt, floattype), (dE, floattype))

            # Cast Python floats to backend floattype
            T = floattype(T)
            eta_0 = floattype(eta_0)
            beta = floattype(beta)
            energy = floattype(energy)

            _LIBBLOND.drift_simple(
                _get_pointer(dt),
                _get_pointer(dE),
                c_real(T, floattype),
                c_real(eta_0, floattype),
                c_real(beta, floattype),
                c_real(energy, floattype),
                _get_beam_len(dt),
            )

        @staticmethod
        def drift_like_line_segment(
            dt: NumpyArray,
            dE: NumpyArray,
            T: float,
            eta_0: float,
            beta: float,
            energy: float,
        ) -> None:
            assert dt.dtype == floattype
            assert dE.dtype == floattype

            assert dt.flags.c_contiguous
            assert dE.flags.c_contiguous

            # Cast Python floats to backend floattype
            T = floattype(T)
            eta_0 = floattype(eta_0)
            beta = floattype(beta)
            energy = floattype(energy)

            _LIBBLOND.drift_like_line_segment(
                _get_pointer(dt),
                _get_pointer(dE),
                c_real(T, floattype),
                c_real(eta_0, floattype),
                c_real(beta, floattype),
                c_real(energy, floattype),
                _get_beam_len(dt),
            )

        @staticmethod
        def drift_exact(
            dt: NumpyArray,
            dE: NumpyArray,
            T: float,
            alpha_0: float,
            higher_alpha: NumpyArray,
            beta: float,
            energy: float,
        ):
            assert _is_valid(
                (dt, floattype),
                (dE, floattype),
                (higher_alpha, floattype),
            )

            # Cast Python floats to backend floattype
            T = floattype(T)
            beta = floattype(beta)
            energy = floattype(energy)
            alpha_0 = floattype(alpha_0)

            _LIBBLOND.drift_exact(
                _get_pointer(dt),  # real_t *__restrict__ beam_dt
                _get_pointer(dE),  # const real_t *__restrict__ beam_dE
                c_real(T, floattype),  # const real_t T
                c_real(alpha_0, floattype),  # const real_t alpha_zero
                _get_pointer(
                    higher_alpha
                ),  # const real_t *__restrict__ higher_alpha
                _get_len(higher_alpha),  # const int n_alpha
                c_real(beta, floattype),  # const real_t beta
                c_real(energy, floattype),  # const real_t energy
                _get_beam_len(dt),  # const index_t n_macroparticles
            )

        @staticmethod
        def apply_synchrotron_radiation_and_quantum_excitation_energy_kick(
            beam_dE: NumpyArray,
            energy_lost: float,
            longitudinal_damping_time: float,
            natural_energy_spread: float,
            total_energy: float,
            disable_quantum_excitation: bool = False,
        ) -> None:
            assert beam_dE.dtype == floattype
            assert beam_dE.flags.c_contiguous

            damping_factor = floattype(1.0 - 2.0 / longitudinal_damping_time)
            energy_lost_typed = floattype(energy_lost)

            if disable_quantum_excitation:
                _LIBBLOND.apply_synchrotron_radiation_no_excitation(
                    _get_pointer(beam_dE),
                    c_real(damping_factor, floattype),
                    c_real(energy_lost_typed, floattype),
                    _get_beam_len(beam_dE),
                )
            else:
                noise_scale = floattype(
                    2.0
                    * natural_energy_spread
                    / np.sqrt(longitudinal_damping_time)
                    * total_energy
                )
                _LIBBLOND.apply_synchrotron_radiation_and_quantum_excitation(
                    _get_pointer(beam_dE),
                    c_real(damping_factor, floattype),
                    c_real(energy_lost_typed, floattype),
                    c_real(noise_scale, floattype),
                    _get_beam_len(beam_dE),
                )

        @staticmethod
        def move_flagged_elements_to_end(
            flag: int,
            flags: NumpyArray,  # also purged
            dt: NumpyArray,
            dE: NumpyArray,
            ids: NumpyArray,
        ):
            assert _is_valid(
                (dt, floattype),
                (dE, floattype),
                (flags, np.int32),
                (ids, INDEX_DTYPE),
            )

            n_new = _LIBBLOND.move_flagged_elements_to_end(
                ct.c_int32(np.int32(flag)),
                _get_pointer(flags),
                _get_pointer(dt),
                _get_pointer(dE),
                _get_pointer(ids),
                _get_beam_len(dt),  # n_macroparticles
            )
            n_new = int(n_new)
            return n_new

        @staticmethod
        def histogram_sparse(
            x: NumpyArray,
            out: NumpyArray,
            first_left_cut: float,
            left_cut_distance: float,
            cut_width: float,
            bins_per_profile: int,
            n_active_profiles: int,
            filling_pattern: NumpyArray,
            bucket_index_to_memory_index: NumpyArray,
        ) -> None:
            """
            Sparse histogram with strided memory layout (gaps between profiles).

            Parameters
            ----------
            x
                An array, e.g., the particle ``dt`` values.
            out
                Output histogram ``(n_filled_buckets * bins_per_profile)``.
            first_left_cut
                Start of the first histogram.
            left_cut_distance
                Distance between the start of each histogram.
            cut_width
                Distance between left and right edge of the histogram.
            bins_per_profile
                Number of bins per bucket.
            n_active_profiles
                Number of non-empty buckets.
            filling_pattern
                Filling pattern as a boolean array
                where ``True`` means filled bucket.
            bucket_index_to_memory_index
                Maps bucket index to memory index.
                For a ``filling_pattern = [1, 0, 0, 1]``
                ``bucket_index_to_memory_index = [0, 0, 0, 8]`` with
                ``bins_per_profile = 8``.
                Use `_gen_array_bucket_index_to_memory_index` to generate this.
            """
            assert _is_valid(
                (x, floattype),
                (out, floattype),
                (filling_pattern, np.bool),
                (bucket_index_to_memory_index, np.int32),
            )

            _LIBBLOND.histogram_sparse(
                _get_pointer(x),  # input
                _get_pointer(out),  # output
                c_real(first_left_cut, floattype),  # first_left_cut
                c_real(left_cut_distance, floattype),  # left_cut_distance
                c_real(cut_width, floattype),  # cut_width
                ct.c_int(bins_per_profile),  # bins_per_profile
                ct.c_int(n_active_profiles),  # n_profiles
                ct.c_int(len(filling_pattern)),  # n_buckets
                _get_beam_len(x),  # n_macroparticles
                _get_pointer(filling_pattern),  # filling_pattern
                _get_pointer(
                    bucket_index_to_memory_index
                ),  # bucket_index_to_memory_index
            )

        @staticmethod
        def wake_from_twc_fir(
            # read
            profile: NumpyArray,
            grid_index: NumpyArray,
            r_shunt: NumpyArray,
            a_tilde: NumpyArray,
            omega_r: NumpyArray,
            bin_dt: float,
            factor: float,
            # write
            voltage: NumpyArray,
            voltage_threaded: NumpyArray,
        ) -> None:
            """
            Travelling-wave-cavity wake via a phasor FIR recursion.

            See the ``Specials`` ABC for the full description of the
            algorithm and its lattice-grid convention.

            Parameters
            ----------
            profile
                Beam profile histogram (occupied lattice sites only).
            grid_index
                Lattice site of each profile bin, strictly increasing.
            r_shunt
                Shunt impedance per TWC mode, in [Ohm].
            a_tilde
                Wake support (filling) time per mode, in [s].
            omega_r
                Angular resonant frequency per mode, in [rad/s].
            bin_dt
                Spacing of the underlying equidistant lattice, in [s].
            factor
                To convert `profile` to current per bin [A].
            voltage
                Output voltage, in [V]. Overwritten.
            voltage_threaded
                Cached `voltage` array per thread. For speedup.
            """
            assert profile.dtype == floattype
            assert grid_index.dtype == np.int32
            assert r_shunt.dtype == floattype
            assert a_tilde.dtype == floattype
            assert omega_r.dtype == floattype
            assert voltage.dtype == floattype
            assert voltage_threaded.dtype == floattype

            assert profile.flags.c_contiguous
            assert grid_index.flags.c_contiguous
            assert r_shunt.flags.c_contiguous
            assert a_tilde.flags.c_contiguous
            assert omega_r.flags.c_contiguous
            assert voltage.flags.c_contiguous
            assert voltage_threaded.flags.c_contiguous

            assert len(grid_index) == len(profile)
            assert len(r_shunt) == len(a_tilde)
            assert len(r_shunt) == len(omega_r)

            _LIBBLOND.wake_from_twc_fir(
                _get_pointer(profile),
                _get_pointer(grid_index),
                _get_pointer(r_shunt),
                _get_pointer(a_tilde),
                _get_pointer(omega_r),
                c_real(bin_dt, floattype),
                c_real(factor, floattype),
                _get_pointer(voltage),
                _get_pointer(voltage_threaded),
                ct.c_int(len(profile)),  # n_bins
                ct.c_int(len(r_shunt)),  # n_modes
                ct.c_int(voltage_threaded.shape[0]),  # n_threads
            )

        @staticmethod
        def wake_from_pole_residue(
            # read
            profile_time: NumpyArray,
            profile: NumpyArray,
            carried_charge: NumpyArray,
            carried_is_counterrotating: bool,
            state_lag_dt: float,
            carried_lag_dt: float,
            poles: NumpyArray,
            residues: NumpyArray,
            is_counterrotating_beam: bool,
            counterrotating_pole_signs: NumpyArray,
            factor: float,
            bin_dt: float,
            # write
            states: NumpyArray,
            voltage: NumpyArray,
            voltage_threaded: NumpyArray,
        ) -> None:
            """
            Far field of a pole-residue wake, one complex state per pole.

            See `Specials.wake_from_pole_residue` for the contract and every
            parameter.
            """
            assert len(states) == len(poles)
            assert len(profile_time) == len(profile)
            assert len(carried_charge) == 1
            # Rows are indexed by omp_get_thread_num(), the actual team size.
            assert voltage_threaded.shape[0] >= CppSpecials.get_max_threads()
            assert _is_valid(
                (profile_time, floattype),
                (profile, floattype),
                (carried_charge, floattype),
                (poles, complextype),
                (residues, complextype),
                (counterrotating_pole_signs, floattype),
                (states, complextype),
                (voltage, floattype),
                (voltage_threaded, floattype),
            )
            _LIBBLOND.wake_from_pole_residue(
                _get_pointer(profile_time),
                _get_pointer(profile),
                _get_pointer(carried_charge),
                ct.c_bool(carried_is_counterrotating),
                c_real(state_lag_dt, floattype),
                c_real(carried_lag_dt, floattype),
                _get_pointer(poles),
                _get_pointer(residues),
                ct.c_bool(is_counterrotating_beam),
                _get_pointer(counterrotating_pole_signs),
                c_real(factor, floattype),
                c_real(bin_dt, floattype),
                _get_pointer(states),
                _get_pointer(voltage),
                _get_pointer(voltage_threaded),
                _get_len(profile),  # n_bins
                _get_len(poles),  # n_poles
                ct.c_int(voltage_threaded.shape[0]),  # n_threads
            )

        @staticmethod
        def force_pole_residue_split(
            n_threads: int = 0,
            n_time_chunks: int = 0,
            n_pole_groups: int = 0,
        ) -> None:
            """
            Force how `wake_from_pole_residue` splits its work.

            For tests and measurements; not part of `Specials`. The kernel
            normally chooses per call between time chunks (contiguous
            ranges of bins) and pole groups (contiguous ranges of poles),
            see ``poles.cpp``. Not thread-safe: set it while no kernel
            runs.

            Parameters
            ----------
            n_threads
                Most threads a call may use; 0 for OpenMP's maximum.
            n_time_chunks
                Time chunks; fewer if the time axis offers fewer places
                for a chunk to start. 0 leaves the split to the kernel,
                unless `n_pole_groups` is set.
            n_pole_groups
                Pole groups, at most one per vector of poles and per row
                of ``voltage_threaded``. 0 leaves the split to the
                kernel, unless `n_time_chunks` is set.
            """
            _LIBBLOND.blond_pole_residue_force_split(
                ct.c_int(n_threads),
                ct.c_int(n_time_chunks),
                ct.c_int(n_pole_groups),
            )

        @staticmethod
        def music_track(  # NOQA: D102 inherited from `Specials.music_track`
            beam_dt: NumpyArray,
            beam_dE: NumpyArray,
            induced_voltage: NumpyArray,
            parameter_array: NumpyArray,
            alpha: float,
            omega_bar: float,
            const: float,
            coeff1: float,
            coeff2: float,
            coeff3: float,
            coeff4: float,
            time_since_last_track: float,
            multiturn: bool,
        ) -> None:
            assert beam_dt.dtype == floattype
            assert beam_dE.dtype == floattype
            assert induced_voltage.dtype == floattype
            assert parameter_array.dtype == floattype
            assert beam_dt.flags.c_contiguous
            assert beam_dE.flags.c_contiguous
            assert induced_voltage.flags.c_contiguous
            assert parameter_array.flags.c_contiguous

            _LIBBLOND.music_track(
                _get_pointer(beam_dt),
                _get_pointer(beam_dE),
                _get_pointer(induced_voltage),
                _get_pointer(parameter_array),
                _get_beam_len(beam_dt),
                c_real(alpha, floattype),
                c_real(omega_bar, floattype),
                c_real(const, floattype),
                c_real(coeff1, floattype),
                c_real(coeff2, floattype),
                c_real(coeff3, floattype),
                c_real(coeff4, floattype),
                c_real(time_since_last_track, floattype),
                ct.c_bool(multiturn),
            )

    return CppSpecials


def __getattr__(name: str):
    """
    Provide `CppSpecials` lazily (PEP 562).

    Building `CppSpecials` loads (and potentially compiles) the C++
    library, which must not happen as a side effect of importing this
    module; `set_specials("cpp")` builds it via `reload_cpp_backend`
    anyway.

    Parameters
    ----------
    name
        Name of the requested module attribute.

    Returns
    -------
    attribute
        The lazily created module attribute.
    """
    if name == "CppSpecials":
        cpp_specials = reload_cpp_backend(
            floattype=backend.float,
            parallel=True,
        )
        globals()["CppSpecials"] = cpp_specials
        return cpp_specials
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
