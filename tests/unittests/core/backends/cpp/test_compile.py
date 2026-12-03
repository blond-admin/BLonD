"""Tests for the C++ backend loading helpers."""

import os
import shutil
import subprocess
import unittest
from unittest.mock import MagicMock, patch

import pytest

from blond.core.backends.backend import Numpy64Bit, backend
from blond.core.backends.cpp import compile as cpp_compile
from blond.core.backends.cpp.compile import (
    add_dll_directory_once,
    get_cflags,
)
from blond.testing.backend_testing import BLonDTestCase


class TestDllDirectoryIsAddedOnce(BLonDTestCase):
    """
    The Windows DLL search path must not grow on repeated backend loads.

    ``os.add_dll_directory`` *appends* to the process-wide DLL search path
    and returns a handle that keeps the entry alive. Adding the same
    directory again on every ``set_specials("cpp")`` grows that internal
    path until Windows refuses further additions with ``OSError``
    (``WinError 206``, "filename or extension is too long") -- naming the
    directory just offered, which makes a short path look like the culprit.
    In a test session that repeatedly activates the C++ backend this
    surfaces as a spurious "C++ backend was not found" plus a recompile
    attempt on every subsequent load.
    """

    def setUp(self) -> None:
        backend.change_backend(Numpy64Bit)
        backend.set_specials("cpp")

    @pytest.mark.backend_mutation
    def test_repeated_activation_adds_the_directory_only_once(self):
        """Activating the C++ backend repeatedly adds one search path."""
        directory = os.path.normcase(os.path.abspath("/path/to/be/tested"))
        mock_add_dll_directory = MagicMock()

        with (
            patch.object(cpp_compile, "_added_dll_directory_keys", set()),
            patch.object(
                os, "add_dll_directory", mock_add_dll_directory, create=True
            ),
        ):
            for _ in range(500):
                add_dll_directory_once(directory)

            self.assertSetEqual(
                cpp_compile._added_dll_directory_keys, {directory}
            )
            mock_add_dll_directory.assert_called_once_with(directory)

    def tearDown(self) -> None:
        """
        Restore the default CPU backend for the rest of the session.

        ``tearDown`` also runs after a skip, so it must not force a numpy
        backend onto a session that is running on the GPU -- there the test
        body changed nothing.
        """
        if backend.is_gpu:
            return
        backend.change_backend(Numpy64Bit)
        backend.set_specials("cpp")


# `#pragma omp simd` must be honoured, but the OpenMP runtime must stay out.
_SIMD_PROBE_SOURCE = """
#ifdef _OPENMP
#error "the single-core library must not enable the OpenMP runtime"
#endif
void probe(double *values, int n_values) {
#pragma omp simd
  for (int i = 0; i < n_values; i++) {
    values[i] *= 2.0;
  }
}
"""


@unittest.skipIf(shutil.which("g++") is None, "g++ is not available")
class TestSingleCoreFlagsHonourOmpSimd(BLonDTestCase):
    """
    The single-core library must keep the ``#pragma omp simd`` hints.

    Without ``-fopenmp`` GCC silently drops every ``#pragma omp`` line,
    ``simd`` included, which made the single-core pole-residue kernel
    1.75x slower than the OpenMP library run on one thread.
    ``-fopenmp-simd`` honours the ``simd`` pragmas alone and needs no
    OpenMP runtime.
    """

    def _compile_probe(self, parallel: bool) -> subprocess.CompletedProcess:
        cflags = [
            flag for flag in get_cflags(parallel=parallel) if flag != "-shared"
        ]
        return subprocess.run(
            [
                "g++",
                *cflags,
                # An ignored pragma becomes a hard error.
                "-Werror=unknown-pragmas",
                "-fsyntax-only",
                "-xc++",
                "-",
            ],
            input=_SIMD_PROBE_SOURCE,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_single_core_flags_honour_omp_simd(self):
        """The single-core flags know ``omp simd`` and lack ``_OPENMP``."""
        result = self._compile_probe(parallel=False)
        self.assertEqual(result.returncode, 0, msg=result.stderr)
