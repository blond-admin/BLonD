# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""Functions to compile C++ backend for `CppSpecials`."""

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys

from blond.core.backends.cpp.compiled_dir_handler import (
    cpp_compiled_dir,
    save_build_options,
)
from blond.generals.compiled_cache import mark_used, prune_siblings

_filepath = os.path.realpath(__file__)
_basepath = os.sep.join(_filepath.split(os.sep)[:-1])

default_libname = "libblond"

#: Handles of the directories already put on the Windows DLL search path,
#: keyed by normalised absolute path. Kept alive for the process lifetime
#: (see `add_dll_directory_once`); never closed on purpose, because the
#: loaded library must stay resolvable for as long as the process runs.
_added_dll_directory_keys: set = set()


def add_dll_directory_once(directory: str) -> None:
    """
    Put a directory on the Windows DLL search path at most once.

    ``os.add_dll_directory`` *appends* an entry to the process-wide DLL
    search path and returns a handle that keeps it alive. Adding the same
    directory again on every C++ backend (re)load makes that internal path
    grow without bound until Windows rejects further additions with
    ``OSError`` (``WinError 206``, "The filename or extension is too
    long") -- naming the directory just offered, so a perfectly short path
    appears to be at fault. Callers re-load the backend often (every
    ``backend.set_specials("cpp")``), so the addition is cached here: the
    directory stays searchable for the process lifetime and repeat calls
    are no-ops.

    Does nothing on platforms without ``os.add_dll_directory`` (POSIX).

    Parameters
    ----------
    directory
        Directory holding the compiled library.
    """
    if not hasattr(os, "add_dll_directory"):
        return
    key = os.path.normcase(os.path.abspath(directory))
    if key not in _added_dll_directory_keys:
        os.add_dll_directory(directory)
        _added_dll_directory_keys.add(key)


cpp_files = [
    "kick.cpp",
    "drift.cpp",
    "linear_interp_kick.cpp",
    "histogram.cpp",
    "drift_exact.cpp",
    "music_track.cpp",
    # "blondmath.cpp",
    "blondmath_new.cpp",
    # "fast_resonator.cpp",
    "histogram_sparse.cpp",
    "beam_phase.cpp",
    "loss_box.cpp",
    "move_flagged_elements_to_end.cpp",
    "poles.cpp",
    "twc_fir.cpp",
    "synchrotron_radiation_and_quantum_excitation.cpp",
    # "fft.cpp",
    "openmp.cpp",  # required for single core compilation without parallel flag
    "index_abi.cpp",  # reports the compiled index_t ABI back to Python
]
cpp_files = [os.path.join(_basepath, f) for f in cpp_files]

#: Flags only the OpenMP library (``libblond_double``) is built with.
PARALLEL_CFLAGS = ["-fopenmp", "-DPARALLEL", "-D_GLIBCXX_PARALLEL"]

#: Flags only the single-core library (``libblond_double_noOMP``) is built
#: with. Without ``-fopenmp`` GCC and Clang drop every ``#pragma omp`` line,
#: ``simd`` included; ``-fopenmp-simd`` honours the ``simd`` pragmas alone,
#: needs no OpenMP runtime and leaves ``_OPENMP`` undefined. Without it the
#: pole-residue kernel ran 1.75x slower than the OpenMP library on one
#: thread.
SINGLE_CORE_CFLAGS = ["-fopenmp-simd"]


def run_compile(command: list[str], libname: str) -> int:
    """
    Run compilation command and check result.

    Parameters
    ----------
    command
        Compilation command as list of strings.
    libname
        Name of the library to be compiled.

    Returns
    -------
    status
        0 if successful, -1 if failed.
    """  # TODO undocumented port from BLOND2
    if os.path.exists(libname):
        os.remove(libname)
    print(" ".join(command))
    ret = subprocess.run(command, check=False)
    if ret.returncode != 0 or not os.path.isfile(libname):
        return -1
    else:
        return 0


def compile_cpp_library(  # NOQA:  PLR0915 PLR0912
    with_fftw: bool = False,
    with_fftw_threads: bool = False,
    with_fftw_omp: bool = False,
    with_fftw_lib: str | None = None,
    with_fftw_header: str | None = None,
    boost: str | None = None,
    compiler: str = "g++",
    libs: str = "",
    flags: str = "",
    optimize_for_local_cpu: bool = True,
    libname: str | None = None,
    limit_cachesize: bool = False,
) -> None:
    """
    Compile the BLonD C++ library with optional FFTW, OpenMP, and Boost support.

    Parameters
    ----------
    with_fftw : bool
        Whether to include FFTW3 support.
    with_fftw_threads : bool
        Enable multi-threaded FFTW3 usage.
    with_fftw_omp : bool
        Enable OpenMP FFTW3 usage.
    with_fftw_lib : str or None
        Path to the FFTW3 library file (.so, .dll). If None, default paths will be used.
    with_fftw_header : str or None
        Path to the FFTW3 header files. If None, default paths will be used.
    boost : str or None
        Path to the Boost library, or an empty string to use system default. If None, Boost will not be used.
    compiler : str
        The C++ compiler to use, e.g., "g++".
    libs : str
        Additional libraries required for compilation, provided as a space-separated string.
    flags : str
        Additional compiler flags as a space-separated string (e.g., "-O2 -Wall").
    optimize_for_local_cpu : bool
        If True (default), tune the binary to the build machine by adding
        `-march=native`, `-ffast-math` and CPU-specific vectorization flags
        (AVX/SSE/FMA). The resulting library may not run on other CPUs.
        This is independent of the compiler optimization level (`-O3`),
        which is always used.
    libname : str
        Path and name of the output library (without file extension).
    limit_cachesize : bool
        If True, evict least-recently-used sibling builds after compiling so
        the ``compiled/`` tree stays bounded (intended for CI). If False
        (default), every build is kept and nothing is removed.

    Returns
    -------
    None
        The function performs compilation and does not return any value.

    Notes
    -----
    This function assumes the presence of a Makefile or equivalent build system
    capable of processing the supplied options.
    """
    compiled_ok = True

    build_options = {
        "compiler": compiler,
        "optimize_for_local_cpu": optimize_for_local_cpu,
        "flags": flags,
        "libs": libs,
        "with_fftw": with_fftw,
        "with_fftw_threads": with_fftw_threads,
        "with_fftw_omp": with_fftw_omp,
        "with_fftw_lib": with_fftw_lib,
        "with_fftw_header": with_fftw_header,
        "boost": boost,
    }
    libname, compiled_dir, folder = _get_libname(libname, build_options)

    boost_path = None
    if boost is not None:
        boost_path = os.path.abspath(boost) if boost else ""

    with_fftw = any(
        [
            with_fftw,
            with_fftw_threads,
            with_fftw_omp,
            with_fftw_lib,
            with_fftw_header,
        ]
    )

    libs_ = libs.split() if libs else []

    for parallel, style in zip(
        (False, True), ("single core", "parallel"), strict=True
    ):
        print(f"\nTrying to compile {style} C++ backend.")

        for file in cpp_files:
            assert os.path.isfile(file), f"{file=}"

        fftw_cflags, fftw_libs = _prepare_fftw(
            with_fftw=with_fftw,
            with_fftw_header=with_fftw_header,
            with_fftw_lib=with_fftw_lib,
            with_fftw_omp=with_fftw_omp,
            with_fftw_threads=with_fftw_threads,
        )

        cflags = get_cflags(
            parallel=parallel,
            optimize_for_local_cpu=optimize_for_local_cpu,
            flags=flags,
            boost=boost,
        )
        libname_double = _prepare_libname_double(
            libname=libname, parallel=parallel
        )

        # Report the compilation options
        print("Enable Multi-threaded code: ", parallel)
        print("Use boost: ", boost is not None)
        if boost is not None:
            print("Boost installation path: ", boost_path)
        print("Link with FFTW3: ", with_fftw)
        if with_fftw:
            print(
                "Parallel FFTW3:",
                with_fftw_threads or with_fftw_omp,
            )
        if with_fftw_lib or with_fftw_header:
            print("FFTW3 Library path: ", with_fftw_lib)
            print("FFTW3 Headers path: ", with_fftw_header)
        print("C++ Compiler: ", compiler)
        compiler_version = (
            subprocess.run(
                [compiler, "--version"], capture_output=True, check=False
            )
            .stdout.decode()
            .split("\n")[0]
        )
        print("Compiler version: ", compiler_version)

        print("Compiler flags: ", " ".join(cflags))
        print("Extra libraries: ", " ".join(libs_))

        # Reuse a previously built library when present. This is only safe
        # because `libname_double` lives in a `compiled/<hash>/` dir whose
        # hash encodes the toolchain and host CPU (see `cpp_compiled_dir`):
        # an existing binary here was built for an identical environment, so
        # it cannot be an incompatible-CPU artifact.
        if os.path.isfile(libname_double):
            print(f"Reusing cached C++ library: {libname_double}")
            continue

        command = (
            [compiler]
            + cflags
            + fftw_cflags
            + cpp_files
            + libs_
            + fftw_libs
            + ["-o", libname_double]
        )
        print("\nCompiling the double-precision (64-bit) C++ library")
        ret = run_compile(command, libname_double)
        if ret != 0:
            print("There was a compilation error.")
            compiled_ok = False
        else:
            # Verify that the libraries have been compiled
            try:
                if ("win" in sys.platform) and hasattr(
                    os, "add_dll_directory"
                ):
                    _ = ctypes.CDLL(libname_double, winmode=0)
                else:
                    _ = ctypes.CDLL(libname_double)
                print("Compiled successfully.")
            except Exception as exception:
                print("Compilation failed.")
                print(exception)
                compiled_ok = False

    # Record use of this build's directory. Skipped when a custom libname
    # bypassed the hashed directory layout. Eviction of least-recently-used
    # sibling builds is opt-in (--limit-cachesize, e.g. in CI); by default
    # every build is kept.
    if compiled_dir is not None:
        mark_used(compiled_dir)
        if limit_cachesize:
            prune_siblings(compiled_dir)  # evict old siblings; keep this one
        if compiled_ok:
            save_build_options(folder, **build_options)


def _get_libname(
    libname: str, build_options: dict[str, bool | str]
) -> tuple[str, str | None, str | None]:

    compiled_dir = None
    folder = None
    if libname is None:
        folder = os.path.dirname(os.path.abspath(__file__))

        # Toolchain/CPU/flags-aware directory, computed identically by the
        # loader (callables.py) so it finds exactly what we build here.
        compiled_dir = cpp_compiled_dir(folder, **build_options)
        os.makedirs(compiled_dir, exist_ok=True)
        libname = os.path.join(compiled_dir, default_libname)

    return libname, compiled_dir, folder


def get_cflags(
    parallel: bool,
    optimize_for_local_cpu: bool = True,
    flags: str = "",
    boost: str | None = None,
) -> list[str]:
    """
    Return the compiler flags one of the two C++ libraries is built with.

    This is the single source of the flag list: `compile_cpp_library`
    builds with it, and the performance tools in
    ``dev_tools/performance_blond3`` compile with it, so an analysis
    always sees the flags of the real build. FFTW flags, the source
    files and the output name are not included.

    Parameters
    ----------
    parallel
        True for the OpenMP library (``libblond_double``), False for the
        single-core one (``libblond_double_noOMP``).
    optimize_for_local_cpu
        If True, add ``-march=native`` and ``-ffast-math``.
    flags
        Additional compiler flags as a space-separated string, appended
        after the built-in ones.
    boost
        Path to the Boost library, an empty string for the system
        default, or None to build without Boost.

    Returns
    -------
    cflags
        The compiler flags, in the order they are passed.
    """
    cflags = [
        "-O3",
        "-std=c++11",
        "-shared",
        "-funroll-loops",  # Aggressive loop unrolling
        "-ftree-vectorize",
    ]
    if optimize_for_local_cpu:
        # CPU-specific; --no-optimize-for-local-cpu keeps the binary portable
        cflags += ["-march=native"]
    # Some additional warning reporting related flags
    cflags += [
        "-Wall",
        "-Wno-unknown-pragmas",
        # Necessary on windows, as here the M_PI etc.
        # are not defined by mingw without the flag.
        "-D_USE_MATH_DEFINES",
    ]
    if boost is not None:
        boost_path = os.path.abspath(boost) if boost else ""
        cflags += ["-I", boost_path, "-DBOOST"]

    cflags += PARALLEL_CFLAGS if parallel else SINGLE_CORE_CFLAGS
    cflags += flags.split() if flags else []

    if "posix" in os.name:
        cflags += ["-fPIC"]
    if optimize_for_local_cpu and "-ffast-math" not in cflags:
        cflags += ["-ffast-math"]
    return cflags


def _prepare_libname_double(libname: str, parallel: bool) -> str:
    """
    Return the path of the double-precision library to build.

    On Windows, the directory is also put on the DLL search path.

    Parameters
    ----------
    libname
        Base name of the output library, optionally with an extension.
    parallel
        Whether this is the OpenMP library.

    Returns
    -------
    libname_double
        Absolute path of the double-precision library.
    """
    parallel_suffix = "" if parallel else "_noOMP"
    if "posix" in os.name:
        default_ext = ".so"
    elif "win" in sys.platform:
        default_ext = ".dll"
    else:
        raise NameError(f"Unknown operating system: {sys.platform=}")

    root, ext = os.path.splitext(libname)
    if not ext:
        ext = default_ext
    libname_double = os.path.abspath(root + "_double" + parallel_suffix + ext)

    if default_ext == ".dll":
        directory, _ = os.path.split(libname_double)
        add_dll_directory_once(directory)
    return str(libname_double)


def _prepare_fftw(
    with_fftw: bool,
    with_fftw_header: str | None = None,
    with_fftw_lib: str | None = None,
    with_fftw_omp: bool | None = False,
    with_fftw_threads: bool | None = False,
) -> tuple[list[str], list[str]]:
    """
    Prepare FFTW compiler flags and library links.

    Parameters
    ----------
    with_fftw
        Whether to include FFTW3 support.
    with_fftw_header
        Path to FFTW3 header files.
    with_fftw_lib
        Path to FFTW3 library file.
    with_fftw_omp
        Enable OpenMP FFTW3 usage.
    with_fftw_threads
        Enable multi-threaded FFTW3 usage.

    Returns
    -------
    fftw_cflags
        FFTW compiler flags.
    fftw_libs
        FFTW library links.
    """  # TODO undocumented port from BLOND2
    fftw_cflags = []
    fftw_libs = []
    if with_fftw:
        fftw_cflags += ["-DUSEFFTW3"]
        if with_fftw_lib is not None:
            fftw_libs += ["-L", with_fftw_lib]
        if with_fftw_header is not None:
            fftw_cflags += ["-I", with_fftw_header]
        if "win" in sys.platform:
            fftw_libs += ["-lfftw3-3"]
        else:
            fftw_libs += ["-lfftw3", "-lfftw3f"]
            if with_fftw_omp:
                fftw_cflags += ["-DFFTW3PARALLEL"]
                fftw_libs += ["-lfftw3_omp", "-lfftw3f_omp"]
            elif with_fftw_threads:
                fftw_cflags += ["-DFFTW3PARALLEL"]
                fftw_libs += ["-lfftw3_threads", "-lfftw3f_threads"]
    return fftw_cflags, fftw_libs


def main_cli() -> None:
    """Parse arguments from command line."""
    parser = argparse.ArgumentParser(
        description="Script used to compile the C++ libraries needed by BLonD.",
    )

    parser.add_argument(
        "-b",
        "--boost",
        type=str,
        nargs="?",
        const="",
        help="Use boost library to speedup synchrotron radiation"
        " routines. If the installation path of boost differs"
        " from the default, you have to pass it as an argument."
        " Default: Boost will not be used",
    )

    parser.add_argument(
        "-c",
        "--compiler",
        type=str,
        default="g++",
        help="C++ compiler that will be used to compile the source files. Default: g++",
    )

    parser.add_argument(
        "--with-fftw",
        action="store_true",
        help="Use the FFTs from FFTW3.",
    )

    parser.add_argument(
        "--with-fftw-threads",
        action="store_true",
        help="Use the multi-threaded FFTs from FFTW3.",
    )

    parser.add_argument(
        "--with-fftw-omp",
        action="store_true",
        help="Use the OMP FFTs from FFTW3.",
    )

    parser.add_argument(
        "--with-fftw-lib",
        type=str,
        help="Path to the FFTW3 library (.so, .dll).",
    )

    parser.add_argument(
        "--with-fftw-header",
        type=str,
        help="Path to the FFTW3 header files.",
    )

    parser.add_argument(
        "--flags",
        type=str,
        default="",
        help="Additional compile flags.",
    )

    parser.add_argument(
        "--libs",
        type=str,
        default="",
        help="Any extra libraries needed to compile",
    )

    parser.add_argument(
        "-libname",
        "--libname",
        type=str,
        default=None,  # handled inside compile
        help="The C++ library name, without the file extension.",
    )

    parser.add_argument(
        "-optimize-for-local-cpu",
        "--optimize-for-local-cpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tune the compiled library to this machine's CPU"
        " (-march=native, -ffast-math, AVX/SSE/FMA flags; disable with"
        " --no-optimize-for-local-cpu for a portable build).",
    )

    parser.add_argument(
        "--limit-cachesize",
        action="store_true",
        help="Evict least-recently-used sibling builds after compiling so the"
        " compiled/ tree stays bounded (intended for CI). Off by default:"
        " all builds are kept.",
    )

    # Parse command line options
    args = vars(parser.parse_args())
    compile_cpp_library(
        with_fftw=args["with_fftw"],
        with_fftw_threads=args["with_fftw_threads"],
        with_fftw_omp=args["with_fftw_omp"],
        with_fftw_lib=args["with_fftw_lib"],
        with_fftw_header=args["with_fftw_header"],
        boost=args["boost"],
        compiler=args["compiler"],
        libs=args["libs"],
        flags=args["flags"],
        optimize_for_local_cpu=args["optimize_for_local_cpu"],
        libname=args["libname"],
        limit_cachesize=args["limit_cachesize"],
    )


if __name__ == "__main__":  # pragma: no cover
    main_cli()
