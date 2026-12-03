# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""
Build variants of the C++ backend for side-by-side performance comparisons.

A *variant* is the C++ backend source folder at a git revision (or the
working tree) together with extra compiler flags. `export_cpp_sources`
writes that folder to a directory, `build_library` builds both libraries
of a variant into a content-addressed cache, and `compile_to_asm` turns
one source of a variant into assembly. Used by ``mca_compare.py`` and
``pole_residue_timing.py`` next to this file; not a BLonD module.

Extra flags are appended after the build's own, so a later flag wins:
``-fno-openmp-simd`` undoes the single-core build's ``-fopenmp-simd``.
"""

from __future__ import annotations

import dataclasses
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

#: The C++ backend source folder, relative to the repository root.
CPP_DIR = Path("blond", "core", "backends", "cpp")

#: Revision name that stands for the working tree, uncommitted edits
#: included.
WORKTREE = "WORKTREE"

#: Branch whose merge base with HEAD is the default baseline.
DEFAULT_BASE_BRANCH = "blonder_feature/pole_residue-direct_inductive_term"

#: Where built variants are cached. ``results`` is gitignored.
DEFAULT_BUILD_DIR = REPO_ROOT / "dev_tools" / "results" / "cpp_variants"

_SOURCE_EXTENSIONS = (".py", ".h", ".cpp")


@dataclasses.dataclass(frozen=True)
class Variant:
    """
    One version of the C++ backend.

    Attributes
    ----------
    label
        Name printed in reports.
    revision
        Git revision of the source folder, or `WORKTREE`.
    flags
        Extra compiler flags, appended after the build's own.
    """

    label: str
    revision: str
    flags: str = ""

    def describe(self) -> str:
        """
        Return a one-line description for reports.

        Returns
        -------
        description
            Label, short revision and extra flags.
        """
        revision = self.revision
        if revision != WORKTREE:
            revision = revision[:12]
        flags = f" + '{self.flags}'" if self.flags else ""
        return f"{self.label}: {revision}{flags}"


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def resolve_revision(revision: str) -> str:
    """
    Return the full commit hash of `revision`, or `WORKTREE` unchanged.

    Parameters
    ----------
    revision
        Anything ``git rev-parse`` accepts, or `WORKTREE`.

    Returns
    -------
    resolved
        Full commit hash, or `WORKTREE`.
    """
    if revision == WORKTREE:
        return WORKTREE
    return _git("rev-parse", "--verify", f"{revision}^{{commit}}")


def default_baseline_revision() -> str:
    """
    Return the merge base of HEAD with `DEFAULT_BASE_BRANCH`.

    The ``origin/`` branch is preferred, since a local copy can be
    stale; the local branch is used when there is no remote one.

    Returns
    -------
    revision
        Full commit hash of the merge base.
    """
    for branch in (f"origin/{DEFAULT_BASE_BRANCH}", DEFAULT_BASE_BRANCH):
        try:
            return _git("merge-base", "HEAD", branch)
        except subprocess.CalledProcessError:
            continue
    sys.exit(f"Neither origin/{DEFAULT_BASE_BRANCH} nor a local copy exists.")


def export_cpp_sources(revision: str, destination: Path) -> Path:
    """
    Write the C++ backend folder at `revision` below `destination`.

    Parameters
    ----------
    revision
        Full commit hash, or `WORKTREE`.
    destination
        Empty directory to write into.

    Returns
    -------
    cpp_dir
        The exported source folder, ``destination/blond/core/backends/cpp``.
    """
    cpp_dir = destination / CPP_DIR
    if revision == WORKTREE:
        shutil.copytree(
            REPO_ROOT / CPP_DIR,
            cpp_dir,
            ignore=shutil.ignore_patterns("compiled", "__pycache__"),
        )
        return cpp_dir
    archive = subprocess.run(
        ["git", "archive", "--format=tar", revision, CPP_DIR.as_posix()],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(destination, filter="data")
    return cpp_dir


def source_key(cpp_dir: Path, flags: str, compiler: str) -> str:
    """
    Hash the sources, flags and toolchain of a variant.

    The same digest BLonD uses for its own compiled-library cache, so a
    variant is rebuilt exactly when BLonD would rebuild it.

    Parameters
    ----------
    cpp_dir
        Exported source folder.
    flags
        Extra compiler flags.
    compiler
        C++ compiler.

    Returns
    -------
    key
        Hexadecimal digest.
    """
    from blond.generals.hashing_ import hash_build_target

    return hash_build_target(
        folder=cpp_dir,
        extensions=_SOURCE_EXTENSIONS,
        probe_commands=[
            [compiler, "--version"],
            [compiler, "-march=native", "-dM", "-E", "-xc", "-"],
        ],
        extra=(f"flags={flags}",),
    )


def library_paths(build_dir: Path) -> dict[bool, Path]:
    """
    Return the two libraries in a variant's build directory.

    Parameters
    ----------
    build_dir
        Directory `build_library` built into.

    Returns
    -------
    paths
        Path of the OpenMP library under True and of the single-core one
        under False.
    """
    extension = ".dll" if sys.platform.startswith("win") else ".so"
    return {
        True: build_dir / f"libblond_double{extension}",
        False: build_dir / f"libblond_double_noOMP{extension}",
    }


_BUILD_SCRIPT = """
import importlib.util, sys
spec = importlib.util.spec_from_file_location("variant_compile", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.compile_cpp_library(
    libname=sys.argv[2], flags=sys.argv[3], compiler=sys.argv[4]
)
"""


def build_library(
    variant: Variant,
    build_root: Path = DEFAULT_BUILD_DIR,
    compiler: str = "g++",
    verbose: bool = False,
) -> dict[bool, Path]:
    """
    Build both libraries of `variant`, or reuse an earlier build.

    The build runs the variant's own ``compile.py``, so a revision is
    built with the flags it shipped with, plus ``variant.flags``. Builds
    are cached under `build_root` by a hash of the sources, flags and
    toolchain, and written to a temporary directory first, so concurrent
    builds of the same variant cannot leave a half-written cache entry.

    Parameters
    ----------
    variant
        The variant to build; its revision must be resolved.
    build_root
        Cache directory.
    compiler
        C++ compiler.
    verbose
        Whether to show the compiler output.

    Returns
    -------
    paths
        Path of the OpenMP library under True and of the single-core one
        under False.
    """
    build_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build_root) as staging:
        staging_path = Path(staging)
        cpp_dir = export_cpp_sources(variant.revision, staging_path / "src")
        key = source_key(cpp_dir, variant.flags, compiler)
        build_dir = build_root / key
        paths = library_paths(build_dir)
        if all(path.is_file() for path in paths.values()):
            print(f"Reusing {variant.describe()} from {build_dir}")
            return paths
        print(f"Building {variant.describe()} into {build_dir}")
        output_dir = staging_path / "out"
        output_dir.mkdir()
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                _BUILD_SCRIPT,
                str(cpp_dir / "compile.py"),
                str(output_dir / "libblond"),
                variant.flags,
                compiler,
            ],
            capture_output=not verbose,
            text=True,
            check=False,
        )
        built = library_paths(output_dir)
        if result.returncode != 0 or not all(
            path.is_file() for path in built.values()
        ):
            if not verbose:
                print(result.stdout[-5000:], result.stderr[-5000:])
            sys.exit(f"Building {variant.describe()} failed.")
        try:
            os.replace(output_dir, build_dir)
        except OSError:
            # Another process finished the same build first.
            if not all(path.is_file() for path in paths.values()):
                raise
    return paths


def compile_to_asm(
    source: Path,
    cflags: list[str],
    asm_path: Path,
    compiler: str = "g++",
) -> Path:
    """
    Compile one C++ source to assembly.

    ``-shared`` is dropped from `cflags`; everything else is passed as
    given, followed by the include path of the source's folder.

    Parameters
    ----------
    source
        The ``.cpp`` file.
    cflags
        Compiler flags.
    asm_path
        Where the assembly is written.
    compiler
        C++ compiler.

    Returns
    -------
    asm_path
        `asm_path`, for chaining.
    """
    command = [compiler, *(flag for flag in cflags if flag != "-shared")]
    command += ["-I", str(source.parent), "-S", "-o", str(asm_path)]
    command.append(str(source))
    result = subprocess.run(
        command, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        sys.exit(f"{' '.join(command)}\nfailed:\n{result.stderr}")
    return asm_path
