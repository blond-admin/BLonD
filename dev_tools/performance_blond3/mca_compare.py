# Copyright CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENSE.txt.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

r"""
Compare the llvm-mca throughput of a marked C++ region in two variants.

Compiles one C++ backend source (default ``poles.cpp``) twice, as a
baseline and a candidate variant. A variant is the source folder at a git
revision (or the working tree, ``WORKTREE``) plus extra flags appended to
the real build flags of `blond.core.backends.cpp.compile.get_cflags`. Both
are built with ``-DBLOND_MCA_MARKERS``, which turns the
``BLOND_MCA_BEGIN(name)`` / ``BLOND_MCA_END(name)`` macros of
``mca_markers.h`` into assembly comments. Every region is cut out (see
below) and handed to ``llvm-mca`` for each ``--cpu`` (default: ``native``
and ``znver4``). A region placed with ``BLOND_MCA_BEGIN_LANES(name, B)``
is named ``name_x<B>``, one per template instantiation; the report gives
cycles per region iteration, cycles per lane (divided by ``B``, the poles
a ``PoleBlock<B>`` handles, so cycles per pole per bin), and the
baseline/candidate ratio. When the compiler duplicates a region, the
largest copy is analysed. Both revisions must contain the markers.

Examples, run from the repository root. The single-core build without
and with ``-fopenmp-simd``::

    python dev_tools/performance_blond3/mca_compare.py \
        --baseline WORKTREE --baseline-flags=-fno-openmp-simd

A committed revision against the working tree, OpenMP build flags::

    python dev_tools/performance_blond3/mca_compare.py \
        --baseline <rev> --parallel

Branches in a region
--------------------
``llvm-mca`` analyses straight-line code: it runs the given instructions
in text order, every iteration, and never takes a branch. The per-bin
region of ``poles.cpp`` has branches, so the region is first rebuilt from
the function's control flow and its cold blocks are dropped:

* the region is every basic block on a path from the BEGIN to the END
  marker that does not pass the BEGIN marker again. This, not the text
  between the markers, is what is analysed: after inlining the compiler
  places other code between the markers, and puts hot blocks of the
  region elsewhere (in ``poles.cpp``, the zero-step exit of ``advance``);
* a block containing a ``call`` is cold (in ``poles.cpp`` the libm
  ``exp``/``sincos`` of an arbitrary step, once per bunch gap); so is a
  block all of whose successors in the region are cold (the spills
  before such a call), or all of whose predecessors are (the reloads
  after it).

The kept blocks are analysed once each, in text order. Their branch
instructions stay in, so their dispatch cost is counted, but they are
never taken, and each loop body is counted once however often it runs.
For ``poles.cpp`` at this revision, the kept code of the 16-, 8- and
4-pole blocks is one pass through the inner ``while`` (a one-bin decay
and an injection), both exits of the ``advance`` after it (a one-bin
decay and the zero-step exit) and the read-out. In a bunch a bin needs
only the first decay, so the absolute cycles over-estimate a steady-state
bin by about one decay. In the 1- and 2-pole blocks GCC unrolls the inner
``while``, so their kept code counts the unrolled copies too and is not a
per-bin cost. The baseline/candidate ratio of the larger blocks is the
robust output; read the absolute numbers as an upper bound.
``--show-blocks`` prints every block and whether it was kept.

The model has all data in L1, no frequency changes and perfect branch
prediction. It cannot see memory bandwidth, and it models the cpu named
by ``-mcpu``, not the one the code was compiled for (``-march=native``).
It is also optimistic about values that round-trip through memory from
one bin to the next (the pole states, at this revision): measured, the
candidate's 16-pole block takes about 1.1 ns per pole per bin, the
model's 2.9 cycles per pole per bin would be about 0.65 ns.

Markers check
-------------
Each variant is also compiled without the markers, and the per-function
instruction streams are compared (labels ignored). ``identical code``
means the markers did not change the code being measured. Otherwise the
instruction counts and the mnemonics added and removed are printed; the
markers are ``asm volatile`` and so a scheduling barrier, which can
reorder and rename registers around them.

``llvm-mca`` is not a BLonD dependency. Point ``BLOND_LLVM_MCA`` at the
binary, or have it on ``PATH``.
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from cpp_variants import (
    WORKTREE,
    Variant,
    compile_to_asm,
    export_cpp_sources,
    resolve_revision,
)
from vector_width_mca import cycles_per_iteration, find_llvm_mca

from blond.core.backends.cpp.compile import get_cflags

_FUNCTION_LABEL = re.compile(r"^([A-Za-z_][\w.$]*):$")
_LOCAL_LABEL = re.compile(r"^(\.L\w+):$")
_JUMP = re.compile(r"^(j[a-z]+)\s+(\S+)$")
_BEGIN = re.compile(r"LLVM-MCA-BEGIN\s+(\S+)")
_END = re.compile(r"LLVM-MCA-END\s+(\S+)")


@dataclasses.dataclass
class Block:
    """
    A basic block of a function's assembly.

    Attributes
    ----------
    index
        Position in the function, in text order.
    labels
        Local labels the block starts at.
    instructions
        The instructions, as written in the assembly.
    begins
        Name of the region whose BEGIN marker opens this block, or None.
    ends
        Name of the region whose END marker closes this block, or None.
    successors
        Indices of the blocks control can pass to.
    predecessors
        Indices of the blocks control can come from.
    cold
        Whether the block is dropped from the analysis.
    """

    index: int
    labels: list[str] = dataclasses.field(default_factory=list)
    instructions: list[str] = dataclasses.field(default_factory=list)
    begins: str | None = None
    ends: str | None = None
    successors: set[int] = dataclasses.field(default_factory=set)
    predecessors: set[int] = dataclasses.field(default_factory=set)
    cold: bool = False


@dataclasses.dataclass
class Region:
    """
    One copy of a marked region and its analysis.

    Attributes
    ----------
    name
        Full region name, ``name_x<lanes>`` for a lane-aware marker.
    function
        Demangled name of the enclosing function.
    lanes
        Elements one iteration handles: the ``_x<lanes>`` suffix of the
        name, else the first integer template argument of the function,
        else 1.
    blocks
        The blocks on a path from the BEGIN to the END marker, in text
        order.
    """

    name: str
    function: str
    lanes: int
    blocks: list[Block]

    @property
    def kept(self) -> list[str]:
        """Instructions of the blocks that are not cold."""
        return [
            line
            for block in self.blocks
            if not block.cold
            for line in block.instructions
        ]

    @property
    def n_instructions(self) -> int:
        """Instruction count of the whole region."""
        return sum(len(block.instructions) for block in self.blocks)


def _statement(line: str) -> str | None:
    """Return an instruction or label of an assembly line, else None."""
    text = line.split("#", 1)[0].strip()
    if not text or (text.startswith(".") and not _LOCAL_LABEL.match(text)):
        return None
    return text


def _functions(asm: str) -> dict[str, list[str]]:
    """Split assembly into its functions, keyed by mangled name."""
    functions: dict[str, list[str]] = {}
    current = None
    for line in asm.split("\n"):
        match = _FUNCTION_LABEL.match(line.strip())
        if match and not line.startswith((" ", "\t", ".")):
            current = match.group(1)
            functions[current] = []
        elif current is not None:
            functions[current].append(line)
    return functions


def _demangle(names: list[str]) -> dict[str, str]:
    """Demangle C++ symbol names with ``c++filt``."""
    try:
        result = subprocess.run(
            ["c++filt"],
            input="\n".join(names),
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return {name: name for name in names}
    return dict(zip(names, result.stdout.split("\n"), strict=False))


def _lanes(demangled: str) -> int:
    """Return the first integer template argument, else 1."""
    match = re.search(r"<(\d+)>", demangled)
    return int(match.group(1)) if match else 1


def function_blocks(lines: list[str]) -> list[Block]:
    """
    Cut a function's assembly into basic blocks and link them.

    A block starts at a local label, after a jump or return, and at a
    BEGIN marker; it ends after a jump or return and at an END marker.
    A jump to a label outside the function (e.g. into its ``.cold``
    part) is not linked.

    Parameters
    ----------
    lines
        Assembly lines of one function.

    Returns
    -------
    blocks
        The blocks in text order, with successors and predecessors set.
    """
    blocks = [Block(index=0)]

    def start_block() -> Block:
        if blocks[-1].instructions or blocks[-1].ends:
            blocks.append(Block(index=len(blocks)))
        return blocks[-1]

    for line in lines:
        begin = _BEGIN.search(line)
        end = _END.search(line)
        if begin:
            block = start_block()
            if block.labels or block.begins:
                block = Block(index=len(blocks))
                blocks.append(block)
            block.begins = begin.group(1)
            continue
        if end:
            blocks[-1].ends = end.group(1)
            continue
        statement = _statement(line)
        if statement is None:
            continue
        label = _LOCAL_LABEL.match(statement)
        if label:
            start_block().labels.append(label.group(1))
            continue
        block = blocks[-1]
        if block.ends:
            block = Block(index=len(blocks))
            blocks.append(block)
        block.instructions.append(statement)
        if _JUMP.match(statement) or statement.startswith("ret"):
            blocks.append(Block(index=len(blocks)))

    _link(blocks)
    return blocks


def _link(blocks: list[Block]) -> None:
    """Set the successors and predecessors of `blocks`."""
    index_of = {
        label: block.index for block in blocks for label in block.labels
    }
    for block in blocks:
        last = block.instructions[-1] if block.instructions else ""
        jump = _JUMP.match(last)
        if jump and jump.group(2) in index_of:
            block.successors.add(index_of[jump.group(2)])
        unconditional = last.startswith("ret") or (
            jump is not None and jump.group(1) == "jmp"
        )
        if not unconditional and block.index + 1 < len(blocks):
            block.successors.add(block.index + 1)
    for block in blocks:
        for successor in block.successors:
            blocks[successor].predecessors.add(block.index)


def region_blocks(blocks: list[Block], begin: Block) -> list[Block]:
    """
    Return the blocks on a path from `begin` to its END marker.

    The region is defined by control flow, not by text: a block counts
    when some path from the BEGIN marker reaches the END marker through
    it without passing the BEGIN marker again. Code the compiler placed
    between the markers but that belongs elsewhere (after inlining) is
    excluded, and hot code it placed outside the markers is included.

    Parameters
    ----------
    blocks
        All blocks of the function.
    begin
        The block the BEGIN marker opens.

    Returns
    -------
    region
        The blocks of the region, in text order.
    """
    name = begin.begins
    forward = {begin.index}
    stack = [begin.index]
    while stack:
        block = blocks[stack.pop()]
        if block.ends == name:
            continue
        for successor in block.successors:
            if successor not in forward and blocks[successor].begins != name:
                forward.add(successor)
                stack.append(successor)
    ends = [i for i in forward if blocks[i].ends == name]
    backward = set(ends)
    stack = list(ends)
    while stack:
        index = stack.pop()
        if index == begin.index:
            continue
        for predecessor in blocks[index].predecessors:
            if predecessor in forward and predecessor not in backward:
                backward.add(predecessor)
                stack.append(predecessor)
    return [blocks[i] for i in sorted(forward & backward)]


def mark_cold(region: list[Block]) -> None:
    """
    Mark the blocks of a region that a typical iteration does not run.

    A block containing a ``call`` is cold. So is a block all of whose
    successors in the region are cold (the spills before a call), and
    a block all of whose predecessors in the region are cold (the
    reloads after one). The blocks of the markers themselves are never
    cold.

    Parameters
    ----------
    region
        As returned by `region_blocks`; their ``cold`` flags are set.
    """
    members = {block.index: block for block in region}
    for block in region:
        block.cold = any(
            line.startswith("call") for line in block.instructions
        )
    changed = True
    while changed:
        changed = False
        for block in region:
            if block.cold or block.begins or block.ends:
                continue
            successors = [members[i] for i in block.successors if i in members]
            predecessors = [
                members[i] for i in block.predecessors if i in members
            ]
            if (successors and all(b.cold for b in successors)) or (
                predecessors and all(b.cold for b in predecessors)
            ):
                block.cold = True
                changed = True


def find_regions(asm: str, name: str) -> list[Region]:
    """
    Return every copy of region `name` in `asm`.

    Both ``BLOND_MCA_BEGIN(name)`` and ``BLOND_MCA_BEGIN_LANES(name, n)``
    regions are found; the second are named ``name_x<n>``.

    Parameters
    ----------
    asm
        Assembly text.
    name
        Region name given to the marker macros.

    Returns
    -------
    regions
        The analysed regions, in assembly order.
    """
    full_name = re.compile(re.escape(name) + r"(?:_x(\d+))?")
    found: list[tuple[str, str, int | None, list[Block]]] = []
    for symbol, lines in _functions(asm).items():
        blocks = function_blocks(lines)
        for block in blocks:
            match = full_name.fullmatch(block.begins or "")
            if not match:
                continue
            region = region_blocks(blocks, block)
            if not any(member.ends == block.begins for member in region):
                sys.exit(f"{symbol}: {block.begins} never reaches its END")
            lanes = int(match.group(1)) if match.group(1) else None
            found.append((symbol, block.begins, lanes, region))
    demangled = _demangle([entry[0] for entry in found])
    regions = []
    for symbol, region_name, named_lanes, region in found:
        mark_cold(region)
        function = demangled.get(symbol, symbol)
        lanes = named_lanes if named_lanes is not None else _lanes(function)
        regions.append(Region(region_name, function, lanes, region))
    return regions


def main_copies(regions: list[Region]) -> dict[str, tuple[Region, int]]:
    """
    Return the largest copy of every region name.

    The compiler can duplicate a region (tail duplication, a hot/cold
    split into a ``.cold`` function). The largest copy is taken to be
    the region's main body.

    Parameters
    ----------
    regions
        As returned by `find_regions`.

    Returns
    -------
    copies
        Per region name, its largest copy and how many other copies
        were ignored.
    """
    copies: dict[str, tuple[Region, int]] = {}
    for region in regions:
        if region.name not in copies:
            copies[region.name] = (region, 0)
            continue
        best, ignored = copies[region.name]
        if region.n_instructions > best.n_instructions:
            best = region
        copies[region.name] = (best, ignored + 1)
    return copies


def instruction_streams(asm: str) -> dict[str, list[str]]:
    """
    Return the instructions of every function, labels made anonymous.

    Parameters
    ----------
    asm
        Assembly text.

    Returns
    -------
    streams
        Instructions per mangled function name.
    """
    streams = {}
    for symbol, lines in _functions(asm).items():
        stream = []
        for line in lines:
            statement = _statement(line)
            if statement and not _LOCAL_LABEL.match(statement):
                stream.append(re.sub(r"\.L\w+", ".L", statement))
        streams[symbol] = stream
    return streams


def _print_blocks(region: Region) -> None:
    members = {block.index for block in region.blocks}
    for block in region.blocks:
        state = "cold" if block.cold else "kept"
        notes = []
        if block.begins:
            notes.append(f"BEGIN {block.begins}")
        if block.ends:
            notes.append(f"END {block.ends}")
        successors = sorted(i for i in block.successors if i in members)
        print(
            f"    block {block.index:3d} {','.join(block.labels):8} {state} "
            f"{len(block.instructions):3d} instr -> {successors} "
            f"{', '.join(notes)}"
        )
        for line in block.instructions:
            print(f"        {line}")


def _marker_check(marked: str, plain: str) -> str:
    """Describe how the markers changed the generated code."""
    streams_marked = instruction_streams(marked)
    streams_plain = instruction_streams(plain)
    differing = [
        symbol
        for symbol in streams_plain
        if streams_plain[symbol] != streams_marked.get(symbol)
    ]
    if not differing:
        return "identical code"
    parts = []
    for symbol in differing:
        before = streams_plain[symbol]
        after = streams_marked.get(symbol, [])
        mnemonics_before = Counter(line.split()[0] for line in before)
        mnemonics_after = Counter(line.split()[0] for line in after)
        added = sum((mnemonics_after - mnemonics_before).values())
        removed = sum((mnemonics_before - mnemonics_after).values())
        parts.append(
            f"{symbol[:40]}: {len(before)}->{len(after)} instr, "
            f"+{added}/-{removed} by mnemonic, rest reordered/renamed"
        )
    return "; ".join(parts)


def _compile_variant(
    variant: Variant,
    source_name: str,
    parallel: bool,
    work_dir: Path,
    compiler: str,
) -> tuple[str, str]:
    """Return the marker and plain assembly of one variant."""
    variant_dir = work_dir / variant.label
    cpp_dir = export_cpp_sources(variant.revision, variant_dir)
    cflags = get_cflags(parallel=parallel, flags=variant.flags)
    source = cpp_dir / source_name
    marked = compile_to_asm(
        source,
        [*cflags, "-DBLOND_MCA_MARKERS"],
        variant_dir / "marked.s",
        compiler,
    )
    plain = compile_to_asm(source, cflags, variant_dir / "plain.s", compiler)
    return marked.read_text(), plain.read_text()


def main() -> None:
    """Compare the region throughput of two variants."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--source", default="poles.cpp")
    parser.add_argument("--region", default="pole_block_bin")
    parser.add_argument(
        "--baseline",
        default=WORKTREE,
        help=f"Git revision, or {WORKTREE} (default).",
    )
    parser.add_argument("--baseline-flags", default="")
    parser.add_argument(
        "--candidate",
        default=WORKTREE,
        help=f"Git revision, or {WORKTREE} (default).",
    )
    parser.add_argument("--candidate-flags", default="")
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Use the OpenMP library's flags instead of the single-core "
        "library's.",
    )
    parser.add_argument(
        "--cpu",
        action="append",
        help="-mcpu for llvm-mca; repeatable. Default: native and znver4.",
    )
    parser.add_argument("--compiler", default="g++")
    parser.add_argument(
        "--show-blocks",
        action="store_true",
        help="Print the basic blocks of every region and whether they "
        "were kept.",
    )
    args = parser.parse_args()
    cpus = args.cpu or ["native", "znver4"]
    mca = find_llvm_mca()

    variants = [
        Variant(
            "baseline", resolve_revision(args.baseline), args.baseline_flags
        ),
        Variant(
            "candidate",
            resolve_revision(args.candidate),
            args.candidate_flags,
        ),
    ]
    style = "OpenMP" if args.parallel else "single-core"
    print(f"{args.source}, region {args.region}, {style} build flags")

    regions: dict[str, dict[str, Region]] = {}
    with tempfile.TemporaryDirectory() as work:
        for variant in variants:
            marked, plain = _compile_variant(
                variant,
                args.source,
                args.parallel,
                Path(work),
                args.compiler,
            )
            found = find_regions(marked, args.region)
            if not found:
                sys.exit(
                    f"Region {args.region} not found in {variant.describe()}."
                    " Does that revision have the BLOND_MCA markers?"
                )
            copies = main_copies(found)
            regions[variant.label] = {
                key: region for key, (region, _) in copies.items()
            }
            print(
                f"  {variant.describe()}\n"
                f"    markers vs plain: {_marker_check(marked, plain)}"
            )
            for key, (region, ignored) in sorted(copies.items()):
                if ignored or region.function.endswith(".cold"):
                    print(
                        f"    {key}: analysed the copy in "
                        f"{region.function[:50]}, ignored {ignored} other"
                    )

    keys = [key for key in regions["baseline"] if key in regions["candidate"]]
    for label, by_key in regions.items():
        missing = sorted(set(by_key) - set(keys))
        if missing:
            print(f"  only in {label}: {', '.join(missing)}")
    keys.sort(key=lambda key: (-regions["baseline"][key].lanes, key))
    if args.show_blocks:
        for label, by_key in regions.items():
            for key in keys:
                region = by_key[key]
                print(f"\n{label}: {key} in {region.function}")
                _print_blocks(region)
        print()

    header = (
        f"{'cpu':8} {'region':22} {'lanes':>5} {'instr kept/all':>15} "
        f"{'cyc/iter':>17} {'cyc/lane':>15} {'speedup':>8}"
    )
    print("\nbaseline -> candidate; cyc/lane = cycles per pole per bin")
    print(header)
    for cpu in cpus:
        for key in keys:
            base = regions["baseline"][key]
            cand = regions["candidate"][key]
            cycles = [
                cycles_per_iteration(mca, region.kept, cpu)
                for region in (base, cand)
            ]
            if None in cycles:
                print(f"{cpu:8} {key:22} llvm-mca gave no cycles")
                continue
            per_lane = [
                cycles[0] / base.lanes,
                cycles[1] / cand.lanes,
            ]
            print(
                f"{cpu:8} {key:22} {base.lanes:5d} "
                f"{len(base.kept):3d}/{base.n_instructions:3d}->"
                f"{len(cand.kept):3d}/{cand.n_instructions:3d} "
                f"{cycles[0]:7.1f} -> {cycles[1]:7.1f} "
                f"{per_lane[0]:6.2f} -> {per_lane[1]:6.2f} "
                f"{per_lane[0] / per_lane[1]:7.2f}x"
            )


if __name__ == "__main__":  # pragma: no cover
    main()
