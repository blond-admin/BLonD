// Copyright CERN. This software is distributed under the
// terms of the GNU General Public Licence version 3 (GPL Version 3),
// copied verbatim in the file LICENSE.txt.
// In applying this licence, CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization or
// submit itself to any jurisdiction.
// Project website: http://blond.web.cern.ch/

// Region markers for llvm-mca, the LLVM machine-code throughput analyser.
//
// BLOND_MCA_BEGIN(name) / BLOND_MCA_END(name) bracket a code region. With
// -DBLOND_MCA_MARKERS they emit the assembly comments
// `# LLVM-MCA-BEGIN name` / `# LLVM-MCA-END name`, which
// dev_tools/performance_blond3/mca_compare.py cuts out of the compiler's
// assembly and hands to llvm-mca. Without the define they expand to nothing,
// so production builds are unaffected.
//
// BLOND_MCA_BEGIN_LANES(name, lanes) / BLOND_MCA_END_LANES(name, lanes) do
// the same for a region that handles `lanes` elements per iteration, e.g.
// the B poles of a PoleBlock<B>. `lanes` must be a compile-time integer
// constant; the region is named `name_x<lanes>`, so every template
// instantiation gets its own name, which survives inlining, and the
// analysis can normalize by it.
//
// The markers are extended asm with no outputs and no clobbers, so the
// compiler keeps values in registers across them and may move independent
// instructions past them; a region is approximate at its edges. A "memory"
// clobber would pin the region exactly, but it forces every value the
// compiler keeps in a register back to memory at both markers and so
// distorts the code being measured. Being volatile, the markers still are
// a scheduling barrier, which can reorder code around them; mca_compare.py
// compiles with and without them and reports any difference.
//
// The `#` comment syntax is the one of x86 assemblers.

#ifndef BLOND_MCA_MARKERS_H_
#define BLOND_MCA_MARKERS_H_

#ifdef BLOND_MCA_MARKERS
#define BLOND_MCA_BEGIN(name) __asm__ volatile("# LLVM-MCA-BEGIN " #name::)
#define BLOND_MCA_END(name) __asm__ volatile("# LLVM-MCA-END " #name::)
// `%c0` prints the constant operand without the `$` of an immediate.
#define BLOND_MCA_BEGIN_LANES(name, lanes)                                     \
  __asm__ volatile("# LLVM-MCA-BEGIN " #name "_x%c0" ::"i"(lanes))
#define BLOND_MCA_END_LANES(name, lanes)                                       \
  __asm__ volatile("# LLVM-MCA-END " #name "_x%c0" ::"i"(lanes))
#else
#define BLOND_MCA_BEGIN(name)
#define BLOND_MCA_END(name)
#define BLOND_MCA_BEGIN_LANES(name, lanes)
#define BLOND_MCA_END_LANES(name, lanes)
#endif

#endif // BLOND_MCA_MARKERS_H_
