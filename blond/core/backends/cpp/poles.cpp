// Copyright CERN. This software is distributed under the
// terms of the GNU General Public Licence version 3 (GPL Version 3),
// copied verbatim in the file LICENSE.txt.
// In applying this licence, CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization or
// submit itself to any jurisdiction.
// Project website: http://blond.web.cern.ch/

// C++ implementation of the far field of a pole-residue (vector fitting)
// wake, parallelized with OpenMP over poles and vectorized over blocks of
// poles within each thread. Mirrors
// `PythonSpecials.wake_from_pole_residue`; see
// `Specials.wake_from_pole_residue` in blond/core/backends/backend.py for
// the contract.
//
// Every decision of the recursion (which bins enter the state before a
// read-out, how far the clock moves, whether a step is one bin) depends
// only on the time axis, never on the pole. `StepStream` therefore
// replays the clock of the reference and writes it down as a stream of
// steps: decay the states, add a charge, maybe read out. Every block of
// poles then runs that stream with its states in vector registers. A
// step of one bin uses the block's one-bin decay; any other step length
// is tabulated once per block, exactly.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

#include "blond_common.h"
#include "mca_markers.h"
#include "openmp.h"

// BLOND_OPAQUE(x) hides how `x` was computed from the optimizer, so
// -ffast-math cannot reassociate the arithmetic around it. It emits no
// instruction; "v" is any SSE/AVX register.
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#define BLOND_OPAQUE(x) __asm__("" : "+v"(x))
#else
#define BLOND_OPAQUE(x)
#endif

#if defined(__GNUC__)
#define BLOND_NOINLINE __attribute__((noinline))
#define BLOND_LIKELY(x) __builtin_expect(!!(x), 1)
#elif defined(_MSC_VER)
#define BLOND_NOINLINE __declspec(noinline)
#define BLOND_LIKELY(x) (x)
#else
#define BLOND_NOINLINE
#define BLOND_LIKELY(x) (x)
#endif

namespace {

// Lanes of one vector register, and poles per block. A block keeps its
// states, one-bin decays, read-out weights and injections in registers:
// 7 vectors per `kLanes` poles, plus temporaries; 32 poles use the 32
// registers of AVX-512, 16 poles the 16 of AVX2 or SSE. The lanes are
// 256 bits wide also with AVX-512: on an i5-11500 (one 512-bit FMA port,
// two 256-bit ones) 4 lanes x 32 poles ran 1-9% faster than 8 x 32 from
// 16 to 1000 poles, and 8 x 64 won only at 1000 poles (4%). With AVX2,
// blocks of 16 poles beat 8 and 32 (measured with -march=haswell on the
// same CPU). Both can be set from the command line, e.g.
//     blond-compile-cpp --flags="-DBLOND_POLE_LANES=8 -DBLOND_POLE_BLOCK=64"
// for 512-bit vectors, where two 512-bit FMA ports may make them pay.
// Compilers without GCC's vector extensions get plain scalars.
#if defined(__GNUC__)
#if defined(BLOND_POLE_LANES)
const int kLanes = BLOND_POLE_LANES;
#elif defined(__AVX__)
const int kLanes = 32 / static_cast<int>(sizeof(real_t));
#else
const int kLanes = 16 / static_cast<int>(sizeof(real_t));
#endif
#else
const int kLanes = 1;
#endif

#if defined(BLOND_POLE_BLOCK)
const int kBlockPoles = BLOND_POLE_BLOCK;
#elif defined(__AVX512F__)
const int kBlockPoles = 32;
#else
const int kBlockPoles = 16;
#endif

// Vectors per full block.
const int kBlockVectors = kBlockPoles / kLanes;
static_assert(kBlockPoles % kLanes == 0 && kBlockVectors > 0,
              "BLOND_POLE_BLOCK must be a multiple of BLOND_POLE_LANES");
static_assert((kBlockVectors & (kBlockVectors - 1)) == 0,
              "BLOND_POLE_BLOCK / BLOND_POLE_LANES must be a power of 2");

// `W` reals in one vector register (GCC and Clang vector extension).
template <int W> struct LaneVector {
#if defined(__GNUC__)
  typedef real_t type __attribute__((vector_size(W * sizeof(real_t))));
#endif
};
template <> struct LaneVector<1> {
  typedef real_t type;
};

// Sum of the `W` lanes of `v`, by halving: one extract and one add per
// halving, no round trip through memory.
template <int W> struct LaneSum {
  static real_t of(const typename LaneVector<W>::type &v) {
    typedef typename LaneVector<W / 2>::type half;
    half low;
    half high;
    std::memcpy(&low, &v, sizeof(half));
    std::memcpy(&high, reinterpret_cast<const char *>(&v) + sizeof(half),
                sizeof(half));
    return LaneSum<W / 2>::of(low + high);
  }
};
template <> struct LaneSum<1> {
  static real_t of(const real_t &v) { return v; }
};

// A vector (or scalar) of type T with every lane `x`.
template <class T> inline T splat(const real_t x) { return T() + x; }

// Complex exponential: exp(a + bi) = exp(a) * (cos(b) + i*sin(b))
inline void fast_cexp(const real_t re, const real_t im, real_t &out_re,
                      real_t &out_im) {
  const real_t cmplx_res = FAST_EXP(re);
  out_re = cmplx_res * FAST_COS(im);
  out_im = cmplx_res * FAST_SIN(im);
}

// Complex exponential for an arbitrary step. The fast sine and cosine
// lose accuracy above ~1e8 rad and overflow their quadrant above ~1.7e9
// rad, which a lag of many RF periods reaches; such steps are rare.
inline void exact_cexp(const real_t re, const real_t im, real_t &out_re,
                       real_t &out_im) {
  const real_t cmplx_res = std::exp(re);
  out_re = cmplx_res * std::cos(im);
  out_im = cmplx_res * std::sin(im);
}

// Arguments shared by every block of one call.
struct PoleKernelArgs {
  const real_t *profile_time;
  const real_t *profile;
  real_t carried_charge;
  bool carried_is_counterrotating;
  real_t state_lag_dt;
  real_t carried_lag_dt;
  const real_t *poles;
  const real_t *residues;
  bool is_counterrotating_beam;
  const real_t *counterrotating_pole_signs;
  real_t factor;
  real_t bin_dt;
  real_t *states;
  int n_bins;
};

// Index of the real part of complex element `i` in an interleaved array.
inline std::size_t re_index(const int i) {
  return static_cast<std::size_t>(2) * static_cast<std::size_t>(i);
}

// Kinds of step. `kOneBin` decays by the block's one-bin decay, kept in
// registers; `kIdentity` does not decay (a step within the tolerance);
// kinds from `kFirstTabulated` on are other step lengths, tabulated per
// block the first time they come; `kExact` is a step of its own, decayed
// exactly; `kCarried` adds the carried charge.
const int kOneBin = 0;
const int kIdentity = 1;
const int kFirstTabulated = 2;
// Kinds tabulated at most, the identity and one bin included. A grid of
// bunches needs one per distinct bunch spacing, plus the steps at the
// start and the end of a call; an irregular grid with more decays the
// rest exactly, step by step.
const int kMaxKinds = 32;
const int kExact = kMaxKinds;
const int kCarried = kMaxKinds + 1;

// One step of the recursion: decay every state by its pole over the
// step, add `charge` (times the pole's injection), then, if `read`, add
// the read-out to the next bin's voltage. `kCarried` instead adds the
// carried charge, decayed over `delta`.
struct Step {
  // Profile value of the bin that enters, 0 if none.
  real_t charge;
  // A tabulated kind: the step minus the kind's step. `kExact`: the step
  // itself. `kCarried`: the age of the carried charge. Otherwise 0.
  real_t delta;
  int kind;
  int read;
};

// Steps per chunk: every block of a thread runs one chunk before the next
// is written, so the chunk and its part of the voltage stay in L1.
const int kChunkSteps = 512;
// Room a chunk keeps for one more bin to enter (1 step) and for the end
// of a bin (a decay to the read time, or a step to read at, and the two
// steps of the carried charge).
const int kChunkReserve = 4;

// |z|^4 / 24 < 5e-18 for |z| <= kTaylorLimit; see `StepStream`.
const real_t kTaylorLimit = real_t(1e-4);

// The steps of one call.
//
// `replay` replays the clock of `PythonSpecials.wake_from_pole_residue`
// along the time axis, with the arithmetic and the comparisons of the
// reference, so its decisions are the same, and hands every step to a
// sink: `step(kind, delta, charge)` to decay and add a charge, `read()`
// to read out the next bin. A sink can stop the replay when it is
// `full()`; the next call resumes it.
//
// A step of one bin and one within the tolerance (no step) need nothing
// per pole. Any other length becomes a kind, and every block tabulates
// exp(p * length) once per kind. Lengths that differ by at most 1e-7
// bin share a kind; a step of the kind's length + delta is
// corrected by exp(p * delta), a third-order Taylor series. Only rounding
// of the time axis makes such steps differ (~1e-9 bin on a long sparse
// grid), so |p * delta| is tiny and the series exact to double
// precision; a pole for which it is not (|p delta| > `kTaylorLimit`)
// decays the step exactly.
//
// Every thread replays the clock itself: the replay is cheap, and the
// threads need not wait for each other.
class StepStream {
public:
  explicit StepStream(const PoleKernelArgs &args)
      : args_(args), clock_(-real_t(2) * args.bin_dt - args.state_lag_dt),
        bin_i_(0), next_bin_(0), n_kinds_(kFirstTabulated), done_(false) {
    kind_step_[kOneBin] = args.bin_dt;
    kind_step_[kIdentity] = 0;
  }

  // Length of the steps of a tabulated kind.
  real_t kind_step(const int kind) const { return kind_step_[kind]; }

  // Whether every step has been replayed.
  bool done() const { return done_; }

  // Replay the steps into `sink` until it is full or the call ends.
  template <class Sink> void replay(Sink &sink) {
    const real_t *__restrict__ profile_time = args_.profile_time;
    const real_t *__restrict__ profile = args_.profile;
    const int n_bins = args_.n_bins;
    const real_t bin_dt = args_.bin_dt;
    // Times relative to the first bin. A bin is read out two bins behind
    // its own time.
    const real_t t_0 = profile_time[0];
    const real_t read_lag = real_t(2) * bin_dt;
    const real_t tolerance = real_t(1e-6) * bin_dt;
    Clock clock = {clock_, tolerance, bin_dt};
    int bin_i = bin_i_;
    int next_bin = next_bin_;
    for (; bin_i < n_bins; bin_i++) {
      const real_t read_time = relative(profile_time[bin_i], t_0) - read_lag;
      // every bin but the last enters the state when it is due
      while (next_bin < n_bins - 1 &&
             relative(profile_time[next_bin], t_0) <= read_time + tolerance) {
        if (sink.full()) {
          save(clock, bin_i, next_bin);
          return;
        }
        enter(sink, clock, relative(profile_time[next_bin], t_0),
              profile[next_bin]);
        next_bin++;
      }
      decay(sink, clock, read_time);
      sink.read();
      if (bin_i == 0) {
        carried(sink, clock);
      }
      if (sink.full()) {
        save(clock, bin_i + 1, next_bin);
        return;
      }
    }
    // Hand over one bin before the last bin, every other bin in.
    for (; next_bin < n_bins - 1; next_bin++) {
      if (sink.full()) {
        save(clock, bin_i, next_bin);
        return;
      }
      enter(sink, clock, relative(profile_time[next_bin], t_0),
            profile[next_bin]);
    }
    if (!done_) {
      decay(sink, clock, relative(profile_time[n_bins - 1], t_0) - bin_dt);
      done_ = true;
    }
    save(clock, bin_i, next_bin);
  }

private:
  // The clock of the replay, in registers while it runs.
  struct Clock {
    real_t time;
    real_t tolerance;
    real_t bin_dt;
  };

  // `time` - `t_0`, rounded before anything else is added: -ffast-math
  // would otherwise fold t_0 into the other terms, which loses the
  // precision of a time far from zero.
  static real_t relative(const real_t time, const real_t t_0) {
    real_t difference = time - t_0;
    BLOND_OPAQUE(difference);
    return difference;
  }

  // A step's kind and, for a tabulated kind, its delta.
  struct Kind {
    int kind;
    real_t delta;
  };

  void save(const Clock &clock, const int bin_i, const int next_bin) {
    clock_ = clock.time;
    bin_i_ = bin_i;
    next_bin_ = next_bin;
  }

  // The kind of the step from the clock to `to_time`, never backwards;
  // within the tolerance it is `kIdentity` and the clock stays.
  Kind advance(Clock &clock, const real_t to_time) {
    const real_t length = to_time - clock.time;
    if (length <= clock.tolerance) {
      const Kind none = {kIdentity, 0};
      return none;
    }
    clock.time = to_time;
    if (std::fabs(length - clock.bin_dt) <= clock.tolerance) {
      const Kind one_bin = {kOneBin, 0};
      return one_bin;
    }
    return tabulate(length);
  }

  // A bin enters the state at `to_time`: decay to it, add `charge`.
  template <class Sink>
  void enter(Sink &sink, Clock &clock, const real_t to_time,
             const real_t charge) {
    const Kind step = advance(clock, to_time);
    sink.step(step.kind, step.delta, charge);
  }

  // Decay to `to_time`, if that is a step.
  template <class Sink>
  void decay(Sink &sink, Clock &clock, const real_t to_time) {
    const Kind step = advance(clock, to_time);
    if (step.kind != kIdentity) {
      sink.step(step.kind, step.delta, 0);
    }
  }

  // The carried charge enters after the first read-out; older than the
  // clock it is decayed to it, newer it moves the clock.
  template <class Sink> void carried(Sink &sink, Clock &clock) {
    const real_t t_carried = -args_.carried_lag_dt;
    real_t age = 0;
    if (t_carried <= clock.time) {
      age = clock.time - t_carried;
    } else {
      decay(sink, clock, t_carried);
    }
    sink.step(kCarried, age, 0);
  }

  // The kind of a step of `length` other than one bin.
  BLOND_NOINLINE Kind tabulate(const real_t length) {
    const real_t group_tolerance = real_t(1e-7) * args_.bin_dt;
    for (int kind = kFirstTabulated; kind < n_kinds_; kind++) {
      const real_t difference = length - kind_step_[kind];
      if (std::fabs(difference) <= group_tolerance) {
        const Kind tabulated = {kind, difference};
        return tabulated;
      }
    }
    if (n_kinds_ < kMaxKinds) {
      kind_step_[n_kinds_] = length;
      const Kind added = {n_kinds_++, 0};
      return added;
    }
    const Kind exact = {kExact, length};
    return exact;
  }

  const PoleKernelArgs &args_;
  real_t clock_;
  int bin_i_;
  int next_bin_;
  int n_kinds_;
  bool done_;
  real_t kind_step_[kMaxKinds];
};

// The vectors of one block of V * W poles. `run_steps` copies the
// hot ones into registers; the others are read on the rare steps.
template <int V, int W> struct PoleBlock {
  typedef typename LaneVector<W>::type vec;
  vec state_re[V];
  vec state_im[V];
  // exp(p * bin_dt)
  vec decay_re[V];
  vec decay_im[V];
  // The read-out is read_re * state_re + read_im * state_im.
  vec read_re[V];
  vec read_im[V];
  // Added to state_re per unit of profile, and of carried charge.
  vec injection[V];
  vec carried_injection[V];
  vec pole_re[V];
  vec pole_im[V];
  // A rare step: state = state * factor + injection * charge + addend.
  vec factor_re[V];
  vec factor_im[V];
  vec addend_re[V];
  vec addend_im[V];
  // exp(p * kind_step): the real parts of kind k at [2 * k * V], the
  // imaginary parts right after them; kinds below `n_tabulated` are set.
  vec *table;
  int n_tabulated;
  real_t max_abs_pole;
};

// Memory of a block and its table, a multiple of the vector alignment.
template <int V, int W> std::size_t block_bytes() {
  return sizeof(PoleBlock<V, W>) +
         sizeof(typename LaneVector<W>::type) * 2 * kMaxKinds * V;
}

// Place a block and its table at `memory` and load poles [first_pole,
// first_pole + n_poles) into it; lanes past them get a zero pole,
// read-out and injection, so they stay zero.
template <int V, int W>
PoleBlock<V, W> *load_block(const PoleKernelArgs &args, const int first_pole,
                            const int n_poles, char *memory) {
  typedef typename LaneVector<W>::type vec;
  PoleBlock<V, W> &block = *new (memory) PoleBlock<V, W>;
  block.table = reinterpret_cast<vec *>(memory + sizeof(PoleBlock<V, W>));
  const int n_lanes = V * W;
  real_t state_re[V * W] = {};
  real_t state_im[V * W] = {};
  real_t decay_re[V * W] = {};
  real_t decay_im[V * W] = {};
  real_t read_re[V * W] = {};
  real_t read_im[V * W] = {};
  real_t injection[V * W] = {};
  real_t carried_injection[V * W] = {};
  real_t pole_re[V * W] = {};
  real_t pole_im[V * W] = {};
  for (int k = 0; k < n_poles; k++) {
    const std::size_t pole_n = re_index(first_pole + k);
    pole_re[k] = args.poles[pole_n];
    pole_im[k] = args.poles[pole_n + 1];
    state_re[k] = args.states[pole_n];
    state_im[k] = args.states[pole_n + 1];
    // The flip is applied to both the injection and the read-out, so a
    // beam's own wake never flips; a charge carried from the other beam
    // keeps that beam's flip.
    const bool flipped =
        args.counterrotating_pole_signs[first_pole + k] == real_t(-1);
    const real_t flip = (args.is_counterrotating_beam && flipped) ? -1 : 1;
    const real_t carried_flip =
        (args.carried_is_counterrotating && flipped) ? -1 : 1;
    read_re[k] = flip * args.residues[pole_n];
    read_im[k] = -flip * args.residues[pole_n + 1];
    // A complex pole stands in for its unstored conjugate partner.
    const real_t pair = (pole_im[k] == real_t(0)) ? real_t(1) : real_t(2);
    injection[k] = flip * pair * args.factor;
    carried_injection[k] = carried_flip * pair * args.carried_charge;
  }
  // exp(0) = 1 + 0i in the lanes past the poles
  real_t max_abs_pole = 0;
#pragma omp simd reduction(max : max_abs_pole)
  for (int k = 0; k < n_lanes; k++) {
    fast_cexp(pole_re[k] * args.bin_dt, pole_im[k] * args.bin_dt, decay_re[k],
              decay_im[k]);
    const real_t abs_pole =
        std::sqrt(pole_re[k] * pole_re[k] + pole_im[k] * pole_im[k]);
    max_abs_pole = (abs_pole > max_abs_pole) ? abs_pole : max_abs_pole;
  }
  std::memcpy(block.state_re, state_re, sizeof(state_re));
  std::memcpy(block.state_im, state_im, sizeof(state_im));
  std::memcpy(block.decay_re, decay_re, sizeof(decay_re));
  std::memcpy(block.decay_im, decay_im, sizeof(decay_im));
  std::memcpy(block.read_re, read_re, sizeof(read_re));
  std::memcpy(block.read_im, read_im, sizeof(read_im));
  std::memcpy(block.injection, injection, sizeof(injection));
  std::memcpy(block.carried_injection, carried_injection,
              sizeof(carried_injection));
  std::memcpy(block.pole_re, pole_re, sizeof(pole_re));
  std::memcpy(block.pole_im, pole_im, sizeof(pole_im));
  block.max_abs_pole = max_abs_pole;
  for (int v = 0; v < V; v++) {
    block.table[2 * kOneBin * V + v] = block.decay_re[v];
    block.table[(2 * kOneBin + 1) * V + v] = block.decay_im[v];
    block.table[2 * kIdentity * V + v] = splat<vec>(1);
    block.table[(2 * kIdentity + 1) * V + v] = splat<vec>(0);
  }
  block.n_tabulated = kFirstTabulated;
  return &block;
}

// Write the states of poles [first_pole, first_pole + n_poles) back.
template <int V, int W>
void store_block(const PoleKernelArgs &args, const int first_pole,
                 const int n_poles, const PoleBlock<V, W> &block) {
  real_t state_re[V * W];
  real_t state_im[V * W];
  std::memcpy(state_re, block.state_re, sizeof(state_re));
  std::memcpy(state_im, block.state_im, sizeof(state_im));
  for (int k = 0; k < n_poles; k++) {
    const std::size_t pole_n = re_index(first_pole + k);
    args.states[pole_n] = state_re[k];
    args.states[pole_n + 1] = state_im[k];
  }
}

// exp(p * length) of every lane, exactly, to `out_re` and `out_im`.
template <int V, int W>
void exact_decay(const PoleBlock<V, W> &block, const real_t length,
                 typename LaneVector<W>::type *out_re,
                 typename LaneVector<W>::type *out_im) {
  real_t pole_re[V * W];
  real_t pole_im[V * W];
  real_t decay_re[V * W];
  real_t decay_im[V * W];
  std::memcpy(pole_re, block.pole_re, sizeof(pole_re));
  std::memcpy(pole_im, block.pole_im, sizeof(pole_im));
  for (int k = 0; k < V * W; k++) {
    exact_cexp(pole_re[k] * length, pole_im[k] * length, decay_re[k],
               decay_im[k]);
  }
  std::memcpy(out_re, decay_re, sizeof(decay_re));
  std::memcpy(out_im, decay_im, sizeof(decay_im));
}

// Set the block's `factor_*` and `addend_*` for a step that is not one
// bin. Out of line, so that the hot loop saves its registers around it
// only on these rare steps.
template <int V, int W>
BLOND_NOINLINE void prepare_rare_step(PoleBlock<V, W> &block,
                                      const StepStream &stream, const int kind,
                                      const real_t delta) {
  typedef typename LaneVector<W>::type vec;
  for (int v = 0; v < V; v++) {
    block.addend_re[v] = splat<vec>(0);
    block.addend_im[v] = splat<vec>(0);
  }
  if (kind == kCarried) {
    for (int v = 0; v < V; v++) {
      block.factor_re[v] = splat<vec>(1);
      block.factor_im[v] = splat<vec>(0);
    }
    if (delta == real_t(0)) {
      for (int v = 0; v < V; v++) {
        block.addend_re[v] = block.carried_injection[v];
      }
      return;
    }
    exact_decay<V, W>(block, delta, block.addend_re, block.addend_im);
    for (int v = 0; v < V; v++) {
      block.addend_re[v] *= block.carried_injection[v];
      block.addend_im[v] *= block.carried_injection[v];
    }
    return;
  }
  if (kind == kExact) {
    exact_decay<V, W>(block, delta, block.factor_re, block.factor_im);
    return;
  }
  // Kinds are numbered in the order they first come.
  for (; block.n_tabulated <= kind; block.n_tabulated++) {
    const int new_kind = block.n_tabulated;
    exact_decay<V, W>(block, stream.kind_step(new_kind),
                      block.table + 2 * new_kind * V,
                      block.table + (2 * new_kind + 1) * V);
  }
  const vec *table_re = block.table + 2 * kind * V;
  const vec *table_im = block.table + (2 * kind + 1) * V;
  if (delta == real_t(0)) {
    for (int v = 0; v < V; v++) {
      block.factor_re[v] = table_re[v];
      block.factor_im[v] = table_im[v];
    }
    return;
  }
  if (block.max_abs_pole * std::fabs(delta) > kTaylorLimit) {
    // |delta| is far below the kind's length, so their sum is exact
    exact_decay<V, W>(block, stream.kind_step(kind) + delta, block.factor_re,
                      block.factor_im);
    return;
  }
  // exp(p * delta) = 1 + z (1 + z/2 (1 + z/3)), z = p * delta
  const vec one = splat<vec>(1);
  for (int v = 0; v < V; v++) {
    const vec z_re = block.pole_re[v] * delta;
    const vec z_im = block.pole_im[v] * delta;
    vec w_re = one + z_re * (real_t(1) / 3);
    vec w_im = z_im * (real_t(1) / 3);
    vec t_re = z_re * w_re - z_im * w_im;
    vec t_im = z_re * w_im + z_im * w_re;
    w_re = one + t_re * real_t(0.5);
    w_im = t_im * real_t(0.5);
    t_re = z_re * w_re - z_im * w_im;
    t_im = z_re * w_im + z_im * w_re;
    w_re = one + t_re;
    w_im = t_im;
    block.factor_re[v] = table_re[v] * w_re - table_im[v] * w_im;
    block.factor_im[v] = table_re[v] * w_im + table_im[v] * w_re;
  }
}

// state = state * decay + injection * charge
template <class vec>
inline void decay_and_inject(vec &state_re, vec &state_im, const vec &decay_re,
                             const vec &decay_im, const vec &injection,
                             const vec &charge) {
  // Two FMAs on the recursion of state_re: from state_im, 8 cycles of
  // latency instead of the 12 of (re * re - im * im) + injection, which
  // -ffast-math would otherwise reassociate it to. With few poles that
  // latency is the time per bin.
  vec injected = injection * charge;
  BLOND_OPAQUE(injected);
  vec partial = injected - state_im * decay_im;
  BLOND_OPAQUE(partial);
  const vec new_re = state_re * decay_re + partial;
  state_im = state_re * decay_im + state_im * decay_re;
  state_re = new_re;
}

// The read-out of V vectors of states, summed over the lanes.
template <int V, int W>
inline real_t read_out(const typename LaneVector<W>::type *read_re,
                       const typename LaneVector<W>::type *read_im,
                       const typename LaneVector<W>::type *state_re,
                       const typename LaneVector<W>::type *state_im) {
  typename LaneVector<W>::type voltage =
      read_re[0] * state_re[0] + read_im[0] * state_im[0];
  for (int v = 1; v < V; v++) {
    voltage += read_re[v] * state_re[v] + read_im[v] * state_im[v];
  }
  return LaneSum<W>::of(voltage);
}

// A sink of `StepStream::replay` that writes the steps to a chunk, for
// several blocks to run.
struct ChunkSink {
  Step *steps;
  int n_steps;

  bool full() const { return n_steps > kChunkSteps - kChunkReserve; }

  void step(const int kind, const real_t delta, const real_t charge) {
    Step &step = steps[n_steps++];
    step.charge = charge;
    step.delta = delta;
    step.kind = kind;
    step.read = 0;
  }

  // A bin without a step of its own reads after a step that does nothing.
  void read() {
    if (n_steps == 0 || steps[n_steps - 1].read) {
      step(kIdentity, 0, 0);
    }
    steps[n_steps - 1].read = 1;
  }
};

// The hot vectors of a block, in registers while a loop runs.
template <int V, int W> struct BlockRegisters {
  typedef typename LaneVector<W>::type vec;
  vec state_re[V];
  vec state_im[V];
  vec decay_re[V];
  vec decay_im[V];
  vec read_re[V];
  vec read_im[V];
  vec injection[V];

  explicit BlockRegisters(const PoleBlock<V, W> &block) {
    for (int v = 0; v < V; v++) {
      state_re[v] = block.state_re[v];
      state_im[v] = block.state_im[v];
      decay_re[v] = block.decay_re[v];
      decay_im[v] = block.decay_im[v];
      read_re[v] = block.read_re[v];
      read_im[v] = block.read_im[v];
      injection[v] = block.injection[v];
    }
  }

  void save(PoleBlock<V, W> &block) const {
    for (int v = 0; v < V; v++) {
      block.state_re[v] = state_re[v];
      block.state_im[v] = state_im[v];
    }
  }

  // A step of one bin.
  void one_bin(const real_t charge) {
    const vec charges = splat<vec>(charge);
    for (int v = 0; v < V; v++) {
      decay_and_inject(state_re[v], state_im[v], decay_re[v], decay_im[v],
                       injection[v], charges);
    }
  }

  // Any other step; the registers are saved around the call.
  void other(PoleBlock<V, W> &block, const StepStream &stream, const int kind,
             const real_t delta, const real_t charge) {
    prepare_rare_step<V, W>(block, stream, kind, delta);
    const vec charges = splat<vec>(charge);
    for (int v = 0; v < V; v++) {
      decay_and_inject(state_re[v], state_im[v], block.factor_re[v],
                       block.factor_im[v], injection[v], charges);
      state_re[v] += block.addend_re[v];
      state_im[v] += block.addend_im[v];
    }
  }

  real_t read() const {
    return read_out<V, W>(read_re, read_im, state_re, state_im);
  }
};

// Write `voltage` to `*vt`, or add it if `kAdd`.
template <bool kAdd> inline void deposit(real_t *vt, const real_t voltage) {
  if (kAdd) {
    *vt += voltage;
  } else {
    *vt = voltage;
  }
}

// Run steps [first, last) on the block; each read-out is written to (or,
// if `kAdd`, added to) the next element of `vt`. Returns the element
// after the last one written.
//
// The steps of one bin run in an inner loop without a call, so that the
// compiler keeps the states in registers there; the other steps, rare,
// run in the outer loop, where the states are saved around the call.
template <int V, int W, bool kAdd>
real_t *run_steps(PoleBlock<V, W> &block, const StepStream &stream,
                  const Step *first, const Step *last,
                  real_t *__restrict__ vt) {
  BlockRegisters<V, W> registers(block);
  const Step *step = first;
  while (step != last) {
    for (; step != last && BLOND_LIKELY(step->kind == kOneBin); ++step) {
      // one bin of one block, as llvm-mca sees it
      BLOND_MCA_BEGIN_LANES(pole_block_bin, V * W);
      registers.one_bin(step->charge);
      if (BLOND_LIKELY(step->read)) {
        deposit<kAdd>(vt, registers.read());
        vt++;
      }
      BLOND_MCA_END_LANES(pole_block_bin, V * W);
    }
    if (step == last) {
      break;
    }
    registers.other(block, stream, step->kind, step->delta, step->charge);
    if (step->read) {
      deposit<kAdd>(vt, registers.read());
      vt++;
    }
    ++step;
  }
  registers.save(block);
  return vt;
}

// A sink of `StepStream::replay` that runs every step on one block right
// away and writes the read-outs to `vt`: with few poles, the replay and
// the arithmetic overlap.
template <int V, int W> struct BlockSink {
  BlockRegisters<V, W> registers;
  PoleBlock<V, W> &block;
  const StepStream &stream;
  real_t *__restrict__ vt;

  BlockSink(PoleBlock<V, W> &block_, const StepStream &stream_, real_t *vt_)
      : registers(block_), block(block_), stream(stream_), vt(vt_) {}

  bool full() const { return false; }

  void step(const int kind, const real_t delta, const real_t charge) {
    if (BLOND_LIKELY(kind == kOneBin)) {
      registers.one_bin(charge);
    } else {
      registers.other(block, stream, kind, delta, charge);
    }
  }

  void read() {
    deposit<false>(vt, registers.read());
    vt++;
  }
};

// Replay every step onto one block.
template <int V, int W>
BLOND_NOINLINE real_t *replay_on_block(StepStream &stream,
                                       PoleBlock<V, W> &block, real_t *vt) {
  BlockSink<V, W> sink(block, stream, vt);
  stream.replay(sink);
  sink.registers.save(block);
  return sink.vt;
}

// Replay the next chunk of steps.
BLOND_NOINLINE int replay_chunk(StepStream &stream, Step *chunk) {
  ChunkSink sink = {chunk, 0};
  stream.replay(sink);
  return sink.n_steps;
}

// Memory reused by every call on a thread, aligned for `vec`.
char *thread_memory(const std::size_t bytes) {
  static thread_local std::vector<char> memory;
  const std::size_t alignment = 64;
  if (memory.size() < bytes + alignment) {
    memory.resize(bytes + alignment);
  }
  const std::uintptr_t misalignment =
      reinterpret_cast<std::uintptr_t>(memory.data()) % alignment;
  return memory.data() + (misalignment ? alignment - misalignment : 0);
}

// Full block `b` in the memory of `wake_from_pole_range`.
inline PoleBlock<kBlockVectors, kLanes> &full_block(char *memory, const int b) {
  return *reinterpret_cast<PoleBlock<kBlockVectors, kLanes> *>(
      memory + b * block_bytes<kBlockVectors, kLanes>());
}

// The far field of poles [begin, end), written to `vt`: full blocks of
// `kBlockVectors` vectors of `kLanes` lanes, then the rest, if any, in
// one block of `VP` vectors of `WP` lanes.
//
// One block runs the steps as they are replayed. Several blocks run them
// chunk by chunk, every block one chunk before the next is replayed;
// their states wait in memory in between.
template <int VP, int WP>
void wake_from_pole_range(const PoleKernelArgs &args, const int begin,
                          const int end, real_t *__restrict__ vt) {
  const int n_full = (end - begin) / kBlockPoles;
  const int partial_first = begin + n_full * kBlockPoles;
  const int n_partial = end - partial_first;
  const std::size_t full_bytes = block_bytes<kBlockVectors, kLanes>();
  char *memory = thread_memory(n_full * full_bytes + block_bytes<VP, WP>());
  for (int b = 0; b < n_full; b++) {
    load_block<kBlockVectors, kLanes>(args, begin + b * kBlockPoles,
                                      kBlockPoles, memory + b * full_bytes);
  }
  PoleBlock<VP, WP> &partial = *load_block<VP, WP>(
      args, partial_first, n_partial, memory + n_full * full_bytes);
  StepStream stream(args);

  if (n_full + (n_partial > 0) == 1) {
    if (n_full == 1) {
      replay_on_block<kBlockVectors, kLanes>(stream, full_block(memory, 0), vt);
    } else {
      replay_on_block<VP, WP>(stream, partial, vt);
    }
  } else {
    Step chunk[kChunkSteps];
    while (!stream.done()) {
      const int n_steps = replay_chunk(stream, chunk);
      real_t *chunk_end = vt;
      // here n_full >= 1; the first block writes, the others add
      chunk_end = run_steps<kBlockVectors, kLanes, false>(
          full_block(memory, 0), stream, chunk, chunk + n_steps, vt);
      for (int b = 1; b < n_full; b++) {
        run_steps<kBlockVectors, kLanes, true>(full_block(memory, b), stream,
                                               chunk, chunk + n_steps, vt);
      }
      if (n_partial > 0) {
        run_steps<VP, WP, true>(partial, stream, chunk, chunk + n_steps, vt);
      }
      vt = chunk_end;
    }
  }
  for (int b = 0; b < n_full; b++) {
    store_block<kBlockVectors, kLanes>(args, begin + b * kBlockPoles,
                                       kBlockPoles, full_block(memory, b));
  }
  store_block<VP, WP>(args, partial_first, n_partial, partial);
}

// Poles [begin, end) with the smallest partial block, at most V vectors
// of W lanes, that holds the rest: fewer vectors first, then narrower
// ones down to one scalar. Its last vector is padded. With few poles a
// narrow vector is faster: it reads out without summing over lanes.
template <int V, int W> struct PoleRange {
  static void run(const PoleKernelArgs &args, const int begin, const int end,
                  real_t *vt) {
    const int n_rest = (end - begin) % kBlockPoles;
    if (n_rest <= (V / 2) * W) {
      PoleRange<V / 2, W>::run(args, begin, end, vt);
    } else {
      wake_from_pole_range<V, W>(args, begin, end, vt);
    }
  }
};
template <int W> struct PoleRange<1, W> {
  static void run(const PoleKernelArgs &args, const int begin, const int end,
                  real_t *vt) {
    const int n_rest = (end - begin) % kBlockPoles;
    if (n_rest <= W / 2) {
      PoleRange<1, W / 2>::run(args, begin, end, vt);
    } else {
      wake_from_pole_range<1, W>(args, begin, end, vt);
    }
  }
};
template <> struct PoleRange<1, 1> {
  static void run(const PoleKernelArgs &args, const int begin, const int end,
                  real_t *vt) {
    wake_from_pole_range<1, 1>(args, begin, end, vt);
  }
};

} // namespace

/**
 * Far field of a pole-residue wake, one complex state per pole.
 *
 * Parameters: see Specials.wake_from_pole_residue in backend.py.
 *
 * C-side memory layout:
 * - Complex arrays (poles, residues, states) are interleaved
 *   [re0, im0, re1, im1, ...]; states has n_poles elements.
 * - voltage_threaded is n_threads * n_bins, n_threads >=
 *   omp_get_max_threads(); the wrapper asserts this, so the kernel itself
 *   only needs the actual team size.
 *
 * Every thread owns one contiguous, balanced range of poles (at most as
 * many threads work as there are vectors of poles), replays the steps of
 * the time axis itself and runs them on its poles in blocks. A lone
 * thread writes to `voltage` directly.
 */
extern "C" void wake_from_pole_residue(
    const real_t *__restrict__ profile_time, const real_t *__restrict__ profile,
    const real_t *__restrict__ carried_charge,
    const bool carried_is_counterrotating, const real_t state_lag_dt,
    const real_t carried_lag_dt, const real_t *__restrict__ poles,
    const real_t *__restrict__ residues, const bool is_counterrotating_beam,
    const real_t *__restrict__ counterrotating_pole_signs, const real_t factor,
    const real_t bin_dt, real_t *__restrict__ states,
    real_t *__restrict__ voltage, real_t *__restrict__ voltage_threaded,
    const int n_bins, const int n_poles, const int /*n_threads*/) {
  const PoleKernelArgs args = {profile_time,
                               profile,
                               carried_charge[0],
                               carried_is_counterrotating,
                               state_lag_dt,
                               carried_lag_dt,
                               poles,
                               residues,
                               is_counterrotating_beam,
                               counterrotating_pole_signs,
                               factor,
                               bin_dt,
                               states,
                               n_bins};
  const std::size_t row_size = static_cast<std::size_t>(n_bins);

#pragma omp parallel
  {
    // Every thread works on at least one vector of poles: a thread
    // replays the whole time axis, and runs one vector as fast as a single
    // pole. Only the first `n_used_threads` rows are written; reducing
    // more wastes bandwidth.
    const int team_size = omp_get_num_threads();
    const int n_vectors = (n_poles + kLanes - 1) / kLanes;
    const int n_used_threads = (n_vectors < team_size) ? n_vectors : team_size;
    const int thread_i = omp_get_thread_num();
    if (thread_i < n_used_threads) {
      real_t *__restrict__ vt =
          (n_used_threads == 1)
              ? voltage
              : voltage_threaded +
                    static_cast<std::size_t>(thread_i) * row_size;
      const int begin = static_cast<int>(static_cast<long long>(thread_i) *
                                         n_poles / n_used_threads);
      const int end = static_cast<int>(static_cast<long long>(thread_i + 1) *
                                       n_poles / n_used_threads);
      PoleRange<kBlockVectors, kLanes>::run(args, begin, end, vt);
    }
    if (n_used_threads != 1) {
#pragma omp barrier
#pragma omp for schedule(static)
      for (int bin_i = 0; bin_i < n_bins; bin_i++) {
        real_t sum = 0;
        for (int t = 0; t < n_used_threads; t++) {
          sum += voltage_threaded[static_cast<std::size_t>(t) * row_size +
                                  static_cast<std::size_t>(bin_i)];
        }
        voltage[bin_i] = sum;
      }
    }
  }
}
