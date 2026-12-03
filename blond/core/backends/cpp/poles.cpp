// Copyright CERN. This software is distributed under the
// terms of the GNU General Public Licence version 3 (GPL Version 3),
// copied verbatim in the file LICENSE.txt.
// In applying this licence, CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization or
// submit itself to any jurisdiction.
// Project website: http://blond.web.cern.ch/

// C++ implementation of the far field of a pole-residue (vector fitting)
// wake, parallelized with OpenMP over time chunks or over poles (see
// `run_split`) and vectorized over blocks of poles within each thread.
// Mirrors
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

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <thread>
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

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#define BLOND_PAUSE() __builtin_ia32_pause()
#else
#define BLOND_PAUSE()
#endif

// BLOND_INLINE keeps a step of the replay inside the loop that runs it:
// an out-of-line call there spills the states held in vector registers
// on every step (measured: 1.5x slower with 16 poles).
#if defined(__GNUC__)
#define BLOND_NOINLINE __attribute__((noinline))
#define BLOND_INLINE inline __attribute__((always_inline))
#define BLOND_LIKELY(x) __builtin_expect(!!(x), 1)
#elif defined(_MSC_VER)
#define BLOND_NOINLINE __declspec(noinline)
#define BLOND_INLINE __forceinline
#define BLOND_LIKELY(x) (x)
#else
#define BLOND_NOINLINE
#define BLOND_INLINE inline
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

// The time axis as the replay of the clock sees it. Every time and
// threshold is computed here and pinned with BLOND_OPAQUE: the replay and
// the planner of time chunks must take the same decisions bit for bit,
// and -ffast-math could otherwise contract or reassociate the same
// expression differently in two places.
struct TimeAxis {
  const real_t *profile_time;
  int n_bins;
  real_t t_0;
  real_t bin_dt;
  // A bin is read out two bins behind its own time.
  real_t read_lag;
  // Two times this close count as equal.
  real_t tolerance;

  explicit TimeAxis(const PoleKernelArgs &args)
      : profile_time(args.profile_time), n_bins(args.n_bins),
        t_0(args.profile_time[0]), bin_dt(args.bin_dt),
        read_lag(real_t(2) * args.bin_dt),
        tolerance(pinned(real_t(1e-6) * args.bin_dt)) {}

  static real_t pinned(real_t x) {
    BLOND_OPAQUE(x);
    return x;
  }

  // Time of bin `bin_n` relative to the first bin, rounded before
  // anything else is added: -ffast-math would otherwise fold t_0 into the
  // other terms, which loses the precision of a time far from zero.
  real_t relative(const int bin_n) const {
    return pinned(profile_time[bin_n] - t_0);
  }

  // The clock at which bin `bin_i` is read out.
  real_t read_time(const int bin_i) const {
    return pinned(relative(bin_i) - read_lag);
  }

  // Bins up to this time enter the state before a read-out at
  // `read_time`.
  real_t due_until(const real_t read_time) const {
    return pinned(read_time + tolerance);
  }
};

// Where the replay starts or stops: the bin read out first, the next bin
// to enter the state, and the clock. A time chunk starts at a bin whose
// first step moves the clock by more than the tolerance past every time
// before it, so the clock there is known without replaying what came
// before; the chunk before it ends with a decay to that clock.
struct TimeChunkStart {
  int bin;
  int next_bin;
  real_t clock;
};

// The steps of one call, or of one time chunk of it.
//
// `replay` replays the clock of `PythonSpecials.wake_from_pole_residue`
// along the time axis, with the arithmetic and the comparisons of the
// reference, so its decisions are the same, and hands every step to a
// sink: `step(kind, delta, charge)` to decay and add a charge,
// `read(bin_i)` to read out bin `bin_i`. A sink can stop the replay when
// it is `full()`; the next call resumes it.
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
// A stream from `start` to `stop` reads out bins [start.bin, stop.bin).
// If `stop.bin` is not the end, it ends with a decay to `stop.clock`,
// where the next time chunk starts; the last one ends with the
// hand-over. Every thread replays the clock of its time chunk itself:
// the replay is cheap, and the threads need not wait for each other.
class StepStream {
public:
  StepStream(const PoleKernelArgs &args, const TimeAxis &axis,
             const TimeChunkStart &start, const TimeChunkStart &stop)
      : profile_(args.profile), t_carried_(-args.carried_lag_dt), axis_(axis),
        clock_(start.clock), bin_i_(start.bin), next_bin_(start.next_bin),
        stop_bin_(stop.bin), stop_clock_(stop.clock), n_kinds_(kFirstTabulated),
        done_(false) {
    kind_step_[kOneBin] = args.bin_dt;
    kind_step_[kIdentity] = 0;
  }

  // Lengths of the steps of the tabulated kinds, indexed by kind; a kind
  // is added the first time its step comes.
  const real_t *kind_steps() const { return kind_step_; }

  // Kinds tabulated so far, `kIdentity` and `kOneBin` included.
  int n_kinds() const { return n_kinds_; }

  // Whether every step has been replayed.
  bool done() const { return done_; }

  // Replay the steps into `sink` until it is full or the stream ends.
  template <class Sink> void replay(Sink &sink) {
    const real_t *__restrict__ profile = profile_;
    const TimeAxis axis = axis_;
    const int n_bins = axis.n_bins;
    const int stop_bin = stop_bin_;
    Clock clock = {clock_, axis.tolerance, axis.bin_dt};
    int bin_i = bin_i_;
    int next_bin = next_bin_;
    for (; bin_i < stop_bin; bin_i++) {
      const real_t read_time = axis.read_time(bin_i);
      const real_t due_until = axis.due_until(read_time);
      // every bin but the last enters the state when it is due
      while (next_bin < n_bins - 1 && axis.relative(next_bin) <= due_until) {
        if (sink.full()) {
          save(clock, bin_i, next_bin);
          return;
        }
        enter(sink, clock, axis.relative(next_bin), profile[next_bin]);
        next_bin++;
      }
      decay(sink, clock, read_time);
      sink.read(bin_i);
      if (bin_i == 0) {
        carried(sink, clock);
      }
      if (sink.full()) {
        save(clock, bin_i + 1, next_bin);
        return;
      }
    }
    if (stop_bin < n_bins) {
      // The next time chunk starts at `stop_clock_`, more than the
      // tolerance past the clock: always a step.
      if (!done_) {
        decay(sink, clock, stop_clock_);
        done_ = true;
      }
      save(clock, bin_i, next_bin);
      return;
    }
    // Hand over one bin before the last bin, every other bin in.
    for (; next_bin < n_bins - 1; next_bin++) {
      if (sink.full()) {
        save(clock, bin_i, next_bin);
        return;
      }
      enter(sink, clock, axis.relative(next_bin), profile[next_bin]);
    }
    if (!done_) {
      decay(sink, clock, axis.relative(n_bins - 1) - axis.bin_dt);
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
  BLOND_INLINE Kind advance(Clock &clock, const real_t to_time) {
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
  BLOND_INLINE void enter(Sink &sink, Clock &clock, const real_t to_time,
                          const real_t charge) {
    const Kind step = advance(clock, to_time);
    sink.step(step.kind, step.delta, charge);
  }

  // Decay to `to_time`, if that is a step.
  template <class Sink>
  BLOND_INLINE void decay(Sink &sink, Clock &clock, const real_t to_time) {
    const Kind step = advance(clock, to_time);
    if (step.kind != kIdentity) {
      sink.step(step.kind, step.delta, 0);
    }
  }

  // The carried charge enters after the first read-out; older than the
  // clock it is decayed to it, newer it moves the clock.
  template <class Sink> void carried(Sink &sink, Clock &clock) {
    const real_t t_carried = t_carried_;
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
    const real_t group_tolerance = real_t(1e-7) * axis_.bin_dt;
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

  const real_t *profile_;
  real_t t_carried_;
  TimeAxis axis_;
  real_t clock_;
  int bin_i_;
  int next_bin_;
  int stop_bin_;
  real_t stop_clock_;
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
// first_pole + n_poles) into it, with their states from `states_in`
// (interleaved, indexed by pole), or zero if it is null; lanes past them
// get a zero pole, read-out and injection, so they stay zero.
template <int V, int W>
PoleBlock<V, W> *load_block(const PoleKernelArgs &args, const int first_pole,
                            const int n_poles, const real_t *states_in,
                            char *memory) {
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
    if (states_in != nullptr) {
      state_re[k] = states_in[pole_n];
      state_im[k] = states_in[pole_n + 1];
    }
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

// Write the states of poles [first_pole, first_pole + n_poles) to
// `states_out` (interleaved, indexed by pole).
template <int V, int W>
void store_block(real_t *states_out, const int first_pole, const int n_poles,
                 const PoleBlock<V, W> &block) {
  real_t state_re[V * W];
  real_t state_im[V * W];
  std::memcpy(state_re, block.state_re, sizeof(state_re));
  std::memcpy(state_im, block.state_im, sizeof(state_im));
  for (int k = 0; k < n_poles; k++) {
    const std::size_t pole_n = re_index(first_pole + k);
    states_out[pole_n] = state_re[k];
    states_out[pole_n + 1] = state_im[k];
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
                                      const real_t *kind_steps, const int kind,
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
    exact_decay<V, W>(block, kind_steps[new_kind],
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
    exact_decay<V, W>(block, kind_steps[kind] + delta, block.factor_re,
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

// The same, with the kinds of `stream`: the replay passes the stream it
// holds anyway, so its loop keeps no pointer to the kinds alive.
template <int V, int W>
BLOND_NOINLINE void prepare_rare_step(PoleBlock<V, W> &block,
                                      const StepStream &stream, const int kind,
                                      const real_t delta) {
  prepare_rare_step<V, W>(block, stream.kind_steps(), kind, delta);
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

// How far steps decay the states: a step within the tolerance of one bin
// counts as one bin, as it decays by exp(p * bin_dt), not by its length.
// The steps of one bin are counted, not summed, so the span of many is
// exact.
struct SpanCounter {
  long long n_one_bin;
  real_t other;
  const real_t *kind_steps;

  void add(const int kind, const real_t delta) {
    if (BLOND_LIKELY(kind == kOneBin)) {
      n_one_bin++;
    } else if (kind == kExact) {
      other += delta;
    } else if (kind >= kFirstTabulated && kind < kMaxKinds) {
      other += kind_steps[kind] + delta;
    }
  }

  real_t span(const real_t bin_dt) const {
    return static_cast<real_t>(n_one_bin) * bin_dt + other;
  }
};

// A sink of `StepStream::replay` that writes the steps to a chunk, for
// several blocks to run, and counts their span if `counter` is set.
struct ChunkSink {
  Step *steps;
  int n_steps;
  SpanCounter *counter;

  bool full() const { return n_steps > kChunkSteps - kChunkReserve; }

  void step(const int kind, const real_t delta, const real_t charge) {
    if (counter != nullptr) {
      counter->add(kind, delta);
    }
    Step &step = steps[n_steps++];
    step.charge = charge;
    step.delta = delta;
    step.kind = kind;
    step.read = 0;
  }

  // A bin without a step of its own reads after a step that does nothing.
  void read(int /*bin_i*/) {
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
  BLOND_INLINE void one_bin(const real_t charge) {
    const vec charges = splat<vec>(charge);
    for (int v = 0; v < V; v++) {
      decay_and_inject(state_re[v], state_im[v], decay_re[v], decay_im[v],
                       injection[v], charges);
    }
  }

  // Any other step, with the kinds of `kinds` (a table or a stream); the
  // registers are saved around the call.
  template <class Kinds>
  BLOND_INLINE void other(PoleBlock<V, W> &block, const Kinds &kinds,
                          const int kind, const real_t delta,
                          const real_t charge) {
    prepare_rare_step<V, W>(block, kinds, kind, delta);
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

// Run steps [first, last) on the block; if `kRead`, each read-out is
// written to (or, if `kAdd`, added to) the next element of `vt`. Returns
// the element after the last one written.
//
// The steps of one bin run in an inner loop without a call, so that the
// compiler keeps the states in registers there; the other steps, rare,
// run in the outer loop, where the states are saved around the call.
template <int V, int W, bool kAdd, bool kRead>
real_t *run_steps(PoleBlock<V, W> &block, const real_t *kind_steps,
                  const Step *first, const Step *last,
                  real_t *__restrict__ vt) {
  BlockRegisters<V, W> registers(block);
  const Step *step = first;
  while (step != last) {
    for (; step != last && BLOND_LIKELY(step->kind == kOneBin); ++step) {
      // one bin of one block, as llvm-mca sees it
      BLOND_MCA_BEGIN_LANES(pole_block_bin, V * W);
      registers.one_bin(step->charge);
      if (kRead && BLOND_LIKELY(step->read)) {
        deposit<kAdd>(vt, registers.read());
        vt++;
      }
      BLOND_MCA_END_LANES(pole_block_bin, V * W);
    }
    if (step == last) {
      break;
    }
    registers.other(block, kind_steps, step->kind, step->delta, step->charge);
    if (kRead && step->read) {
      deposit<kAdd>(vt, registers.read());
      vt++;
    }
    ++step;
  }
  registers.save(block);
  return vt;
}

// A sink of `StepStream::replay` that runs every step on one block right
// away and writes the read-out of bin i to `voltage[i]`: with few poles,
// the replay and the arithmetic overlap. Indexed by the replay's bin, not
// through a pointer of its own: that one more live register made GCC
// keep the one-pole loop's counters in memory (~5% slower).
template <int V, int W> struct BlockSink {
  BlockRegisters<V, W> registers;
  PoleBlock<V, W> &block;
  const StepStream &stream;
  real_t *__restrict__ voltage;

  BlockSink(PoleBlock<V, W> &block_, const StepStream &stream_,
            real_t *voltage_)
      : registers(block_), block(block_), stream(stream_), voltage(voltage_) {}

  bool full() const { return false; }

  void step(const int kind, const real_t delta, const real_t charge) {
    if (BLOND_LIKELY(kind == kOneBin)) {
      registers.one_bin(charge);
    } else {
      registers.other(block, stream, kind, delta, charge);
    }
  }

  void read(const int bin_i) { voltage[bin_i] = registers.read(); }
};

// A sink of `StepStream::replay` that runs every step on one block right
// away, without read-outs, and records the steps (pass 1).
template <int V, int W> struct RecordingBlockSink {
  BlockRegisters<V, W> registers;
  PoleBlock<V, W> &block;
  const real_t *kind_steps;
  ChunkSink recorder;

  RecordingBlockSink(PoleBlock<V, W> &block_, const StepStream &stream,
                     Step *record, SpanCounter *counter)
      : registers(block_), block(block_), kind_steps(stream.kind_steps()) {
    recorder.steps = record;
    recorder.n_steps = 0;
    recorder.counter = counter;
  }

  bool full() const { return false; }

  void step(const int kind, const real_t delta, const real_t charge) {
    recorder.step(kind, delta, charge);
    if (BLOND_LIKELY(kind == kOneBin)) {
      registers.one_bin(charge);
    } else {
      registers.other(block, kind_steps, kind, delta, charge);
    }
  }

  void read(const int bin_i) { recorder.read(bin_i); }
};

// Replay every step onto one block, reading out bin i to `voltage[i]`.
template <int V, int W>
BLOND_NOINLINE void replay_on_block(StepStream &stream, PoleBlock<V, W> &block,
                                    real_t *voltage) {
  BlockSink<V, W> sink(block, stream, voltage);
  stream.replay(sink);
  sink.registers.save(block);
}

// Replay every step onto one block without read-outs, record the steps
// to `record`, count their span with `counter`; return how many steps
// there are.
template <int V, int W>
BLOND_NOINLINE int record_on_block(StepStream &stream, PoleBlock<V, W> &block,
                                   Step *record, SpanCounter *counter) {
  RecordingBlockSink<V, W> sink(block, stream, record, counter);
  stream.replay(sink);
  sink.registers.save(block);
  return sink.recorder.n_steps;
}

// Replay the next chunk of steps, counting their span with `counter` if
// it is set.
BLOND_NOINLINE int replay_chunk(StepStream &stream, Step *chunk,
                                SpanCounter *counter) {
  ChunkSink sink = {chunk, 0, counter};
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

// The steps of a time chunk, recorded by its pass 1 for its pass 2: no
// second replay.
struct StepRecord {
  // room for every step of the chunk
  Step *steps;
  int n_steps;
  int n_kinds;
  real_t kind_steps[kMaxKinds];
};

// One piece of the work of a call: poles [begin, end) over the time
// chunk from `start` to `stop`.
struct PoleTask {
  int begin;
  int end;
  TimeChunkStart start;
  TimeChunkStart stop;
  // The states at `start`, or zero if null, and where the states at
  // `stop` go, nowhere if null; interleaved, indexed by pole.
  const real_t *states_in;
  real_t *states_out;
  // Where the read-out of bin `start.bin` goes, the others after it.
  real_t *vt;
  // Without read-outs: where the steps are recorded, and where their
  // span goes (see `SpanCounter`). With read-outs: the recorded steps to
  // run, or null to replay them.
  StepRecord *record;
  real_t *span_out;
};

// Run `n_steps` steps on the blocks of `wake_from_pole_range`, in pieces
// of `kChunkSteps`: every block runs a piece before the next, so the
// piece and its part of the voltage stay in L1. The first block writes
// the read-outs (if `kRead`), the others add. Returns the element of
// `vt` after the last read-out.
template <int VP, int WP, bool kRead>
real_t *run_on_blocks(char *memory, const int n_full,
                      PoleBlock<VP, WP> &partial, const bool with_partial,
                      const real_t *kind_steps, const Step *steps,
                      const int n_steps, real_t *vt) {
  for (int first = 0; first < n_steps; first += kChunkSteps) {
    const Step *piece = steps + first;
    const Step *piece_end =
        steps +
        ((n_steps - first > kChunkSteps) ? first + kChunkSteps : n_steps);
    // here n_full >= 1
    real_t *piece_vt = run_steps<kBlockVectors, kLanes, false, kRead>(
        full_block(memory, 0), kind_steps, piece, piece_end, vt);
    for (int b = 1; b < n_full; b++) {
      run_steps<kBlockVectors, kLanes, true, kRead>(
          full_block(memory, b), kind_steps, piece, piece_end, vt);
    }
    if (with_partial) {
      run_steps<VP, WP, true, kRead>(partial, kind_steps, piece, piece_end, vt);
    }
    vt = piece_vt;
  }
  return vt;
}

// The far field of the task's poles: full blocks of `kBlockVectors`
// vectors of `kLanes` lanes, then the rest, if any, in one block of `VP`
// vectors of `WP` lanes. With `kRead`, read out to `task.vt`, from the
// recorded steps if there are any; without, record the steps (pass 1).
//
// One block runs the steps as they are replayed. Several blocks run them
// chunk by chunk, every block one chunk before the next is replayed;
// their states wait in memory in between. Out of line: it runs once per
// task, and inlined into the task loop it only grows that.
template <int VP, int WP, bool kRead>
BLOND_NOINLINE void wake_from_pole_range(const PoleKernelArgs &args,
                                         const TimeAxis &axis,
                                         const PoleTask &task) {
  const int begin = task.begin;
  const int end = task.end;
  real_t *__restrict__ vt = task.vt;
  const int n_full = (end - begin) / kBlockPoles;
  const int partial_first = begin + n_full * kBlockPoles;
  const int n_partial = end - partial_first;
  const std::size_t full_bytes = block_bytes<kBlockVectors, kLanes>();
  char *memory = thread_memory(n_full * full_bytes + block_bytes<VP, WP>());
  for (int b = 0; b < n_full; b++) {
    load_block<kBlockVectors, kLanes>(args, begin + b * kBlockPoles,
                                      kBlockPoles, task.states_in,
                                      memory + b * full_bytes);
  }
  PoleBlock<VP, WP> &partial =
      *load_block<VP, WP>(args, partial_first, n_partial, task.states_in,
                          memory + n_full * full_bytes);
  const bool one_block = n_full + (n_partial > 0) == 1;

  if (kRead && task.record != nullptr) {
    // Pass 2 of a time chunk, from its recorded steps. It runs right
    // after pass 1 of the same task, on the same thread and blocks, so
    // the decays pass 1 tabulated for every kind are still in the
    // blocks' tables.
    const StepRecord &record = *task.record;
    for (int b = 0; b < n_full; b++) {
      full_block(memory, b).n_tabulated = record.n_kinds;
    }
    partial.n_tabulated = record.n_kinds;
    if (!one_block) {
      run_on_blocks<VP, WP, true>(memory, n_full, partial, n_partial > 0,
                                  record.kind_steps, record.steps,
                                  record.n_steps, vt);
    } else if (n_full == 1) {
      run_steps<kBlockVectors, kLanes, false, true>(
          full_block(memory, 0), record.kind_steps, record.steps,
          record.steps + record.n_steps, vt);
    } else {
      run_steps<VP, WP, false, true>(partial, record.kind_steps, record.steps,
                                     record.steps + record.n_steps, vt);
    }
  } else {
    StepStream stream(args, axis, task.start, task.stop);
    // pass 1 records the steps; a read-out replays them through a piece
    // of `kChunkSteps` steps
    Step piece[kChunkSteps];
    Step *record = kRead ? piece : task.record->steps;
    SpanCounter counter = {0, 0, stream.kind_steps()};
    SpanCounter *counting = kRead ? nullptr : &counter;
    int n_recorded = 0;
    if (one_block && kRead) {
      // indexed by bin: `vt` is the read-out of bin `start.bin`
      real_t *voltage = vt - task.start.bin;
      if (n_full == 1) {
        replay_on_block<kBlockVectors, kLanes>(stream, full_block(memory, 0),
                                               voltage);
      } else {
        replay_on_block<VP, WP>(stream, partial, voltage);
      }
    } else if (one_block) {
      if (n_full == 1) {
        n_recorded = record_on_block<kBlockVectors, kLanes>(
            stream, full_block(memory, 0), record, counting);
      } else {
        n_recorded = record_on_block<VP, WP>(stream, partial, record, counting);
      }
    } else {
      while (!stream.done()) {
        Step *steps = kRead ? piece : record + n_recorded;
        const int n_steps = replay_chunk(stream, steps, counting);
        vt = run_on_blocks<VP, WP, kRead>(memory, n_full, partial,
                                          n_partial > 0, stream.kind_steps(),
                                          steps, n_steps, vt);
        n_recorded += kRead ? 0 : n_steps;
      }
    }
    if (!kRead) {
      task.record->n_steps = n_recorded;
      task.record->n_kinds = stream.n_kinds();
      std::memcpy(task.record->kind_steps, stream.kind_steps(),
                  sizeof(task.record->kind_steps));
      *task.span_out = counter.span(axis.bin_dt);
    }
  }
  if (task.states_out != nullptr) {
    for (int b = 0; b < n_full; b++) {
      store_block<kBlockVectors, kLanes>(task.states_out,
                                         begin + b * kBlockPoles, kBlockPoles,
                                         full_block(memory, b));
    }
    store_block<VP, WP>(task.states_out, partial_first, n_partial, partial);
  }
}

// The task's poles with the smallest partial block, at most V vectors of
// W lanes, that holds the rest: fewer vectors first, then narrower ones
// down to one scalar. Its last vector is padded. With few poles a narrow
// vector is faster: it reads out without summing over lanes.
template <int V, int W> struct PoleRange {
  template <bool kRead>
  static void run(const PoleKernelArgs &args, const TimeAxis &axis,
                  const PoleTask &task) {
    const int n_rest = (task.end - task.begin) % kBlockPoles;
    if (n_rest <= (V / 2) * W) {
      PoleRange<V / 2, W>::template run<kRead>(args, axis, task);
    } else {
      wake_from_pole_range<V, W, kRead>(args, axis, task);
    }
  }
};
template <int W> struct PoleRange<1, W> {
  template <bool kRead>
  static void run(const PoleKernelArgs &args, const TimeAxis &axis,
                  const PoleTask &task) {
    const int n_rest = (task.end - task.begin) % kBlockPoles;
    if (n_rest <= W / 2) {
      PoleRange<1, W / 2>::template run<kRead>(args, axis, task);
    } else {
      wake_from_pole_range<1, W, kRead>(args, axis, task);
    }
  }
};
template <> struct PoleRange<1, 1> {
  template <bool kRead>
  static void run(const PoleKernelArgs &args, const TimeAxis &axis,
                  const PoleTask &task) {
    wake_from_pole_range<1, 1, kRead>(args, axis, task);
  }
};

// Run a task with the block shapes of its pole count.
template <bool kRead>
void run_task(const PoleKernelArgs &args, const TimeAxis &axis,
              const PoleTask &task) {
  PoleRange<kBlockVectors, kLanes>::template run<kRead>(args, axis, task);
}

// ---------------------------------------------------------------------
// Threading: time chunks and pole groups.
//
// A call is split into `n_time_chunks` x `n_pole_groups` tasks. A pole
// group is a contiguous range of poles; a time chunk a contiguous range
// of read-outs (see `TimeChunkStart`). The recursion is linear, so over a
// time chunk c from clock x_c to x_{c+1}, a pole's state goes
//   S_{c+1} = exp(p (x_{c+1} - x_c)) S_c + L_c,
// with L_c the state at x_{c+1} from a zero state at x_c, as the CUDA
// kernel does it (`pole_residue_chunk_maps` in pole_residue.cuh). Every
// task runs on one thread:
//   pass 1: replay the chunk, recording its steps, and decay and inject
//           only: L_c, and P_c, exact: std::exp, cos and sin of the span
//           the steps decayed by (`SpanCounter`), not the difference of
//           the chunk's clocks, since a step within the tolerance of one
//           bin decays by exactly one bin, as in the reference. Chunk 0
//           starts from the incoming states instead and so gives S_1;
//   fold:   wait for the maps of the chunks before, fold them into S_c;
//   pass 2: run the recorded steps from S_c and read out into the
//           chunk's own bins; the last chunk hands the states over.
// Pole groups read out into their own rows of `voltage_threaded`, summed
// at the end; a single group writes `voltage` directly. Time chunks cost
// a second pass over the poles, but the axis is replayed only once
// between all threads; pole groups replay the whole axis each and need
// the sum over rows. `choose_split` weighs the two.
// ---------------------------------------------------------------------

// Bins j < n_bins - 1 due by `due_until`, counted: the replay has entered
// exactly these once it has read out a bin with that threshold.
int bins_due(const TimeAxis &axis, const real_t due_until) {
  int low = 0;
  int high = axis.n_bins - 1;
  while (low < high) {
    const int middle = low + (high - low) / 2;
    if (axis.relative(middle) <= due_until) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return low;
}

// Whether a time chunk can start at bin `bin_i`, 0 < bin_i < n_bins; if
// so, its start goes to `start`.
//
// Before the first step of `bin_i`, the replay's clock is one of the
// times it has passed, so at most `latest`, the latest of them. If that
// step goes more than the tolerance past `latest`, the clock moves to its
// time, whatever it was before: the start is exact. Margins of a quarter
// of the tolerance keep every decision away from where rounding could
// tip it.
bool time_chunk_start(const TimeAxis &axis, const real_t first_clock,
                      const real_t t_carried, const int bin_i,
                      TimeChunkStart &start) {
  const real_t margin = axis.tolerance / 4;
  const int last_entry = axis.n_bins - 1;
  const real_t read_before = axis.read_time(bin_i - 1);
  const real_t due_before = axis.due_until(read_before);
  const int next_bin = bins_due(axis, due_before);
  real_t latest = (first_clock > t_carried) ? first_clock : t_carried;
  latest = (read_before > latest) ? read_before : latest;
  if (next_bin > 0) {
    const real_t entered = axis.relative(next_bin - 1);
    if (entered > due_before - margin) {
      return false;
    }
    latest = (entered > latest) ? entered : latest;
  }
  if (next_bin < last_entry && axis.relative(next_bin) <= due_before + margin) {
    return false;
  }
  // the first step: the next bin enters, or the clock moves to the read
  const real_t read_time = axis.read_time(bin_i);
  real_t clock = read_time;
  if (next_bin < last_entry &&
      axis.relative(next_bin) <= axis.due_until(read_time)) {
    clock = axis.relative(next_bin);
  }
  if (!(clock > latest + axis.tolerance + margin)) {
    return false;
  }
  start.bin = bin_i;
  start.next_bin = next_bin;
  start.clock = clock;
  return true;
}

// Bins past its share a time chunk looks at for a start.
const int kStartSearch = 64;

// The starts of up to `n_wanted` time chunks with about equal numbers of
// bins, then the end, to `starts`. A chunk starts at the first bin from
// its share on where one can start (within `kStartSearch` bins); a chunk
// that finds none is left out.
void plan_time_chunks(const TimeAxis &axis, const real_t first_clock,
                      const real_t t_carried, const int n_wanted,
                      std::vector<TimeChunkStart> &starts) {
  const int n_bins = axis.n_bins;
  starts.clear();
  const TimeChunkStart first = {0, 0, first_clock};
  starts.push_back(first);
  for (int chunk = 1; chunk < n_wanted; chunk++) {
    const int share =
        static_cast<int>(static_cast<long long>(chunk) * n_bins / n_wanted);
    const int after_last = starts.back().bin + 1;
    int bin_i = (share > after_last) ? share : after_last;
    const int limit =
        (bin_i + kStartSearch < n_bins) ? bin_i + kStartSearch : n_bins;
    for (; bin_i < limit; bin_i++) {
      TimeChunkStart start;
      if (time_chunk_start(axis, first_clock, t_carried, bin_i, start)) {
        starts.push_back(start);
        break;
      }
    }
  }
  const TimeChunkStart end = {n_bins, n_bins - 1, 0};
  starts.push_back(end);
}

// How a call is split: tasks, and threads to run them.
struct Split {
  int n_threads;
  int n_time_chunks;
  int n_pole_groups;
};

// Set by `blond_pole_residue_force_split`; zeros: chosen per call.
Split forced_split = {0, 0, 0};

// The split is chosen by a cost model measured on an i5-11500 (6 cores,
// 12 threads, OMP_WAIT_POLICY=passive as importing blond sets it), with
// a bunch of 32 bins every 800:
// - One thread replays the time axis in about the time it takes for
//   `kReplayPoles` poles; a call of n_bins * (n_poles + kReplayPoles)
//   below `kMinWorkPerThread` per thread of the team takes less than
//   waking the team (~10-15 us) saves, ~25 us at 12 threads: it runs on
//   the calling thread alone.
// - A pole group replays the whole axis; time chunks replay it once
//   between them, but pay ~0.75 of the work on the poles again (pass 1).
//   Time chunks were faster below ~25 poles per thread of the team
//   after the first (12 threads: up to ~250 poles, even at 256, pole
//   groups faster from 400; 6 threads: up to 128, pole groups faster
//   from 256), with few bins the crossover comes somewhat earlier.
//   Mixing both was never faster than the better of the two.
const double kReplayPoles = 12;
const double kMinWorkPerThread = 6000;
const int kTimeChunkPolesPerThread = 25;

// The split of a call of `n_bins` bins and `n_poles` poles (> 0), with
// `n_rows` rows of `voltage_threaded`.
Split choose_split(const int n_bins, const int n_poles, const int n_rows) {
  // a pole group holds at least one vector of poles
  const int n_vectors = (n_poles + kLanes - 1) / kLanes;
  int max_groups = (n_vectors < n_rows) ? n_vectors : n_rows;
  max_groups = (max_groups > 1) ? max_groups : 1;
  Split split = {forced_split.n_threads, 1, 1};
  if (split.n_threads <= 0) {
    split.n_threads = omp_get_max_threads();
  }
  if (forced_split.n_time_chunks > 0 || forced_split.n_pole_groups > 0) {
    split.n_time_chunks =
        (forced_split.n_time_chunks > 1) ? forced_split.n_time_chunks : 1;
    const int groups = forced_split.n_pole_groups;
    split.n_pole_groups =
        (groups < 1) ? 1 : ((groups > max_groups) ? max_groups : groups);
    return split;
  }
  const double work = static_cast<double>(n_bins) * (n_poles + kReplayPoles);
  if (split.n_threads == 1 || work < kMinWorkPerThread * split.n_threads) {
    split.n_threads = 1;
    return split;
  }
  if (n_poles < kTimeChunkPolesPerThread * (split.n_threads - 1)) {
    split.n_time_chunks = split.n_threads;
  } else {
    split.n_pole_groups =
        (max_groups < split.n_threads) ? max_groups : split.n_threads;
  }
  return split;
}

// Spin until `flag` is set; after a while, yield the core on every
// round, in case the thread that sets it waits for one.
inline void wait_for(const std::atomic<int> &flag) {
  int n_spins = 0;
  while (flag.load(std::memory_order_acquire) == 0) {
    if (n_spins < 4096) {
      n_spins++;
      BLOND_PAUSE();
    } else {
      std::this_thread::yield();
    }
  }
}

// The memory of the time chunks of a call: per chunk and pole (complex,
// interleaved, indexed by pole), its start state S_c, its L_c and its
// decay P_c; per task, whether it has published them (chunk 0: S_1) and
// its recorded steps. Per calling thread, reused from call to call.
struct TimeChunkMemory {
  real_t *states;
  real_t *ends;
  real_t *decays;
  std::atomic<int> *published;
  StepRecord *records;
};

// Steps a time chunk can have at most: every bin that enters, a decay
// and an empty step per read-out, and the steps of the carried charge
// and of the end.
std::size_t max_steps(const TimeChunkStart &start, const TimeChunkStart &stop,
                      const int n_bins) {
  const int next_bin_end = (stop.bin < n_bins) ? stop.next_bin : n_bins - 1;
  return static_cast<std::size_t>(next_bin_end - start.next_bin) +
         2 * static_cast<std::size_t>(stop.bin - start.bin) + 8;
}

TimeChunkMemory time_chunk_memory(const TimeChunkStart *starts,
                                  const int n_time_chunks,
                                  const int n_pole_groups, const int n_poles,
                                  const int n_bins) {
  static thread_local std::vector<real_t> maps;
  static thread_local std::unique_ptr<std::atomic<int>[]> flags;
  static thread_local std::size_t n_flags = 0;
  static thread_local std::vector<StepRecord> records;
  static thread_local std::vector<Step> steps;
  const std::size_t chunk_size =
      static_cast<std::size_t>(n_time_chunks) * re_index(n_poles);
  if (maps.size() < 3 * chunk_size) {
    maps.resize(3 * chunk_size);
  }
  const std::size_t n_tasks =
      static_cast<std::size_t>(n_time_chunks) * n_pole_groups;
  if (n_flags < n_tasks) {
    flags.reset(new std::atomic<int>[n_tasks]);
    n_flags = n_tasks;
  }
  for (std::size_t task_i = 0; task_i < n_tasks; task_i++) {
    flags[task_i].store(0, std::memory_order_relaxed);
  }
  // every task records its own steps
  std::size_t n_steps = 0;
  for (int chunk = 0; chunk < n_time_chunks; chunk++) {
    n_steps += max_steps(starts[chunk], starts[chunk + 1], n_bins);
  }
  n_steps *= static_cast<std::size_t>(n_pole_groups);
  if (steps.size() < n_steps) {
    steps.resize(n_steps);
  }
  records.resize(n_tasks);
  std::size_t first_step = 0;
  for (int chunk = 0; chunk < n_time_chunks; chunk++) {
    const std::size_t chunk_steps =
        max_steps(starts[chunk], starts[chunk + 1], n_bins);
    for (int group = 0; group < n_pole_groups; group++) {
      records[chunk * n_pole_groups + group].steps = steps.data() + first_step;
      first_step += chunk_steps;
    }
  }
  const TimeChunkMemory memory = {maps.data(), maps.data() + chunk_size,
                                  maps.data() + 2 * chunk_size, flags.get(),
                                  records.data()};
  return memory;
}

// First pole of pole group `group` of `n_pole_groups`.
inline int group_begin(const int group, const int n_pole_groups,
                       const int n_poles) {
  return static_cast<int>(static_cast<long long>(group) * n_poles /
                          n_pole_groups);
}

// The work of one call in `n_time_chunks` time chunks, from `starts`
// (and the end after them), and `n_pole_groups` pole groups. Run by every
// thread of a team, or by one thread outside a parallel region, where the
// worksharing loop runs every task and the barrier does nothing.
//
// Task t is chunk t / n_pole_groups, group t % n_pole_groups, and runs
// on one thread from start to end: pass 1, recording its steps; publish
// its map; wait for the maps of the chunks before it and fold them into
// its start state; pass 2 from the recorded steps, so the time axis is
// replayed only once. Chunk 0 runs pass 1 from the incoming states and
// publishes its end state, S_1, instead of a map. A task waits only for
// tasks before it, which a thread runs before the later ones, so the
// waits end also with fewer threads than tasks. With one thread per task,
// the only barriers are the end of the parallel region and, for several
// pole groups, the sum over their rows. `memory.states` holds the
// incoming states as chunk 0's start states. One time chunk replays and
// reads out in one pass.
void run_split(const PoleKernelArgs &args, const TimeAxis &axis,
               const TimeChunkStart *starts, const int n_time_chunks,
               const int n_pole_groups, const int n_poles,
               const TimeChunkMemory &memory, real_t *__restrict__ voltage,
               real_t *__restrict__ voltage_threaded) {
  const int n_bins = args.n_bins;
  const int n_tasks = n_time_chunks * n_pole_groups;
  const std::size_t stride = re_index(n_poles);
  const std::size_t row_size = static_cast<std::size_t>(n_bins);
#pragma omp for schedule(static) nowait
  for (int task_i = 0; task_i < n_tasks; task_i++) {
    const int chunk = task_i / n_pole_groups;
    const int group = task_i % n_pole_groups;
    const int begin = group_begin(group, n_pole_groups, n_poles);
    const int end = group_begin(group + 1, n_pole_groups, n_poles);
    real_t *row =
        (n_pole_groups == 1) ? voltage : voltage_threaded + group * row_size;
    if (n_time_chunks == 1) {
      const PoleTask task = {begin,     end,         starts[0],
                             starts[1], args.states, args.states,
                             row,       nullptr,     nullptr};
      run_task<true>(args, axis, task);
      continue;
    }
    const bool last = chunk == n_time_chunks - 1;
    // pass 1: S_1 for chunk 0, L_c and P_c for the others (but the last)
    StepRecord *record = memory.records + task_i;
    real_t *map_out = nullptr;
    if (chunk == 0) {
      map_out = memory.states + stride;
    } else if (!last) {
      map_out = memory.ends + chunk * stride;
    }
    real_t span = 0;
    const PoleTask pass_1 = {begin,
                             end,
                             starts[chunk],
                             starts[chunk + 1],
                             (chunk == 0) ? memory.states : nullptr,
                             map_out,
                             nullptr,
                             record,
                             &span};
    run_task<false>(args, axis, pass_1);
    if (chunk > 0 && !last) {
      real_t *decays = memory.decays + chunk * stride;
      for (int pole_i = begin; pole_i < end; pole_i++) {
        const std::size_t pole_n = re_index(pole_i);
        exact_cexp(args.poles[pole_n] * span, args.poles[pole_n + 1] * span,
                   decays[pole_n], decays[pole_n + 1]);
      }
    }
    if (!last) {
      memory.published[task_i].store(1, std::memory_order_release);
    }
    // S_c: S_0, or S_1 from chunk 0 and the maps of chunks 1 to c - 1
    const real_t *start = memory.states;
    if (chunk > 0) {
      wait_for(memory.published[group]);
      start = memory.states + stride;
    }
    if (chunk > 1) {
      real_t *fold = memory.states + chunk * stride;
      std::memcpy(fold + re_index(begin), start + re_index(begin),
                  sizeof(real_t) * re_index(end - begin));
      for (int earlier = 1; earlier < chunk; earlier++) {
        wait_for(memory.published[earlier * n_pole_groups + group]);
        const real_t *decays = memory.decays + earlier * stride;
        const real_t *ends = memory.ends + earlier * stride;
        for (int pole_i = begin; pole_i < end; pole_i++) {
          const std::size_t pole_n = re_index(pole_i);
          const real_t state_re = fold[pole_n];
          const real_t state_im = fold[pole_n + 1];
          fold[pole_n] = decays[pole_n] * state_re -
                         decays[pole_n + 1] * state_im + ends[pole_n];
          fold[pole_n + 1] = decays[pole_n] * state_im +
                             decays[pole_n + 1] * state_re + ends[pole_n + 1];
        }
      }
      start = fold;
    }
    // pass 2
    const PoleTask pass_2 = {begin,
                             end,
                             starts[chunk],
                             starts[chunk + 1],
                             start,
                             last ? args.states : nullptr,
                             row + starts[chunk].bin,
                             record,
                             nullptr};
    run_task<true>(args, axis, pass_2);
  }
  if (n_pole_groups > 1) {
#pragma omp barrier
#pragma omp for schedule(static)
    for (int bin_i = 0; bin_i < n_bins; bin_i++) {
      real_t sum = 0;
      for (int group = 0; group < n_pole_groups; group++) {
        sum += voltage_threaded[group * row_size +
                                static_cast<std::size_t>(bin_i)];
      }
      voltage[bin_i] = sum;
    }
  }
}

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
 *   omp_get_max_threads(); the wrapper asserts this. Only pole groups use
 *   it, one row each, at most n_threads of them.
 *
 * The call is split into time chunks and pole groups (see `run_split`);
 * a small call runs on the calling thread alone, without a team.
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
    const int n_bins, const int n_poles, const int n_threads) {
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
  if (n_poles <= 0) {
    for (int bin_i = 0; bin_i < n_bins; bin_i++) {
      voltage[bin_i] = 0;
    }
    return;
  }
  const TimeAxis axis(args);
  // the incoming states are referenced state_lag_dt before the first
  // read-out
  const real_t first_clock = -real_t(2) * bin_dt - state_lag_dt;
  const TimeChunkStart first = {0, 0, first_clock};
  const TimeChunkStart end = {n_bins, n_bins - 1, 0};
  const Split split = choose_split(n_bins, n_poles, n_threads);
  if (split.n_time_chunks == 1 && split.n_pole_groups == 1) {
    // one task on the calling thread, no team: the cheapest small call
    const PoleTask task = {0,      n_poles, first,   end,
                           states, states,  voltage, nullptr};
    run_task<true>(args, axis, task);
    return;
  }
  // Per calling thread; inside the team only through the pointers below,
  // a thread_local named there would be the team thread's own.
  static thread_local std::vector<TimeChunkStart> starts;
  if (split.n_time_chunks > 1) {
    plan_time_chunks(axis, first_clock, -carried_lag_dt, split.n_time_chunks,
                     starts);
  } else {
    starts.clear();
    starts.push_back(first);
    starts.push_back(end);
  }
  const int n_time_chunks = static_cast<int>(starts.size()) - 1;
  TimeChunkMemory memory = {nullptr, nullptr, nullptr, nullptr, nullptr};
  if (n_time_chunks > 1) {
    memory = time_chunk_memory(starts.data(), n_time_chunks,
                               split.n_pole_groups, n_poles, n_bins);
    // chunk 0 starts from a copy: the last chunk overwrites the states
    std::memcpy(memory.states, states, sizeof(real_t) * re_index(n_poles));
  }
  // The whole team even for fewer tasks: changing the size of the team
  // from call to call costs ~0.3 ms (i5-11500, 12 threads); the threads
  // without a task go straight to the end of the region.
  const int n_tasks = n_time_chunks * split.n_pole_groups;
  const TimeChunkStart *chunk_starts = starts.data();
  if (n_tasks > 1 && split.n_threads > 1) {
#pragma omp parallel num_threads(split.n_threads)
    run_split(args, axis, chunk_starts, n_time_chunks, split.n_pole_groups,
              n_poles, memory, voltage, voltage_threaded);
  } else {
    run_split(args, axis, chunk_starts, n_time_chunks, split.n_pole_groups,
              n_poles, memory, voltage, voltage_threaded);
  }
}

/**
 * Force how `wake_from_pole_residue` splits its calls, for tests and
 * measurements: `n_threads` threads (at most), `n_time_chunks` time
 * chunks (fewer if the time axis has fewer places a chunk can start) and
 * `n_pole_groups` pole groups (at most one per vector of poles and per
 * row of `voltage_threaded`). A zero leaves that choice to the kernel;
 * all zeros restore the automatic split. Not thread-safe: set it while no
 * call runs.
 */
extern "C" void blond_pole_residue_force_split(const int n_threads,
                                               const int n_time_chunks,
                                               const int n_pole_groups) {
  forced_split.n_threads = n_threads;
  forced_split.n_time_chunks = n_time_chunks;
  forced_split.n_pole_groups = n_pole_groups;
}
