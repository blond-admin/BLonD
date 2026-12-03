// Copyright CERN. This software is distributed under the
// terms of the GNU General Public Licence version 3 (GPL Version 3),
// copied verbatim in the file LICENSE.txt.
// In applying this licence, CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization or
// submit itself to any jurisdiction.
// Project website: http://blond.web.cern.ch/

// Included by kernels.cu, which defines real_t and index_t.
#pragma once

#include "pole_residue.cuh" // pole_cexp

// ---------------------------------------------------------------------------
// Far field of a pole-residue wake as tiled GEMMs, and the near field of
// the same model. Not part of the `Specials` parity contract; see
// `CudaNoParitySpecials.wake_from_pole_residue_gemm` in multipole/pole_gemm.py for
// the scheme. The bins are cut into tiles of K bins; per tile t the first
// GEMM gives Z_t, the tile's own sum over its bins for every pole, the scan
// carries the state Y_t from tile to tile:
//   Y_{t+1} = A Y_t + G Z_t + inj h_last LB   (+ the carried charge
//                                              after tile 0)
// and the second GEMM reads out [Y_t, h_t] . [E; T]. A, G and LB are
// tabulated per step type `type_ids[t]` (one per distinct gap between
// tiles; -1: the last tile, no step after it). The scan reduces, then
// scans: `pole_gemm_scan_reduce` runs each group of tiles from zero and
// keeps only its end state, `pole_gemm_scan_stitch` chains the groups with
// their propagators (tabulated in the plan), and `pole_gemm_scan_write`
// runs each group again from its true start and writes Y once. Z is read
// twice, Y written once; a scan that wrote Y and then fixed it up would
// move one more read and write of Y.
//
// A slab of tiles lives in one row-major workspace, a row per tile:
// [Y_re (poles) | Y_im (poles) | h (halo, then the K charges)], so both
// GEMMs read it in place; a row of Z is [Z_re | Z_im]. Tile indices into
// the plan's tables are global, `t_first` is the slab's first tile. Arrays
// over the poles are planar, except the interleaved complex `states` and
// `pole_dt`.

// Threads per block of the kernels here but the near field;
// _GEMM_THREADS in pole_gemm.py.
#define GEMM_THREADS 128

// What changes from call to call, read by the kernels from device memory
// so that one captured CUDA graph replays every call; `pole_gemm_set_call`
// fills it before the call.
struct PoleGemmCall {
  const real_t *profile;
  const real_t *carried_charge; // length 1
  real_t *states;               // interleaved complex
  real_t *voltage;
  real_t factor;
  real_t carried_bins; // the carried charge's lag, in bins, minus one
  real_t state_bins;   // the states' lag, in bins
  int carried_is_counterrotating;
};

// The call's arguments into `call`; launched with one thread, before the
// call's other kernels (or its graph). A kernel, not a copy: its
// arguments are taken at launch, and a copy in the stream would cost the
// GPU a few microseconds more per call.
extern "C" __global__ void pole_gemm_set_call(
    PoleGemmCall *__restrict__ call, const real_t *__restrict__ profile,
    const real_t *__restrict__ carried_charge, real_t *__restrict__ states,
    real_t *__restrict__ voltage, const real_t factor,
    const real_t carried_bins, const real_t state_bins,
    const int carried_is_counterrotating) {
  call->profile = profile;
  call->carried_charge = carried_charge;
  call->states = states;
  call->voltage = voltage;
  call->factor = factor;
  call->carried_bins = carried_bins;
  call->state_bins = state_bins;
  call->carried_is_counterrotating = carried_is_counterrotating;
}

__device__ static inline void pole_gemm_cmul(const real_t ar, const real_t ai,
                                             const real_t br, const real_t bi,
                                             real_t &cr, real_t &ci) {
  cr = ar * br - ai * bi;
  ci = ar * bi + ai * br;
}

// The slab's charges h into the workspace and, on the first slab
// (`n_poles` > 0), per pole: the carried charge at -1, the incoming state
// at -2 and the carried charge's injection after tile 0.
extern "C" __global__ void pole_gemm_prep(
    const PoleGemmCall *__restrict__ call, const long long *__restrict__ gather,
    const int n_bins, const int t_first, const int n_slab_tiles,
    const int tile_length, real_t *__restrict__ work, const int work_ld,
    const int h_col, const int n_poles, const real_t *__restrict__ pole_dt,
    const real_t *__restrict__ pair, const real_t *__restrict__ signs,
    const real_t tile_1_bins, real_t *__restrict__ state_re,
    real_t *__restrict__ state_im, real_t *__restrict__ carry_re,
    real_t *__restrict__ carry_im, real_t *__restrict__ carried_re,
    real_t *__restrict__ carried_im) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const real_t factor = call->factor;
  const int row_length = tile_length + 1;
  const long long n_charges = (long long)n_slab_tiles * row_length;
  if (i < n_charges) {
    const long long row = i / row_length;
    const int column = (int)(i - row * row_length);
    const long long bin =
        gather[((long long)t_first + row) * row_length + column];
    work[row * work_ld + h_col + column] =
        bin < n_bins ? factor * call->profile[bin] : (real_t)0;
    return;
  }
  const long long p = i - n_charges;
  if (p >= n_poles)
    return;
  const real_t dr = pole_dt[2 * p], di = pole_dt[2 * p + 1];
  const real_t flip = (signs[p] == -1 && call->carried_is_counterrotating)
                          ? (real_t)-1
                          : (real_t)1;
  const real_t charge = flip * pair[p] * call->carried_charge[0];
  const real_t carried_bins = call->carried_bins;
  const real_t state_bins = call->state_bins;
  const real_t *__restrict__ states = call->states;
  real_t er, ei;
  pole_cexp(dr * carried_bins, di * carried_bins, er, ei);
  const real_t cr = charge * er, ci = charge * ei;
  carried_re[p] = cr;
  carried_im[p] = ci;
  pole_cexp(dr * state_bins, di * state_bins, er, ei);
  pole_gemm_cmul(states[2 * p], states[2 * p + 1], er, ei, state_re[p],
                 state_im[p]);
  pole_cexp(dr * tile_1_bins, di * tile_1_bins, er, ei);
  pole_gemm_cmul(cr, ci, er, ei, carry_re[p], carry_im[p]);
}

// One step of the scan, from slab row `t` (global tile `tile`) to the
// next tile: y <- A y + G z_t + inj h_last LB, plus the carried charge
// after tile 0. `h_last` is the tile's last charge (factor included).
__device__ static inline void pole_gemm_scan_step(
    real_t &yr, real_t &yi, const real_t *__restrict__ z, const int z_ld,
    const int *__restrict__ type_ids, const real_t *__restrict__ h_last,
    const int h_ld, const real_t *__restrict__ a_re,
    const real_t *__restrict__ a_im, const real_t *__restrict__ g_re,
    const real_t *__restrict__ g_im, const real_t *__restrict__ lb_re,
    const real_t *__restrict__ lb_im, const real_t inj, const int t,
    const int tile, const int n_poles, const int p) {
  const size_t k = (size_t)type_ids[tile] * n_poles + p;
  const size_t z_row = (size_t)t * z_ld;
  const real_t zr = z[z_row + p], zi = z[z_row + n_poles + p];
  const real_t charge = inj * h_last[(size_t)t * h_ld];
  const real_t ar = a_re[k], ai = a_im[k];
  const real_t gr = g_re[k], gi = g_im[k];
  const real_t nr = ar * yr - ai * yi + gr * zr - gi * zi + charge * lb_re[k];
  const real_t ni = ar * yi + ai * yr + gr * zi + gi * zr + charge * lb_im[k];
  yr = nr;
  yi = ni;
}

// A pass of the scan over one group of tiles per thread, the pole fastest
// across threads (i = group * n_poles + p) so that small pole counts
// still fill whole blocks. The group covers slab rows [g L, (g + 1) L);
// rows from `n_step_tiles` on have no step after them (the last tile).
// Without `kWrite`, the pass starts from zero and keeps only the group's
// end state in `edge`; with it, the pass starts from the group's true
// start state in `edge` and writes Y, the state at each tile, into `y`.
template <bool kWrite>
__device__ static inline void pole_gemm_scan_pass(
    const real_t *__restrict__ z, const int z_ld,
    const int *__restrict__ type_ids, const real_t *__restrict__ h_last,
    const int h_ld, const real_t *__restrict__ a_re,
    const real_t *__restrict__ a_im, const real_t *__restrict__ g_re,
    const real_t *__restrict__ g_im, const real_t *__restrict__ lb_re,
    const real_t *__restrict__ lb_im, const real_t *__restrict__ injection,
    const real_t *__restrict__ carry_re, const real_t *__restrict__ carry_im,
    const int t_first, const int n_tiles, const int n_step_tiles,
    const int n_poles, const int group_length, const int n_groups,
    real_t *__restrict__ edge_re, real_t *__restrict__ edge_im,
    real_t *__restrict__ y, const int y_ld) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_groups * n_poles)
    return;
  const int group = i / n_poles;
  const int p = i - group * n_poles;
  int t = group * group_length;
  const int t_stop = min(t + group_length, n_tiles);
  const int t_steps = min(t_stop, n_step_tiles);
  const real_t inj = injection[p];
  real_t yr = 0, yi = 0;
  if (kWrite) {
    yr = edge_re[i];
    yi = edge_im[i];
  }
  if (t_first + t == 0 && t < t_steps) { // tile 0: the carried charge
    if (kWrite) {
      y[p] = yr;
      y[n_poles + p] = yi;
    }
    pole_gemm_scan_step(yr, yi, z, z_ld, type_ids, h_last, h_ld, a_re, a_im,
                        g_re, g_im, lb_re, lb_im, inj, 0, 0, n_poles, p);
    yr += carry_re[p];
    yi += carry_im[p];
    ++t;
  }
#pragma unroll 4
  for (; t < t_steps; ++t) {
    if (kWrite) {
      const size_t row = (size_t)t * y_ld;
      y[row + p] = yr;
      y[row + n_poles + p] = yi;
    }
    pole_gemm_scan_step(yr, yi, z, z_ld, type_ids, h_last, h_ld, a_re, a_im,
                        g_re, g_im, lb_re, lb_im, inj, t, t_first + t, n_poles,
                        p);
  }
  if (kWrite) {
    if (t < t_stop) { // the last tile: no step after it
      const size_t row = (size_t)t * y_ld;
      y[row + p] = yr;
      y[row + n_poles + p] = yi;
    }
  } else {
    edge_re[i] = yr;
    edge_im[i] = yi;
  }
}

// First pass: each group's end state, scanned from zero; Y is not
// written. Launched with GEMM_THREADS threads per block; the launch bound
// lifts the build's register cap, under which the unrolled loop spills.
extern "C" __global__ void __launch_bounds__(GEMM_THREADS)
    pole_gemm_scan_reduce(
        const real_t *__restrict__ z, const int z_ld,
        const int *__restrict__ type_ids, const real_t *__restrict__ h_last,
        const int h_ld, const real_t *__restrict__ a_re,
        const real_t *__restrict__ a_im, const real_t *__restrict__ g_re,
        const real_t *__restrict__ g_im, const real_t *__restrict__ lb_re,
        const real_t *__restrict__ lb_im, const real_t *__restrict__ injection,
        const real_t *__restrict__ carry_re,
        const real_t *__restrict__ carry_im, const int t_first,
        const int n_tiles, const int n_step_tiles, const int n_poles,
        const int group_length, const int n_groups, real_t *__restrict__ end_re,
        real_t *__restrict__ end_im) {
  pole_gemm_scan_pass<false>(
      z, z_ld, type_ids, h_last, h_ld, a_re, a_im, g_re, g_im, lb_re, lb_im,
      injection, carry_re, carry_im, t_first, n_tiles, n_step_tiles, n_poles,
      group_length, n_groups, end_re, end_im, nullptr, 0);
}

// Second pass: from each group's true start state, the state Y at every
// tile, written once. Launched with GEMM_THREADS threads per block (and
// bound, as the first pass).
extern "C" __global__ void __launch_bounds__(GEMM_THREADS) pole_gemm_scan_write(
    const real_t *__restrict__ z, const int z_ld,
    const int *__restrict__ type_ids, const real_t *__restrict__ h_last,
    const int h_ld, const real_t *__restrict__ a_re,
    const real_t *__restrict__ a_im, const real_t *__restrict__ g_re,
    const real_t *__restrict__ g_im, const real_t *__restrict__ lb_re,
    const real_t *__restrict__ lb_im, const real_t *__restrict__ injection,
    const real_t *__restrict__ carry_re, const real_t *__restrict__ carry_im,
    const int t_first, const int n_tiles, const int n_step_tiles,
    const int n_poles, const int group_length, const int n_groups,
    real_t *__restrict__ start_re, real_t *__restrict__ start_im,
    real_t *__restrict__ y, const int y_ld) {
  pole_gemm_scan_pass<true>(
      z, z_ld, type_ids, h_last, h_ld, a_re, a_im, g_re, g_im, lb_re, lb_im,
      injection, carry_re, carry_im, t_first, n_tiles, n_step_tiles, n_poles,
      group_length, n_groups, start_re, start_im, y, y_ld);
}

// The stitch over the groups: start_{g+1} = prop_g start_g + end_g from
// start_0 = `state`, with prop_g the group's propagator from the plan.
// `lanes` threads per pole (a power of two up to 32, so a pole's lanes
// share a warp) each fold a contiguous chunk of groups into one map
// s -> P s + E, scan the maps across the lanes with warp shuffles, and
// walk the chunk again from its true start. `state` ends as the state at
// the next slab's first tile. Launched with GEMM_THREADS threads per
// block, every thread of a warp taking part in the shuffles.
extern "C" __global__ void __launch_bounds__(GEMM_THREADS)
    pole_gemm_scan_stitch(
        const real_t *__restrict__ end_re, const real_t *__restrict__ end_im,
        const real_t *__restrict__ prop_re, const real_t *__restrict__ prop_im,
        const int n_groups, const int n_poles, const int lanes,
        real_t *__restrict__ state_re, real_t *__restrict__ state_im,
        real_t *__restrict__ start_re, real_t *__restrict__ start_im) {
  const unsigned all = 0xffffffffu;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int p = i / lanes;
  const int lane = i - p * lanes;
  const bool live = p < n_poles;
  const int chunk = (n_groups + lanes - 1) / lanes;
  const int g0 = live ? min(lane * chunk, n_groups) : 0;
  const int g1 = live ? min(g0 + chunk, n_groups) : 0;
  real_t pr = 1, pi = 0, er = 0, ei = 0;
#pragma unroll 4
  for (int g = g0; g < g1; ++g) {
    const size_t k = (size_t)g * n_poles + p;
    const real_t ar = prop_re[k], ai = prop_im[k];
    real_t nr, ni;
    pole_gemm_cmul(ar, ai, pr, pi, nr, ni);
    pr = nr;
    pi = ni;
    pole_gemm_cmul(ar, ai, er, ei, nr, ni);
    er = nr + end_re[k];
    ei = ni + end_im[k];
  }
  // inclusive scan of the maps: map_lane <- map_lane o map_{lane - offset}
  for (int offset = 1; offset < lanes; offset *= 2) {
    const real_t qr = __shfl_up_sync(all, pr, offset, lanes);
    const real_t qi = __shfl_up_sync(all, pi, offset, lanes);
    const real_t fr = __shfl_up_sync(all, er, offset, lanes);
    const real_t fi = __shfl_up_sync(all, ei, offset, lanes);
    if (lane >= offset) {
      real_t nr, ni;
      pole_gemm_cmul(pr, pi, fr, fi, nr, ni);
      er += nr;
      ei += ni;
      pole_gemm_cmul(pr, pi, qr, qi, nr, ni);
      pr = nr;
      pi = ni;
    }
  }
  // the map of all chunks before this one
  const real_t xr = __shfl_up_sync(all, pr, 1, lanes);
  const real_t xi = __shfl_up_sync(all, pi, 1, lanes);
  const real_t yr = __shfl_up_sync(all, er, 1, lanes);
  const real_t yi = __shfl_up_sync(all, ei, 1, lanes);
  if (!live)
    return;
  real_t sr = state_re[p], si = state_im[p];
  if (lane > 0) {
    real_t nr, ni;
    pole_gemm_cmul(xr, xi, sr, si, nr, ni);
    sr = nr + yr;
    si = ni + yi;
  }
#pragma unroll 4
  for (int g = g0; g < g1; ++g) {
    const size_t k = (size_t)g * n_poles + p;
    start_re[k] = sr;
    start_im[k] = si;
    real_t nr, ni;
    pole_gemm_cmul(prop_re[k], prop_im[k], sr, si, nr, ni);
    sr = nr + end_re[k];
    si = ni + end_im[k];
  }
  if (lane == lanes - 1) { // its chunk ends at the last group
    state_re[p] = sr;
    state_im[p] = si;
  }
}

// The slab's read-outs into `voltage`, from `bin_first` on. On the first
// slab, bins 1 to `n_carried_bins` of tile 0 also take the carried
// charge's read-outs, Re(carried . E) over the poles with E the rows
// [E_re; -E_im] of the read-out GEMM's [E_re; -E_im; T]: one block per such
// bin sums over the poles. The other blocks copy the remaining bins.
// Launched with GEMM_THREADS threads per block.
extern "C" __global__ void
pole_gemm_readout(const real_t *__restrict__ reads, const long long bin_first,
                  const long long n_slab_bins, const int n_carried_bins,
                  const int tile_length, const int n_poles,
                  const real_t *__restrict__ carried_re,
                  const real_t *__restrict__ carried_im,
                  const real_t *__restrict__ e,
                  const PoleGemmCall *__restrict__ call) {
  real_t *__restrict__ voltage = call->voltage;
  if ((int)blockIdx.x < n_carried_bins) {
    __shared__ real_t partial[GEMM_THREADS];
    const int column = blockIdx.x; // read-out of bin column + 1
    real_t sum = 0;
    for (int p = threadIdx.x; p < n_poles; p += blockDim.x)
      sum += carried_re[p] * e[(size_t)p * tile_length + column] +
             carried_im[p] * e[((size_t)n_poles + p) * tile_length + column];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half /= 2) {
      if (threadIdx.x < half)
        partial[threadIdx.x] += partial[threadIdx.x + half];
      __syncthreads();
    }
    if (threadIdx.x == 0)
      voltage[bin_first + column + 1] = reads[column + 1] + partial[0];
    return;
  }
  const long long i =
      (long long)(blockIdx.x - n_carried_bins) * blockDim.x + threadIdx.x;
  if (i >= n_slab_bins || (i >= 1 && i <= n_carried_bins))
    return;
  voltage[bin_first + i] = reads[i];
}

// Hand-over: the state one bin before the last bin, from the last tile's
// state and its charges but the last, h . M with M [length][poles]; a
// single tile also takes the carried charge, advanced by `last_offset`.
extern "C" __global__ void
pole_gemm_handover(const real_t *__restrict__ work, const int work_ld,
                   const int last_row, const int h_col, const int length,
                   const int n_poles, const real_t *__restrict__ m_re,
                   const real_t *__restrict__ m_im,
                   const real_t *__restrict__ advance_re,
                   const real_t *__restrict__ advance_im, const int single_tile,
                   const real_t *__restrict__ carried_re,
                   const real_t *__restrict__ carried_im,
                   const real_t *__restrict__ carried_advance_re,
                   const real_t *__restrict__ carried_advance_im,
                   const PoleGemmCall *__restrict__ call) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= n_poles)
    return;
  const size_t row = (size_t)last_row * work_ld;
  real_t hr, hi;
  pole_gemm_cmul(advance_re[p], advance_im[p], work[row + p],
                 work[row + n_poles + p], hr, hi);
#pragma unroll 8
  for (int j = 0; j < length; ++j) {
    const real_t charge = work[row + h_col + j];
    hr += charge * m_re[(size_t)j * n_poles + p];
    hi += charge * m_im[(size_t)j * n_poles + p];
  }
  if (single_tile) {
    real_t cr, ci;
    pole_gemm_cmul(carried_re[p], carried_im[p], carried_advance_re[p],
                   carried_advance_im[p], cr, ci);
    hr += cr;
    hi += ci;
  }
  call->states[2 * p] = hr;
  call->states[2 * p + 1] = hi;
}

#define POLE_NEAR_THREADS 256

// Near field of a pole-residue model: `voltage` += factor * (the taps at
// lags of +1, 0 and -1 bin applied to the bin's neighbours, where
// adjacent). The first bin also takes the carried charge's wake: the
// constant `carried_wake` or, with `n_carried_poles` > 0, summed over those
// poles as weight Re(residue exp(pole shift_dt)). Then the last bin's
// charge is carried to the next call. Launched with POLE_NEAR_THREADS
// threads per block.
extern "C" __global__ void pole_near_field(
    const real_t *__restrict__ profile, const real_t factor,
    const real_t *__restrict__ taps, const bool *__restrict__ adjacent,
    const int n_bins, real_t *__restrict__ carried_charge,
    const int n_carried_poles, const real_t *__restrict__ carried_poles,
    const real_t *__restrict__ carried_residues,
    const real_t *__restrict__ carried_weights, const real_t shift_dt,
    const real_t carried_wake, real_t *__restrict__ voltage) {
  __shared__ real_t partial[POLE_NEAR_THREADS];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (blockIdx.x == 0) { // the carried charge's wake at the first bin
    real_t sum = 0;
    for (int p = threadIdx.x; p < n_carried_poles; p += blockDim.x) {
      real_t er, ei;
      pole_cexp(carried_poles[2 * p] * shift_dt,
                carried_poles[2 * p + 1] * shift_dt, er, ei);
      sum += carried_weights[p] *
             (carried_residues[2 * p] * er - carried_residues[2 * p + 1] * ei);
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half /= 2) {
      if (threadIdx.x < half)
        partial[threadIdx.x] += partial[threadIdx.x + half];
      __syncthreads();
    }
  }
  if (i >= n_bins)
    return;
  real_t value = taps[1] * profile[i];
  if (i > 0 && adjacent[i - 1])
    value += taps[0] * profile[i - 1];
  if (i + 1 < n_bins && adjacent[i])
    value += taps[2] * profile[i + 1];
  value *= factor;
  if (i == 0) { // the only thread touching the carried charge
    const real_t wake = n_carried_poles > 0 ? partial[0] : carried_wake;
    value += carried_charge[0] * wake;
    carried_charge[0] = factor * profile[n_bins - 1];
  }
  voltage[i] += value;
}
