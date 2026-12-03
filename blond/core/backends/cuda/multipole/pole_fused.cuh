// Copyright CERN. This software is distributed under the
// terms of the GNU General Public Licence version 3 (GPL Version 3),
// copied verbatim in the file LICENSE.txt.
// In applying this licence, CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization or
// submit itself to any jurisdiction.
// Project website: http://blond.web.cern.ch/

// Included by kernels.cu after pole_gemm.cuh (PoleGemmCall).
#pragma once

// ---------------------------------------------------------------------------
// The GEMM far field of pole_gemm.cuh, fused: a block holds a chunk of B
// tiles of K bins in shared memory and walks the poles in groups of
// FUSED_POLES. Per group it computes the tiles' own sums Z = H F_g, scans
// them into the states Y at every tile and adds Re(Y E_g) to the read-outs,
// which stay in registers across the groups; at the end the tiles' own
// wake (the Toeplitz T of pole_gemm.cuh) is added and every bin written
// once. Neither Z nor Y leave the chip: per bin, global memory sees the
// charge read and the voltage written, and per chunk and pole the scan's
// end and start state.
//
// The chunks are linked as the groups of pole_gemm.cuh: `pole_fused_reduce`
// writes each chunk's end state from zero, `pole_gemm_scan_stitch` chains
// them, `pole_fused_write` runs each chunk again from its true start and
// reads out. The first GEMM is done twice, once per pass; the read-out
// GEMM once.
//
// Shared memory, in doubles, rows padded so the fragment loads of the
// FP64 MMA (m8n8k4) hit distinct banks:
//   H [B][HS]      the tiles' charges h (halo, K bins), zero padded
//   Z [B][ZS]      Z of the group, overwritten by Y: [re (32) | im (32)]
//   W              F_g [HS][FS] in the first GEMM, E_g [64][ES] in the
//                  read-out
//   tz [K]         the summed wake by lag, T[r][k] = tz[k - r] (write)
//   types [B]      the step type after each tile (ints)
// ---------------------------------------------------------------------------
#define FUSED_THREADS 256
#define FUSED_WARPS (FUSED_THREADS / 32)
#define FUSED_POLES 32
#define FUSED_COLS (2 * FUSED_POLES)
#define FUSED_ZS (FUSED_COLS + 4) // A operand rows: 4 mod 16 doubles
#define FUSED_FS (FUSED_COLS + 8) // B operand rows: 8 mod 16 doubles
// Lanes per pole of the scan: FUSED_THREADS / FUSED_POLES.
#define FUSED_SCAN_LANES 8

// c += A[m0.., k] B[k, n0..] over k < kdim, for a warp tile of MF x NF
// fragments of 8 x 8; A and B row-major in shared memory. Fragment
// layout of mma.m8n8k4.f64: lane = 4 g + q holds C[g][2q], C[g][2q + 1].
template <int MF, int NF>
__device__ static inline void
fused_warp_mma(const real_t *__restrict__ a, const int lda,
               const real_t *__restrict__ b, const int ldb, const int m0,
               const int n0, const int kdim, real_t (&c)[MF][NF][2]) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, q = lane & 3;
#if __CUDA_ARCH__ >= 800
  for (int k0 = 0; k0 < kdim; k0 += 4) {
    real_t af[MF], bf[NF];
#pragma unroll
    for (int i = 0; i < MF; ++i)
      af[i] = a[(m0 + 8 * i + g) * lda + k0 + q];
#pragma unroll
    for (int j = 0; j < NF; ++j)
      bf[j] = b[(k0 + q) * ldb + n0 + 8 * j + g];
#pragma unroll
    for (int i = 0; i < MF; ++i)
#pragma unroll
      for (int j = 0; j < NF; ++j)
        asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
                     "{%0, %1}, {%2}, {%3}, {%0, %1};"
                     : "+d"(c[i][j][0]), "+d"(c[i][j][1])
                     : "d"(af[i]), "d"(bf[j]));
  }
#else // no FP64 tensor cores: the same fragments by FMAs
  for (int k = 0; k < kdim; ++k) {
#pragma unroll
    for (int i = 0; i < MF; ++i) {
      const real_t av = a[(m0 + 8 * i + g) * lda + k];
#pragma unroll
      for (int j = 0; j < NF; ++j) {
        const real_t *__restrict__ row = b + k * ldb + n0 + 8 * j + 2 * q;
        c[i][j][0] += av * row[0];
        c[i][j][1] += av * row[1];
      }
    }
  }
#endif
}

// Shared memory of a block, in bytes; mirrored by `_fused_smem_bytes` in
// pole_fused.py.
__host__ __device__ static inline int fused_hs(const int k) {
  return (k + 1 + 3) & ~3;
}

// One step of the scan out of chunk tile t (global tile gt): y <- a y +
// g z_t + inj h_last lb, plus the carried charge after tile 0; also the
// map's factor, big_a <- a big_a. Nothing past the last step.
__device__ static inline void fused_scan_step(
    real_t &yr, real_t &yi, real_t &big_ar, real_t &big_ai, const real_t zr,
    const real_t zi, const real_t h_last, const int type, const int gt,
    const int n_tiles, const int n_poles, const int p, const real_t inj,
    const real_t *__restrict__ a_re, const real_t *__restrict__ a_im,
    const real_t *__restrict__ g_re, const real_t *__restrict__ g_im,
    const real_t *__restrict__ lb_re, const real_t *__restrict__ lb_im,
    const real_t *__restrict__ carry_re, const real_t *__restrict__ carry_im) {
  if (gt >= n_tiles - 1)
    return;
  const size_t k = (size_t)type * n_poles + p;
  const real_t ar = a_re[k], ai = a_im[k];
  const real_t gr = g_re[k], gi = g_im[k];
  const real_t charge = inj * h_last;
  real_t nr = ar * yr - ai * yi + gr * zr - gi * zi + charge * lb_re[k];
  real_t ni = ar * yi + ai * yr + gr * zi + gi * zr + charge * lb_im[k];
  if (gt == 0) {
    nr += carry_re[p];
    ni += carry_im[p];
  }
  yr = nr;
  yi = ni;
  const real_t mr = ar * big_ar - ai * big_ai;
  big_ai = ar * big_ai + ai * big_ar;
  big_ar = mr;
}

template <bool kWrite>
__device__ static inline void pole_fused_pass(
    const PoleGemmCall *__restrict__ call, const long long *__restrict__ gather,
    const int n_bins, const int n_tiles, const int k_len, const int b_len,
    const int n_poles, const real_t *__restrict__ f,
    const real_t *__restrict__ e, const int *__restrict__ type_ids,
    const real_t *__restrict__ a_re, const real_t *__restrict__ a_im,
    const real_t *__restrict__ g_re, const real_t *__restrict__ g_im,
    const real_t *__restrict__ lb_re, const real_t *__restrict__ lb_im,
    const real_t *__restrict__ injection, const real_t *__restrict__ carry_re,
    const real_t *__restrict__ carry_im, real_t *__restrict__ edge_re,
    real_t *__restrict__ edge_im, real_t *__restrict__ last_row) {
  extern __shared__ real_t fused_smem[];
  const int hs = fused_hs(k_len);
  const int es = k_len + 8;
  const int w_size = max(hs * FUSED_FS, FUSED_COLS * es);
  real_t *__restrict__ h = fused_smem;
  real_t *__restrict__ z = h + b_len * hs;
  real_t *__restrict__ w = z + b_len * FUSED_ZS;
  real_t *__restrict__ tz = w + w_size;
  int *__restrict__ types = (int *)(tz + k_len);

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int chunk = blockIdx.x;
  const int t0 = chunk * b_len;
  const real_t factor = call->factor;
  const real_t *__restrict__ profile = call->profile;
  const int last_t = n_tiles - 1 - t0; // the grid's last tile, if in here
  const bool has_last = last_t >= 0 && last_t < b_len;

  for (int i = tid; i < b_len * hs; i += FUSED_THREADS) {
    const int t = i / hs, col = i - t * hs;
    const int gt = t0 + t;
    real_t v = 0;
    if (gt < n_tiles && col <= k_len) {
      const long long bin = gather[(long long)gt * (k_len + 1) + col];
      if (bin < n_bins)
        v = factor * profile[bin];
    }
    h[i] = v;
  }
  for (int t = tid; t < b_len; t += FUSED_THREADS)
    types[t] = t0 + t < n_tiles - 1 ? type_ids[t0 + t] : -1;
  if (kWrite)
    for (int d = tid; d < k_len; d += FUSED_THREADS)
      tz[d] = e[(size_t)2 * n_poles * k_len + d];
  __syncthreads();
  if (kWrite && has_last)
    for (int col = tid; col <= k_len; col += FUSED_THREADS)
      last_row[2 * n_poles + col] = h[last_t * hs + col];

  // the read-outs: one warp tile of 16 x 16 per warp, kept across groups
  const int v_cols = k_len / 16;
  const bool has_v = kWrite && warp < (b_len / 16) * v_cols;
  const int vm0 = (warp / v_cols) * 16, vn0 = (warp % v_cols) * 16;
  real_t v[2][2][2] = {};

  const int pp = tid / FUSED_SCAN_LANES; // the scan's pole in the group
  const int sl = tid % FUSED_SCAN_LANES; // and lane
  const int per_lane = b_len / FUSED_SCAN_LANES;
  const int tb = sl * per_lane, te = tb + per_lane;
  const int n_groups = (n_poles + FUSED_POLES - 1) / FUSED_POLES;
  for (int grp = 0; grp < n_groups; ++grp) {
    const int p0 = grp * FUSED_POLES;
    // F_g: rows r <= K of F, columns [re | im] of the group's poles
    for (int i = tid; i < hs * FUSED_COLS; i += FUSED_THREADS) {
      const int r = i / FUSED_COLS, col = i - r * FUSED_COLS;
      const int p = p0 + (col & (FUSED_POLES - 1));
      real_t val = 0;
      if (r <= k_len && p < n_poles)
        val =
            f[(size_t)r * 2 * n_poles + (col < FUSED_POLES ? 0 : n_poles) + p];
      w[r * FUSED_FS + col] = val;
    }
    __syncthreads();
    // Z = H F_g, warp tiles of 16 x 32
    const int n_z_tiles = (b_len / 16) * 2;
    for (int wt = warp; wt < n_z_tiles; wt += FUSED_WARPS) {
      const int m0 = (wt >> 1) * 16, n0 = (wt & 1) * 32;
      real_t c[2][4][2] = {};
      fused_warp_mma<2, 4>(h, hs, w, FUSED_FS, m0, n0, hs, c);
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int row = m0 + 8 * i + (lane >> 2);
          const int col = n0 + 8 * j + 2 * (lane & 3);
          z[row * FUSED_ZS + col] = c[i][j][0];
          z[row * FUSED_ZS + col + 1] = c[i][j][1];
        }
    }
    __syncthreads();
    // the scan: FUSED_SCAN_LANES lanes per pole, a run of tiles each
    {
      const int p = p0 + pp;
      const bool live = p < n_poles;
      const real_t inj = live ? injection[p] : (real_t)0;
      real_t big_ar = 1, big_ai = 0, br = 0, bi = 0;
      if (live)
        for (int t = tb; t < te; ++t)
          fused_scan_step(br, bi, big_ar, big_ai, z[t * FUSED_ZS + pp],
                          z[t * FUSED_ZS + FUSED_POLES + pp], h[t * hs + k_len],
                          types[t], t0 + t, n_tiles, n_poles, p, inj, a_re,
                          a_im, g_re, g_im, lb_re, lb_im, carry_re, carry_im);
      // inclusive scan of the lanes' maps y -> A y + b
      const unsigned all = 0xffffffffu;
      for (int offset = 1; offset < FUSED_SCAN_LANES; offset *= 2) {
        const real_t qr = __shfl_up_sync(all, big_ar, offset, FUSED_SCAN_LANES);
        const real_t qi = __shfl_up_sync(all, big_ai, offset, FUSED_SCAN_LANES);
        const real_t fr = __shfl_up_sync(all, br, offset, FUSED_SCAN_LANES);
        const real_t fi = __shfl_up_sync(all, bi, offset, FUSED_SCAN_LANES);
        if (sl >= offset) {
          br += big_ar * fr - big_ai * fi;
          bi += big_ar * fi + big_ai * fr;
          const real_t nr = big_ar * qr - big_ai * qi;
          big_ai = big_ar * qi + big_ai * qr;
          big_ar = nr;
        }
      }
      if (!kWrite) {
        if (live && sl == FUSED_SCAN_LANES - 1) {
          edge_re[(size_t)chunk * n_poles + p] = br;
          edge_im[(size_t)chunk * n_poles + p] = bi;
        }
      } else {
        // the map of the lanes before this one, then the true start
        const real_t xr = __shfl_up_sync(all, big_ar, 1, FUSED_SCAN_LANES);
        const real_t xi = __shfl_up_sync(all, big_ai, 1, FUSED_SCAN_LANES);
        const real_t yr0 = __shfl_up_sync(all, br, 1, FUSED_SCAN_LANES);
        const real_t yi0 = __shfl_up_sync(all, bi, 1, FUSED_SCAN_LANES);
        if (live) {
          const real_t sr = edge_re[(size_t)chunk * n_poles + p];
          const real_t si = edge_im[(size_t)chunk * n_poles + p];
          real_t yr = sr, yi = si;
          if (sl > 0) {
            yr = xr * sr - xi * si + yr0;
            yi = xr * si + xi * sr + yi0;
          }
          real_t dr = 1, di = 0; // unused map factor
          for (int t = tb; t < te; ++t) {
            real_t *__restrict__ zt = z + t * FUSED_ZS;
            const real_t zr = zt[pp], zi = zt[FUSED_POLES + pp];
            zt[pp] = yr; // Y: the state at tile t
            zt[FUSED_POLES + pp] = yi;
            fused_scan_step(yr, yi, dr, di, zr, zi, h[t * hs + k_len], types[t],
                            t0 + t, n_tiles, n_poles, p, inj, a_re, a_im, g_re,
                            g_im, lb_re, lb_im, carry_re, carry_im);
          }
        } else {
          for (int t = tb; t < te; ++t) {
            z[t * FUSED_ZS + pp] = 0;
            z[t * FUSED_ZS + FUSED_POLES + pp] = 0;
          }
        }
      }
    }
    __syncthreads();
    if (!kWrite)
      continue;
    if (has_last && tid < FUSED_POLES && p0 + tid < n_poles) {
      last_row[p0 + tid] = z[last_t * FUSED_ZS + tid];
      last_row[n_poles + p0 + tid] = z[last_t * FUSED_ZS + FUSED_POLES + tid];
    }
    // E_g: rows [E_re; -E_im] of the group's poles
    for (int i = tid; i < FUSED_COLS * k_len; i += FUSED_THREADS) {
      const int col = i / k_len, kk = i - col * k_len;
      const int p = p0 + (col & (FUSED_POLES - 1));
      real_t val = 0;
      if (p < n_poles)
        val = e[((size_t)(col < FUSED_POLES ? 0 : n_poles) + p) * k_len + kk];
      w[col * es + kk] = val;
    }
    __syncthreads();
    if (has_v)
      fused_warp_mma<2, 2>(z, FUSED_ZS, w, es, vm0, vn0, FUSED_COLS, v);
    __syncthreads();
  }
  if (!kWrite || !has_v)
    return;
  real_t *__restrict__ voltage = call->voltage;
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int row = vm0 + 8 * i + (lane >> 2);
        const int col = vn0 + 8 * j + 2 * (lane & 3) + half;
        real_t val = v[i][j][half];
        // the tile's own wake: T[r][col] = tz[col - r], r <= col
        const real_t *__restrict__ hrow = h + row * hs;
        for (int r = 0; r <= col; ++r)
          val += tz[col - r] * hrow[r];
        const int gt = t0 + row;
        const long long bin = (long long)gt * k_len + col;
        if (gt < n_tiles && bin < n_bins)
          voltage[bin] = val;
      }
}

// First pass: each chunk's end state, scanned from zero.
extern "C" __global__ void __launch_bounds__(FUSED_THREADS, 2)
    pole_fused_reduce(
        const PoleGemmCall *__restrict__ call,
        const long long *__restrict__ gather, const int n_bins,
        const int n_tiles, const int k_len, const int b_len, const int n_poles,
        const real_t *__restrict__ f, const real_t *__restrict__ e,
        const int *__restrict__ type_ids, const real_t *__restrict__ a_re,
        const real_t *__restrict__ a_im, const real_t *__restrict__ g_re,
        const real_t *__restrict__ g_im, const real_t *__restrict__ lb_re,
        const real_t *__restrict__ lb_im, const real_t *__restrict__ injection,
        const real_t *__restrict__ carry_re,
        const real_t *__restrict__ carry_im, real_t *__restrict__ end_re,
        real_t *__restrict__ end_im, real_t *__restrict__ last_row) {
  pole_fused_pass<false>(call, gather, n_bins, n_tiles, k_len, b_len, n_poles,
                         f, e, type_ids, a_re, a_im, g_re, g_im, lb_re, lb_im,
                         injection, carry_re, carry_im, end_re, end_im,
                         last_row);
}

// Second pass: from each chunk's true start, the read-outs of its bins.
extern "C" __global__ void __launch_bounds__(FUSED_THREADS, 2) pole_fused_write(
    const PoleGemmCall *__restrict__ call, const long long *__restrict__ gather,
    const int n_bins, const int n_tiles, const int k_len, const int b_len,
    const int n_poles, const real_t *__restrict__ f,
    const real_t *__restrict__ e, const int *__restrict__ type_ids,
    const real_t *__restrict__ a_re, const real_t *__restrict__ a_im,
    const real_t *__restrict__ g_re, const real_t *__restrict__ g_im,
    const real_t *__restrict__ lb_re, const real_t *__restrict__ lb_im,
    const real_t *__restrict__ injection, const real_t *__restrict__ carry_re,
    const real_t *__restrict__ carry_im, real_t *__restrict__ start_re,
    real_t *__restrict__ start_im, real_t *__restrict__ last_row) {
  pole_fused_pass<true>(call, gather, n_bins, n_tiles, k_len, b_len, n_poles, f,
                        e, type_ids, a_re, a_im, g_re, g_im, lb_re, lb_im,
                        injection, carry_re, carry_im, start_re, start_im,
                        last_row);
}

// The carried charge's read-outs of tile 0, bins 1 to `n_carried_bins`:
// one block per bin sums Re(carried . E) over the poles and adds it.
// Launched with GEMM_THREADS threads per block, after `pole_fused_write`.
extern "C" __global__ void
pole_fused_carried(const int tile_length, const int n_poles,
                   const real_t *__restrict__ carried_re,
                   const real_t *__restrict__ carried_im,
                   const real_t *__restrict__ e,
                   const PoleGemmCall *__restrict__ call) {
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
    call->voltage[column + 1] += partial[0];
}
