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
// tiles of K bins in shared memory and walks a slice of the poles in
// groups of FUSED_POLES. Per group it computes the tiles' own sums
// Z = H F_g, scans them into the states Y at every tile and adds
// Re(Y E_g) to the read-outs, which stay in registers across the groups;
// at the end the tiles' own wake (the Toeplitz T of pole_gemm.cuh) is
// added and every bin written once (or, with several slices of poles,
// added: the first pass zeroes the voltage). Neither Z nor Y leave the
// chip: per bin, global memory sees the charge read and the voltage
// written, and per chunk and pole the scan's end and start state.
//
// The chunks are linked as the groups of pole_gemm.cuh: `pole_fused_reduce`
// writes each chunk's end state from zero, `pole_gemm_scan_stitch` chains
// them, `pole_fused_write` runs each chunk again from its true start and
// reads out. The first GEMM is done twice, once per pass; the read-out
// GEMM once.
//
// Grid: (chunks, slices); a slice is `groups_per_slice` groups of poles,
// so that few chunks still fill the GPU.
//
// K and B are template parameters (the plan picks one of the
// instantiations at the end), so that every loop over the tile, the
// chunk and the GEMMs' k has a compile-time count.
//
// Shared memory, in doubles; MMA operand rows have a stride of 4 mod 16
// doubles, so that a half warp's fragment loads hit 16 distinct 8-byte
// banks. The scan's 8 lanes of a pole read rows PL apart; a skew of 2
// doubles per SKB rows (constant within the 4-row halves of a fragment)
// spreads them over distinct banks too.
//   H  [B][HS] + skew     the tiles' charges h (halo, K bins), zero padded
//   Z  [B][ZS] + skew     Z of the group, overwritten by Y: [re | im]
//   WF [HS][FS]           F_g, the first GEMM's B operand
//   WE [64][ES]           E_g, the read-out's B operand; aliases WF
//                         unless `split`, when both are loaded ahead
//                         (cp.async) while the previous phase computes
//   tz [K]                the summed wake by lag, T[r][k] = tz[k - r]
//   cf [2][n_types][CS]   the step coefficients (a, g, lb; re, im) of a
//                         group's poles by step type, double buffered;
//                         only if there are at most FUSED_MAX_TYPES types
//   types [B] + skew      the step type after each tile (ints)
//
// `prof`, if not null, gets per block the clock64 cycles spent in each
// phase (FUSED_PHASES), for the dev tools.
// ---------------------------------------------------------------------------
#define FUSED_THREADS 256
#define FUSED_WARPS (FUSED_THREADS / 32)
#define FUSED_POLES 32
#define FUSED_COLS (2 * FUSED_POLES)
#define FUSED_ZS (FUSED_COLS + 4)
#define FUSED_FS (FUSED_COLS + 4)
// Lanes per pole of the scan: FUSED_THREADS / FUSED_POLES.
#define FUSED_SCAN_LANES 8
#define FUSED_MAX_TYPES 4
#define FUSED_COEFS 6
// A step type's coefficients of a group, skewed by 2 doubles per type.
#define FUSED_CS (FUSED_COEFS * FUSED_POLES + 2)
// setup, wait F, GEMM 1, scan, wait E, GEMM 2, write, (unused)
#define FUSED_PHASES 8

template <int K, int B> struct FusedShape {
  static_assert(K % 16 == 0 && B % 16 == 0, "tiles of 16");
  static constexpr int HS = (K + 1 + 3) & ~3;
  static constexpr int ES = K + 4;
  static constexpr int PL = B / FUSED_SCAN_LANES; // tiles per scan lane
  static constexpr int SKB = PL > 4 ? PL : 4;     // rows per skew step
  static constexpr int SKEW = 2 * (B / SKB);
  static constexpr int H_SIZE = B * HS + SKEW;
  static constexpr int Z_SIZE = B * FUSED_ZS + SKEW;
  static constexpr int WF_SIZE = HS * FUSED_FS;
  static constexpr int WE_SIZE = FUSED_COLS * ES;
  __device__ static __forceinline__ int hrow(const int t) {
    return t * HS + 2 * (t / SKB);
  }
  __device__ static __forceinline__ int zrow(const int t) {
    return t * FUSED_ZS + 2 * (t / SKB);
  }
  __device__ static __forceinline__ int tix(const int t) { return t + t / SKB; }
};

// c += A[m0.., k] B[k, n0..] over k < KDIM, for a warp tile of MF x NF
// fragments of 8 x 8; A row-major with rows of LDA doubles skewed by 2 per
// SKB rows, B row-major with rows of LDB. Fragment layout of
// mma.m8n8k4.f64: lane = 4 g + q holds C[g][2q], C[g][2q + 1].
template <int MF, int NF, int LDA, int SKB, int LDB, int KDIM>
__device__ static __forceinline__ void
fused_mma(const real_t *__restrict__ a, const real_t *__restrict__ b,
          const int m0, const int n0, real_t (&c)[MF][NF][2]) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, q = lane & 3;
  int arow[MF];
#pragma unroll
  for (int i = 0; i < MF; ++i) {
    const int r = m0 + 8 * i + g;
    arow[i] = r * LDA + 2 * (r / SKB);
  }
#if __CUDA_ARCH__ >= 800
#pragma unroll
  for (int k0 = 0; k0 < KDIM; k0 += 4) {
    real_t af[MF], bf[NF];
#pragma unroll
    for (int i = 0; i < MF; ++i)
      af[i] = a[arow[i] + k0 + q];
#pragma unroll
    for (int j = 0; j < NF; ++j)
      bf[j] = b[(k0 + q) * LDB + n0 + 8 * j + g];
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
#pragma unroll 4
  for (int k = 0; k < KDIM; ++k) {
#pragma unroll
    for (int i = 0; i < MF; ++i) {
      const real_t av = a[arow[i] + k];
#pragma unroll
      for (int j = 0; j < NF; ++j) {
        const real_t *__restrict__ row = b + k * LDB + n0 + 8 * j + 2 * q;
        c[i][j][0] += av * row[0];
        c[i][j][1] += av * row[1];
      }
    }
  }
#endif
}

// An 8-byte copy global -> shared, asynchronous on sm_80+ (zero if not
// `valid`; `src` must still be a valid address).
__device__ static __forceinline__ void
fused_copy(real_t *dst, const real_t *__restrict__ src, const bool valid) {
#if __CUDA_ARCH__ >= 800
  const unsigned s = (unsigned)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(s),
               "l"(src), "r"(valid ? 8 : 0));
#else
  *dst = valid ? *src : (real_t)0;
#endif
}

__device__ static __forceinline__ void fused_commit() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

// Waits until at most N of this thread's committed copies are pending.
template <int N> __device__ static __forceinline__ void fused_wait() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

// The step coefficients of a pole by type: element `type * stride` of
// each array.
struct FusedCoef {
  const real_t *ar, *ai, *gr, *gi, *lr, *li;
  int stride;
};

// One step of the scan out of chunk tile t (global tile gt): y <- a y +
// g z_t + inj h_last lb, plus the carried charge after tile 0; also the
// map's factor, big_a <- a big_a. Nothing past the last step.
__device__ static __forceinline__ void fused_scan_step(
    real_t &yr, real_t &yi, real_t &big_ar, real_t &big_ai, const real_t zr,
    const real_t zi, const real_t h_last, const int type, const int gt,
    const int n_tiles, const FusedCoef &co, const real_t inj, const int p,
    const real_t *__restrict__ carry_re, const real_t *__restrict__ carry_im) {
  if (gt >= n_tiles - 1)
    return;
  const int k = type * co.stride;
  const real_t ar = co.ar[k], ai = co.ai[k];
  const real_t gr = co.gr[k], gi = co.gi[k];
  const real_t charge = inj * h_last;
  real_t nr = ar * yr - ai * yi + gr * zr - gi * zi + charge * co.lr[k];
  real_t ni = ar * yi + ai * yr + gr * zi + gi * zr + charge * co.li[k];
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

// F_g (rows r <= K of F, columns [re | im] of the group's poles) into
// `wf`, and the group's step coefficients of `n_types` types into `cf`.
template <int K, int B>
__device__ static __forceinline__ void
fused_stage_f(real_t *wf, real_t *cf, const int n_types,
              const real_t *__restrict__ f, const int p0, const int n_poles,
              const real_t *__restrict__ a_re, const real_t *__restrict__ a_im,
              const real_t *__restrict__ g_re, const real_t *__restrict__ g_im,
              const real_t *__restrict__ lb_re,
              const real_t *__restrict__ lb_im) {
  using S = FusedShape<K, B>;
  for (int i = threadIdx.x; i < S::HS * FUSED_COLS; i += FUSED_THREADS) {
    const int r = i / FUSED_COLS, col = i % FUSED_COLS;
    const int p = p0 + (col & (FUSED_POLES - 1));
    const bool valid = r <= K && p < n_poles;
    const real_t *src = valid ? f + (size_t)r * 2 * n_poles +
                                    (col < FUSED_POLES ? 0 : n_poles) + p
                              : f;
    fused_copy(wf + r * FUSED_FS + col, src, valid);
  }
  for (int i = threadIdx.x; i < n_types * FUSED_COEFS * FUSED_POLES;
       i += FUSED_THREADS) {
    const int type = i / (FUSED_COEFS * FUSED_POLES);
    const int rem = i - type * (FUSED_COEFS * FUSED_POLES);
    const int which = rem / FUSED_POLES;
    const int p = p0 + rem % FUSED_POLES;
    const real_t *arr = which == 0   ? a_re
                        : which == 1 ? a_im
                        : which == 2 ? g_re
                        : which == 3 ? g_im
                        : which == 4 ? lb_re
                                     : lb_im;
    const bool valid = p < n_poles;
    fused_copy(cf + type * FUSED_CS + rem,
               valid ? arr + (size_t)type * n_poles + p : arr, valid);
  }
}

// E_g (rows [E_re; -E_im] of the group's poles) into `we`.
template <int K, int B>
__device__ static __forceinline__ void
fused_stage_e(real_t *we, const real_t *__restrict__ e, const int p0,
              const int n_poles) {
  using S = FusedShape<K, B>;
  for (int i = threadIdx.x; i < FUSED_COLS * K; i += FUSED_THREADS) {
    const int col = i / K, kk = i % K;
    const int p = p0 + (col & (FUSED_POLES - 1));
    const bool valid = p < n_poles;
    const real_t *src =
        valid ? e + ((size_t)(col < FUSED_POLES ? 0 : n_poles) + p) * K + kk
              : e;
    fused_copy(we + col * S::ES + kk, src, valid);
  }
}

template <int K, int B, bool kWrite>
__device__ static __forceinline__ void pole_fused_pass(
    const PoleGemmCall *__restrict__ call, const long long *__restrict__ gather,
    const int n_bins, const int n_tiles, const int n_poles,
    const real_t *__restrict__ f, const real_t *__restrict__ e,
    const int *__restrict__ type_ids, const real_t *__restrict__ a_re,
    const real_t *__restrict__ a_im, const real_t *__restrict__ g_re,
    const real_t *__restrict__ g_im, const real_t *__restrict__ lb_re,
    const real_t *__restrict__ lb_im, const real_t *__restrict__ injection,
    const real_t *__restrict__ carry_re, const real_t *__restrict__ carry_im,
    real_t *__restrict__ edge_re, real_t *__restrict__ edge_im,
    real_t *__restrict__ last_row, const int split, const int n_types_smem,
    const int groups_per_slice, long long *__restrict__ prof) {
  using S = FusedShape<K, B>;
  extern __shared__ __align__(16) real_t fused_smem[];
  __shared__ long long phase_cycles[FUSED_PHASES];
  real_t *__restrict__ h = fused_smem;
  real_t *__restrict__ z = h + S::H_SIZE;
  real_t *wf = z + S::Z_SIZE;
  real_t *we = split ? wf + S::WF_SIZE : wf;
  real_t *__restrict__ tz =
      wf + (split ? S::WF_SIZE + S::WE_SIZE
                  : (S::WF_SIZE > S::WE_SIZE ? S::WF_SIZE : S::WE_SIZE));
  real_t *cf = tz + K;
  int *__restrict__ types = (int *)(cf + 2 * n_types_smem * FUSED_CS);

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int chunk = blockIdx.x, slice = blockIdx.y;
  const bool accumulate = gridDim.y > 1;
  const int t0 = chunk * B;
  const real_t factor = call->factor;
  const real_t *__restrict__ profile = call->profile;
  const int last_t = n_tiles - 1 - t0; // the grid's last tile, if in here
  const bool has_last = last_t >= 0 && last_t < B;
  const int n_groups = (n_poles + FUSED_POLES - 1) / FUSED_POLES;
  const int g_begin = slice * groups_per_slice;
  const int g_end = min(n_groups, g_begin + groups_per_slice);

  const bool prof_on = prof != nullptr;
  long long mark_time = 0;
  if (prof_on && tid == 0) {
    for (int ph = 0; ph < FUSED_PHASES; ++ph)
      phase_cycles[ph] = 0;
    mark_time = clock64();
  }
  auto mark = [&](const int ph) {
    if (prof_on && tid == 0) {
      const long long now = clock64();
      phase_cycles[ph] += now - mark_time;
      mark_time = now;
    }
  };

  if (split && g_begin < g_end) {
    // into the coefficient buffer the loop reads for g_begin
    fused_stage_f<K, B>(wf, cf + (g_begin & 1) * n_types_smem * FUSED_CS,
                        n_types_smem, f, g_begin * FUSED_POLES, n_poles, a_re,
                        a_im, g_re, g_im, lb_re, lb_im);
    fused_commit();
  }
  for (int i = tid; i < B * S::HS; i += FUSED_THREADS) {
    const int t = i / S::HS, col = i % S::HS;
    const int gt = t0 + t;
    real_t v = 0;
    if (gt < n_tiles && col <= K) {
      const long long bin = gather[(long long)gt * (K + 1) + col];
      if (bin < n_bins)
        v = factor * profile[bin];
    }
    h[S::hrow(t) + col] = v;
  }
  for (int t = tid; t < B; t += FUSED_THREADS)
    types[S::tix(t)] = t0 + t < n_tiles - 1 ? type_ids[t0 + t] : -1;
  if (kWrite && slice == 0)
    for (int d = tid; d < K; d += FUSED_THREADS)
      tz[d] = e[(size_t)2 * n_poles * K + d];
  if (!kWrite && accumulate && slice == 0) {
    real_t *__restrict__ voltage = call->voltage;
    for (int i = tid; i < B * K; i += FUSED_THREADS) {
      const long long bin = (long long)t0 * K + i;
      if (t0 + i / K < n_tiles && bin < n_bins)
        voltage[bin] = 0;
    }
  }
  __syncthreads();
  if (kWrite && has_last && slice == 0)
    for (int col = tid; col <= K; col += FUSED_THREADS)
      last_row[2 * n_poles + col] = h[S::hrow(last_t) + col];
  mark(0);

  // the read-outs: one warp tile of 16 x 16 per warp, kept across groups
  constexpr int V_COLS = K / 16;
  const bool has_v = kWrite && warp < (B / 16) * V_COLS;
  const int vm0 = (warp / V_COLS) * 16, vn0 = (warp % V_COLS) * 16;
  real_t v[2][2][2] = {};

  const int pp = tid / FUSED_SCAN_LANES; // the scan's pole in the group
  const int sl = tid % FUSED_SCAN_LANES; // and lane
  for (int grp = g_begin; grp < g_end; ++grp) {
    const int p0 = grp * FUSED_POLES;
    real_t *cg = cf + (grp & 1) * n_types_smem * FUSED_CS;
    if (!split) {
      fused_stage_f<K, B>(wf, cg, n_types_smem, f, p0, n_poles, a_re, a_im,
                          g_re, g_im, lb_re, lb_im);
      fused_commit();
    }
    fused_wait<0>();
    __syncthreads();
    mark(1);
    // Z = H F_g, warp tiles of 16 x 32
    constexpr int N_Z_TILES = (B / 16) * 2;
    for (int wt = warp; wt < N_Z_TILES; wt += FUSED_WARPS) {
      const int m0 = (wt >> 1) * 16, n0 = (wt & 1) * 32;
      real_t c[2][4][2] = {};
      fused_mma<2, 4, S::HS, S::SKB, FUSED_FS, S::HS>(h, wf, m0, n0, c);
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int row = m0 + 8 * i + (lane >> 2);
          const int col = n0 + 8 * j + 2 * (lane & 3);
          z[S::zrow(row) + col] = c[i][j][0];
          z[S::zrow(row) + col + 1] = c[i][j][1];
        }
    }
    __syncthreads();
    mark(2);
    const bool prefetch_f = split && grp + 1 < g_end;
    if (split && kWrite) {
      fused_stage_e<K, B>(we, e, p0, n_poles);
      fused_commit();
    }
    if (prefetch_f) {
      fused_stage_f<K, B>(wf, cf + ((grp + 1) & 1) * n_types_smem * FUSED_CS,
                          n_types_smem, f, p0 + FUSED_POLES, n_poles, a_re,
                          a_im, g_re, g_im, lb_re, lb_im);
      fused_commit();
    }
    // the scan: FUSED_SCAN_LANES lanes per pole, a run of PL tiles each
    {
      const int p = p0 + pp;
      const bool live = p < n_poles;
      FusedCoef co;
      if (n_types_smem > 0) {
        const real_t *base = cg + pp;
        co = {base,
              base + FUSED_POLES,
              base + 2 * FUSED_POLES,
              base + 3 * FUSED_POLES,
              base + 4 * FUSED_POLES,
              base + 5 * FUSED_POLES,
              FUSED_CS};
      } else {
        co = {a_re + p,  a_im + p,  g_re + p, g_im + p,
              lb_re + p, lb_im + p, n_poles};
      }
      const real_t inj = live ? injection[p] : (real_t)0;
      real_t big_ar = 1, big_ai = 0, br = 0, bi = 0;
      if (live) {
#pragma unroll
        for (int s = 0; s < S::PL; ++s) {
          const int t = sl * S::PL + s;
          const real_t *zt = z + S::zrow(t);
          fused_scan_step(br, bi, big_ar, big_ai, zt[pp], zt[FUSED_POLES + pp],
                          h[S::hrow(t) + K], types[S::tix(t)], t0 + t, n_tiles,
                          co, inj, p, carry_re, carry_im);
        }
      }
      // inclusive scan of the lanes' maps y -> A y + b
      const unsigned all = 0xffffffffu;
#pragma unroll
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
#pragma unroll
          for (int s = 0; s < S::PL; ++s) {
            const int t = sl * S::PL + s;
            real_t *zt = z + S::zrow(t);
            const real_t zr = zt[pp], zi = zt[FUSED_POLES + pp];
            zt[pp] = yr; // Y: the state at tile t
            zt[FUSED_POLES + pp] = yi;
            fused_scan_step(yr, yi, dr, di, zr, zi, h[S::hrow(t) + K],
                            types[S::tix(t)], t0 + t, n_tiles, co, inj, p,
                            carry_re, carry_im);
          }
        } else {
#pragma unroll
          for (int s = 0; s < S::PL; ++s) {
            const int t = sl * S::PL + s;
            z[S::zrow(t) + pp] = 0;
            z[S::zrow(t) + FUSED_POLES + pp] = 0;
          }
        }
      }
    }
    __syncthreads();
    mark(3);
    if (!kWrite)
      continue;
    if (has_last && tid < FUSED_POLES && p0 + tid < n_poles) {
      last_row[p0 + tid] = z[S::zrow(last_t) + tid];
      last_row[n_poles + p0 + tid] = z[S::zrow(last_t) + FUSED_POLES + tid];
    }
    if (!split) {
      fused_stage_e<K, B>(we, e, p0, n_poles);
      fused_commit();
    }
    if (prefetch_f)
      fused_wait<1>(); // E_g, not yet F of the next group
    else
      fused_wait<0>();
    __syncthreads();
    mark(4);
    if (has_v)
      fused_mma<2, 2, FUSED_ZS, S::SKB, S::ES, FUSED_COLS>(z, we, vm0, vn0, v);
    __syncthreads();
    mark(5);
  }
  if (kWrite && has_v) {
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
          if (slice == 0) {
            // the tile's own wake: T[r][col] = tz[col - r], r <= col
            const real_t *__restrict__ hrow = h + S::hrow(row);
            for (int r = 0; r <= col; ++r)
              val += tz[col - r] * hrow[r];
          }
          const int gt = t0 + row;
          const long long bin = (long long)gt * K + col;
          if (gt < n_tiles && bin < n_bins) {
            if (accumulate)
              atomicAdd(voltage + bin, val);
            else
              voltage[bin] = val;
          }
        }
  }
  if (prof_on) {
    __syncthreads();
    mark(6);
    if (tid == 0) {
      long long *out =
          prof + ((size_t)slice * gridDim.x + chunk) * FUSED_PHASES;
      for (int ph = 0; ph < FUSED_PHASES; ++ph)
        out[ph] = phase_cycles[ph];
    }
  }
}

#define FUSED_PARAMS                                                           \
  const PoleGemmCall *__restrict__ call, const long long *__restrict__ gather, \
      const int n_bins, const int n_tiles, const int n_poles,                  \
      const real_t *__restrict__ f, const real_t *__restrict__ e,              \
      const int *__restrict__ type_ids, const real_t *__restrict__ a_re,       \
      const real_t *__restrict__ a_im, const real_t *__restrict__ g_re,        \
      const real_t *__restrict__ g_im, const real_t *__restrict__ lb_re,       \
      const real_t *__restrict__ lb_im, const real_t *__restrict__ injection,  \
      const real_t *__restrict__ carry_re,                                     \
      const real_t *__restrict__ carry_im, real_t *__restrict__ edge_re,       \
      real_t *__restrict__ edge_im, real_t *__restrict__ last_row,             \
      const int split, const int n_types_smem, const int groups_per_slice,     \
      long long *__restrict__ prof
#define FUSED_ARGS                                                             \
  call, gather, n_bins, n_tiles, n_poles, f, e, type_ids, a_re, a_im, g_re,    \
      g_im, lb_re, lb_im, injection, carry_re, carry_im, edge_re, edge_im,     \
      last_row, split, n_types_smem, groups_per_slice, prof

// First pass: each chunk's end state, scanned from zero (`edge` = end).
// Second pass: from each chunk's true start (`edge` = start), the
// read-outs of its bins.
#define FUSED_INSTANCE(K, B)                                                   \
  extern "C" __global__ void __launch_bounds__(FUSED_THREADS, 2)               \
      pole_fused_reduce_k##K##_b##B(FUSED_PARAMS) {                            \
    pole_fused_pass<K, B, false>(FUSED_ARGS);                                  \
  }                                                                            \
  extern "C" __global__ void __launch_bounds__(FUSED_THREADS, 2)               \
      pole_fused_write_k##K##_b##B(FUSED_PARAMS) {                             \
    pole_fused_pass<K, B, true>(FUSED_ARGS);                                   \
  }

// (K, B) with B = chunk bins / K, chunks of 2048, 1024 and 512 bins;
// mirrored by `_FUSED_SHAPES` in pole_fused.py.
FUSED_INSTANCE(16, 128)
FUSED_INSTANCE(16, 64)
FUSED_INSTANCE(16, 32)
FUSED_INSTANCE(32, 64)
FUSED_INSTANCE(32, 32)
FUSED_INSTANCE(32, 16)
FUSED_INSTANCE(64, 32)
FUSED_INSTANCE(64, 16)
FUSED_INSTANCE(128, 16)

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
