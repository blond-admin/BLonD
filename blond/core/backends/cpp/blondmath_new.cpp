// Copyright CERN. This software is distributed under the
// terms of the GNU General Public Licence version 3 (GPL Version 3),
// copied verbatim in the file LICENSE.txt.
// In applying this licence, CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization or
// submit itself to any jurisdiction.
// Project website: http://blond.web.cern.ch/

/**
C++ Math library
@Author: Leonard Thiele
@Date: 27.04.2026
*/
#include "blond_common.h"
#include "openmp.h"
#include <vector>

extern "C" real_t sum_1d_array(const real_t *__restrict__ array_1,
                               const index_t n) {
  real_t acc = 0.0;

#pragma omp parallel for reduction(+ : acc)
  for (index_t idx = 0; idx < n; ++idx) {
    acc += array_1[idx];
  }

  return acc;
}

extern "C" real_t dot_product_1d_array(const real_t *__restrict__ array_1,
                                       const real_t *__restrict__ array_2,
                                       const index_t n) {
  real_t acc = 0.0;

#pragma omp parallel for reduction(+ : acc)
  for (index_t idx = 0; idx < n; ++idx) {
    acc += array_1[idx] * array_2[idx];
  }

  return acc;
}

extern "C" real_t
centred_dot_product_1d_array(const real_t *__restrict__ array_1,
                             const real_t offset_1,
                             const real_t *__restrict__ array_2,
                             const real_t offset_2, const index_t n) {
  real_t acc = 0.0;

  // Centre per element instead of in a temporary array: no copy of a
  // beam-sized input, and no cancellation as in dot(x, y) - n*mx*my.
#pragma omp parallel for reduction(+ : acc)
  for (index_t idx = 0; idx < n; ++idx) {
    acc += (array_1[idx] - offset_1) * (array_2[idx] - offset_2);
  }

  return acc;
}

// The first- and second-order phase-space sums in one pass, with
// x = dt - dt_offset and y = dE - dE_offset:
// sums = {sum(x), sum(y), sum(x^2), sum(y^2), sum(x * y)}.
//
// Reproducible: each thread sums a fixed share of the particles
// (schedule(static)) and the shares are added in thread order. An OpenMP
// `reduction` adds them in an unspecified order, so the last digits of
// repeated calls on one beam would differ.
extern "C" void phase_space_sums(const real_t *__restrict__ dt,
                                 const real_t *__restrict__ dE,
                                 const real_t dt_offset, const real_t dE_offset,
                                 const index_t n, real_t *__restrict__ sums) {
  constexpr int n_sums = 5;
  const int n_threads = omp_get_max_threads();
  std::vector<real_t> thread_sums(static_cast<size_t>(n_sums) * n_threads, 0.0);

#pragma omp parallel
  {
    real_t sum_x = 0.0;
    real_t sum_y = 0.0;
    real_t sum_xx = 0.0;
    real_t sum_yy = 0.0;
    real_t sum_xy = 0.0;

#pragma omp for schedule(static) nowait
    for (index_t idx = 0; idx < n; ++idx) {
      const real_t x = dt[idx] - dt_offset;
      const real_t y = dE[idx] - dE_offset;
      sum_x += x;
      sum_y += y;
      sum_xx += x * x;
      sum_yy += y * y;
      sum_xy += x * y;
    }

    real_t *own =
        &thread_sums[static_cast<size_t>(n_sums) * omp_get_thread_num()];
    own[0] = sum_x;
    own[1] = sum_y;
    own[2] = sum_xx;
    own[3] = sum_yy;
    own[4] = sum_xy;
  }

  for (int k = 0; k < n_sums; ++k) {
    sums[k] = 0.0;
    for (int thread = 0; thread < n_threads; ++thread) {
      sums[k] += thread_sums[static_cast<size_t>(n_sums) * thread + k];
    }
  }
}

// The phase-space sums {count, sum(x), sum(dE), sum(x^2), sum(dE^2),
// sum(x * dE)} of a single bucket, x is dt relative to its centre. The
// particles are weighted with 0 or 1 instead of branching, which the
// compiler can vectorise. Reproducible as `phase_space_sums`.
extern "C" void
phase_space_sums_one_bucket(const real_t *__restrict__ dt,
                            const real_t *__restrict__ dE, const index_t bucket,
                            const real_t t_start, const real_t t_bucket,
                            const index_t n, real_t *__restrict__ sums) {
  constexpr int n_sums = 6;
  const int n_threads = omp_get_max_threads();
  std::vector<real_t> thread_sums(static_cast<size_t>(n_sums) * n_threads, 0.0);
  const real_t inv_t_bucket = 1.0 / t_bucket;
  const real_t first = static_cast<real_t>(bucket);
  const real_t last = first + 1.0;
  const real_t centre = (first + 0.5) * t_bucket;

#pragma omp parallel
  {
    real_t count = 0.0;
    real_t sum_x = 0.0;
    real_t sum_y = 0.0;
    real_t sum_xx = 0.0;
    real_t sum_yy = 0.0;
    real_t sum_xy = 0.0;

#pragma omp for schedule(static) nowait
    for (index_t idx = 0; idx < n; ++idx) {
      const real_t t = dt[idx] - t_start;
      const real_t position = t * inv_t_bucket;
      const real_t from_first = position >= first ? 1.0 : 0.0;
      const real_t before_last = position < last ? 1.0 : 0.0;
      const real_t inside = from_first * before_last;
      const real_t x = (t - centre) * inside;
      const real_t y = dE[idx] * inside;
      count += inside;
      sum_x += x;
      sum_y += y;
      sum_xx += x * x;
      sum_yy += y * y;
      sum_xy += x * y;
    }

    real_t *own =
        &thread_sums[static_cast<size_t>(n_sums) * omp_get_thread_num()];
    own[0] = count;
    own[1] = sum_x;
    own[2] = sum_y;
    own[3] = sum_xx;
    own[4] = sum_yy;
    own[5] = sum_xy;
  }

  for (int k = 0; k < n_sums; ++k) {
    sums[k] = 0.0;
    for (int thread = 0; thread < n_threads; ++thread) {
      sums[k] += thread_sums[static_cast<size_t>(n_sums) * thread + k];
    }
  }
}

// The phase-space sums of each listed bucket in one pass. Bucket k starts
// at t_start + k * t_bucket, bucket_slots[k] is its row in `sums`, -1 if
// it is not listed; x is dt relative to the centre of the bucket. A row
// holds {count, sum(x), sum(dE), sum(x^2), sum(dE^2), sum(x * dE)}; row
// n_slots only counts the particles outside the listed buckets.
// Reproducible as `phase_space_sums`.
extern "C" void phase_space_sums_per_bucket(
    const real_t *__restrict__ dt, const real_t *__restrict__ dE,
    const int *__restrict__ bucket_slots, const index_t n_buckets,
    const index_t n_slots, const real_t t_start, const real_t t_bucket,
    const index_t n, real_t *__restrict__ sums) {
  constexpr index_t n_columns = 6;
  // Rows are 8 wide and one row is spare, so that two threads never write
  // to one cache line.
  constexpr index_t row_width = 8;
  const index_t table_size = (n_slots + 2) * row_width;
  const int n_threads = omp_get_max_threads();
  std::vector<real_t> tables(static_cast<size_t>(table_size) * n_threads, 0.0);
  const real_t inv_t_bucket = 1.0 / t_bucket;

#pragma omp parallel
  {
    real_t *table =
        &tables[static_cast<size_t>(table_size) * omp_get_thread_num()];

#pragma omp for schedule(static)
    for (index_t idx = 0; idx < n; ++idx) {
      const real_t t = dt[idx] - t_start;
      const real_t position = t * inv_t_bucket;
      index_t bucket = -1;
      index_t slot = -1;
      if (position >= 0.0 && position < static_cast<real_t>(n_buckets)) {
        bucket = static_cast<index_t>(position);
        slot = bucket_slots[bucket];
      }
      if (slot < 0) {
        table[n_slots * row_width] += 1.0;
        continue;
      }
      const real_t x = t - (static_cast<real_t>(bucket) + 0.5) * t_bucket;
      const real_t y = dE[idx];
      real_t *row = &table[slot * row_width];
      row[0] += 1.0;
      row[1] += x;
      row[2] += y;
      row[3] += x * x;
      row[4] += y * y;
      row[5] += x * y;
    }
  }

  for (index_t slot = 0; slot <= n_slots; ++slot) {
    for (index_t column = 0; column < n_columns; ++column) {
      real_t total = 0.0;
      for (int thread = 0; thread < n_threads; ++thread) {
        total += tables[static_cast<size_t>(table_size) * thread +
                        slot * row_width + column];
      }
      sums[slot * n_columns + column] = total;
    }
  }
}

extern "C" index_t count_flag(const int *__restrict__ flags, const int flag,
                              const index_t n) {
  index_t count = 0;

#pragma omp parallel for reduction(+ : count)
  for (index_t idx = 0; idx < n; ++idx) {
    count += static_cast<index_t>(flags[idx] == flag);
  }

  return count;
}
