/* Fused native LUT BitNet matmul (T-MAC / bitnet.cpp TL style).
 *
 * Ternary weights {-1,0,+1} are packed 2 bits/element, 4 per byte
 * (code = value+1, element j in bits 2j..2j+1: the I2_S/TQ2_0
 * layout).  Activations are quantized per token to int8
 * (absmax/127, as in BitNet b1.58 w1.58/a8).  For each token and
 * each group of 4 activations along K we precompute the table of
 * all 3^4 = 81 partial sums sum_j w_j*x_j; the matmul itself is
 * then table lookups and int32 adds only -- weights never
 * multiply anything.
 *
 * The point of this kernel vs the pure-torch BitLinearLUT is
 * fusion: lookup and accumulation happen in one loop with the
 * accumulators in registers, so no M*N*(K/4) gather intermediate
 * is ever materialized in memory.  Tokens are processed in
 * blocks of MB=4 so each streamed index byte feeds 4 lookups,
 * and columns in blocks of NB=32 so accumulators stay in
 * registers (8 zmm with AVX-512 gather, scalar otherwise).
 *
 * Weight layout for the matmul: prepare_idx() converts the
 * row-major packed weight [N][K/4] once into idx_t [K/4][N],
 * the base-3 index (0..80) of each group's 4 codes, transposed
 * so the inner loop streams it contiguously.  idx_t is
 * 0.25 byte/weight and replaces the packed weight at inference
 * time.  Preparation is amortized over calls with the same
 * weight, exactly like a model load.
 *
 * Build (standalone benchmark):
 *   cc -O3 -march=native -fopenmp -o lut_bitnet native/lut_bitnet.c -lm
 * Build (shared library for the ctypes wrapper):
 *   cc -O3 -march=native -fopenmp -shared -fPIC \
 *      -DLUT_BITNET_NO_MAIN -o _lut_bitnet.so native/lut_bitnet.c -lm
 *
 * Without -fopenmp everything still works single-threaded.
 * With AVX-512F the inner loop uses vpgatherdd; otherwise a
 * scalar fused loop (which the compiler may still vectorize).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX512F__)
#include <immintrin.h>
#define LUT_HAVE_AVX512 1
#endif

#define LUT_MB 4 /* tokens per block (index-byte reuse) */
#define LUT_NB 32 /* columns per block (register accumulators) */
#define LUT_SMALL_M 8 /* at/below this, parallelize over columns */

/* packed [N][G] -> idx_t [G][N], G = K/4.
 * idx = c0 + 3*c1 + 9*c2 + 27*c3 for codes c_j in {0,1,2}. */
void lut_bitnet_prepare_idx(const uint8_t *restrict packed,
                            uint8_t *restrict idx_t, int n, int g) {
    /* Tiled transpose through a stack staging tile: naive
     * strided byte writes to idx_t are cache-hostile.  Load a
     * 64x64 tile of packed, convert to base-3 indices, then
     * write each idx_t row segment contiguously. */
    for (int i0 = 0; i0 < n; i0 += 64)
        for (int j0 = 0; j0 < g; j0 += 64) {
            int imax = i0 + 64 < n ? i0 + 64 : n;
            int jmax = j0 + 64 < g ? j0 + 64 : g;
            uint8_t tile[64][64];
            for (int i = i0; i < imax; i++) {
                const uint8_t *row = packed + (size_t)i * g + j0;
                for (int j = j0; j < jmax; j++) {
                    uint8_t b = row[j - j0];
                    tile[i - i0][j - j0] = (uint8_t)(
                        (b & 3) + 3 * ((b >> 2) & 3) +
                        9 * ((b >> 4) & 3) + 27 * ((b >> 6) & 3));
                }
            }
            for (int j = j0; j < jmax; j++) {
                uint8_t *dst = idx_t + (size_t)j * n + i0;
                for (int i = i0; i < imax; i++)
                    dst[i - i0] = tile[i - i0][j - j0];
            }
        }
}

/* Quantize mm activation rows to int8 and build their tables.
 * tables: [mm][G][81] int32.  scales[j] gets act_scale *
 * weight_scale for the output rescale. */
static void build_tables(const float *restrict x, int m0, int mm,
                         int k, float weight_scale,
                         int32_t *restrict tables,
                         float *restrict scales, int8_t *restrict q) {
    int g = k / 4;
    for (int j = 0; j < mm; j++) {
        const float *xr = x + (size_t)(m0 + j) * k;
        float amax = 0.0f;
        for (int i = 0; i < k; i++) {
            float a = fabsf(xr[i]);
            if (a > amax) amax = a;
        }
        float scale = fmaxf(amax, 1e-5f) / 127.0f;
        scales[j] = scale * weight_scale;
        for (int i = 0; i < k; i++) {
            long v = lrintf(xr[i] / scale);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            q[i] = (int8_t)v;
        }
        int32_t *table = tables + (size_t)j * g * 81;
        for (int gg = 0; gg < g; gg++) {
            int a0 = q[4 * gg], a1 = q[4 * gg + 1];
            int a2 = q[4 * gg + 2], a3 = q[4 * gg + 3];
            int32_t *t = table + (size_t)gg * 81;
            int c = 0;
            /* c = (i0+1) + 3*(i1+1) + 9*(i2+1) + 27*(i3+1) */
            for (int i3 = -1; i3 <= 1; i3++)
                for (int i2 = -1; i2 <= 1; i2++)
                    for (int i1 = -1; i1 <= 1; i1++)
                        for (int i0 = -1; i0 <= 1; i0++)
                            t[c++] = i0 * a0 + i1 * a1 + i2 * a2 +
                                     i3 * a3;
        }
    }
}

/* Compute y[m0..m0+mm)[n0..n0+nb) from prebuilt tables.
 * The mm-specialized variants use named accumulator variables:
 * with an acc[mm][2] array GCC keeps home copies on the stack
 * and stores every accumulator back each iteration (measured
 * 40% slower); named __m512i variables stay in registers.
 * The generic compute_block below handles tails/odd shapes. */
#if defined(LUT_HAVE_AVX512)
#define LUT_GATHER_ADD(J)                                               \
    a##J##0 = _mm512_add_epi32(                                         \
        a##J##0, _mm512_i32gather_epi32(i0, t##J, 4));                  \
    a##J##1 = _mm512_add_epi32(                                         \
        a##J##1, _mm512_i32gather_epi32(i1, t##J, 4));                  \
    t##J += 81
#define LUT_STORE(J)                                                    \
    do {                                                                \
        __m512 s_ = _mm512_set1_ps(scales[J]);                          \
        float *yr_ = y + (size_t)(m0 + J) * n + n0;                     \
        _mm512_storeu_ps(yr_, _mm512_mul_ps(                            \
                                  _mm512_cvtepi32_ps(a##J##0), s_));    \
        _mm512_storeu_ps(yr_ + 16, _mm512_mul_ps(                       \
                                       _mm512_cvtepi32_ps(a##J##1),     \
                                       s_));                            \
    } while (0)
#define LUT_HEAD                                                        \
    const uint8_t *row = idx_t + n0;                                    \
    __m512i i0, i1;                                                     \
    (void)i0; (void)i1
#define LUT_LOAD_IDX                                                    \
    i0 = _mm512_cvtepu8_epi32(                                          \
        _mm_loadu_si128((const __m128i *)row));                         \
    i1 = _mm512_cvtepu8_epi32(                                          \
        _mm_loadu_si128((const __m128i *)(row + 16)));                  \
    row += n
#define LUT_SIG(MM)                                                     \
    __attribute__((noinline)) static void compute_block_##MM(           \
        const int32_t *restrict tables,                                 \
        const float *restrict scales,                                   \
        const uint8_t *restrict idx_t, float *y, int m0, int n,         \
        int n0, int g)

LUT_SIG(1) {
    __m512i a00 = _mm512_setzero_si512(), a01 = a00;
    const int32_t *t0 = tables;
    LUT_HEAD;
    for (int gg = 0; gg < g; gg++) {
        LUT_LOAD_IDX;
        LUT_GATHER_ADD(0);
    }
    LUT_STORE(0);
}
LUT_SIG(2) {
    __m512i a00 = _mm512_setzero_si512(), a01 = a00, a10 = a00,
            a11 = a00;
    const int32_t *t0 = tables, *t1 = tables + (size_t)g * 81;
    LUT_HEAD;
    for (int gg = 0; gg < g; gg++) {
        LUT_LOAD_IDX;
        LUT_GATHER_ADD(0);
        LUT_GATHER_ADD(1);
    }
    LUT_STORE(0);
    LUT_STORE(1);
}
LUT_SIG(4) {
    __m512i a00 = _mm512_setzero_si512(), a01 = a00, a10 = a00,
            a11 = a00, a20 = a00, a21 = a00, a30 = a00, a31 = a00;
    const int32_t *t0 = tables, *t1 = tables + (size_t)g * 81,
                  *t2 = tables + (size_t)2 * g * 81,
                  *t3 = tables + (size_t)3 * g * 81;
    LUT_HEAD;
    for (int gg = 0; gg < g; gg++) {
        LUT_LOAD_IDX;
        LUT_GATHER_ADD(0);
        LUT_GATHER_ADD(1);
        LUT_GATHER_ADD(2);
        LUT_GATHER_ADD(3);
    }
    LUT_STORE(0);
    LUT_STORE(1);
    LUT_STORE(2);
    LUT_STORE(3);
}
LUT_SIG(8) {
    __m512i a00 = _mm512_setzero_si512(), a01 = a00, a10 = a00,
            a11 = a00, a20 = a00, a21 = a00, a30 = a00, a31 = a00,
            a40 = a00, a41 = a00, a50 = a00, a51 = a00, a60 = a00,
            a61 = a00, a70 = a00, a71 = a00;
    const int32_t *t0 = tables, *t1 = tables + (size_t)g * 81,
                  *t2 = tables + (size_t)2 * g * 81,
                  *t3 = tables + (size_t)3 * g * 81,
                  *t4 = tables + (size_t)4 * g * 81,
                  *t5 = tables + (size_t)5 * g * 81,
                  *t6 = tables + (size_t)6 * g * 81,
                  *t7 = tables + (size_t)7 * g * 81;
    LUT_HEAD;
    for (int gg = 0; gg < g; gg++) {
        LUT_LOAD_IDX;
        LUT_GATHER_ADD(0);
        LUT_GATHER_ADD(1);
        LUT_GATHER_ADD(2);
        LUT_GATHER_ADD(3);
        LUT_GATHER_ADD(4);
        LUT_GATHER_ADD(5);
        LUT_GATHER_ADD(6);
        LUT_GATHER_ADD(7);
    }
    LUT_STORE(0);
    LUT_STORE(1);
    LUT_STORE(2);
    LUT_STORE(3);
    LUT_STORE(4);
    LUT_STORE(5);
    LUT_STORE(6);
    LUT_STORE(7);
}
#undef LUT_GATHER_ADD
#undef LUT_STORE
#undef LUT_HEAD
#undef LUT_LOAD_IDX
#undef LUT_SIG
#endif /* LUT_HAVE_AVX512 */

static void compute_block(const int32_t *restrict tables,
                          const float *restrict scales,
                          const uint8_t *restrict idx_t, float *y,
                          int m0, int mm, int n, int n0, int nb,
                          int g) {
#if defined(LUT_HAVE_AVX512)
    if (nb == LUT_NB) {
        if (mm == 1) return compute_block_1(tables, scales, idx_t, y, m0, n, n0, g);
        if (mm == 2) return compute_block_2(tables, scales, idx_t, y, m0, n, n0, g);
        if (mm == 4) return compute_block_4(tables, scales, idx_t, y, m0, n, n0, g);
        if (mm == 8) return compute_block_8(tables, scales, idx_t, y, m0, n, n0, g);
    }
#endif
    int32_t acc[LUT_SMALL_M][LUT_NB];
    memset(acc, 0, sizeof(acc));
    for (int gg = 0; gg < g; gg++) {
        const uint8_t *row = idx_t + (size_t)gg * n + n0;
        for (int j = 0; j < mm; j++) {
            const int32_t *tab = tables + ((size_t)j * g + gg) * 81;
            int32_t *a = acc[j];
            for (int i = 0; i < nb; i++) a[i] += tab[row[i]];
        }
    }
    for (int j = 0; j < mm; j++) {
        float *yr = y + (size_t)(m0 + j) * n + n0;
        for (int i = 0; i < nb; i++) yr[i] = acc[j][i] * scales[j];
    }
}

static int num_threads(int nthreads) {
#ifdef _OPENMP
    return nthreads > 0 ? nthreads : omp_get_max_threads();
#else
    (void)nthreads;
    return 1;
#endif
}

/* y[M][N] = x[M][K] @ W^T, W ternary with the given scale,
 * idx_t from lut_bitnet_prepare_idx.  K must be divisible by 4.
 * nthreads <= 0 means the OpenMP default.  Returns 0 on success,
 * nonzero on bad shapes or allocation failure. */
int lut_bitnet_matmul_idx(const float *restrict x,
                          const uint8_t *restrict idx_t,
                          float *restrict y, int m, int n, int k,
                          float weight_scale, int nthreads) {
    if (m <= 0 || n <= 0 || k <= 0 || k % 4 != 0) return 1;
    int g = k / 4;
    int nt = num_threads(nthreads);
    int nnb = (n + LUT_NB - 1) / LUT_NB;

    if (m <= LUT_SMALL_M) {
        /* Tables for all tokens once, then parallelize over
         * column blocks so even batch=1 uses every thread. */
        int32_t *tables = malloc((size_t)m * g * 81 * sizeof(int32_t));
        float *scales = malloc((size_t)m * sizeof(float));
        if (!tables || !scales) {
            free(tables);
            free(scales);
            return 2;
        }
#pragma omp parallel num_threads(nt)
        {
            int8_t *q = malloc((size_t)k);
#pragma omp for schedule(static)
            for (int j = 0; j < m; j++)
                build_tables(x, j, 1, k, weight_scale,
                             tables + (size_t)j * g * 81, scales + j,
                             q);
#pragma omp for schedule(dynamic, 1)
            for (int nb_i = 0; nb_i < nnb; nb_i++) {
                int n0 = nb_i * LUT_NB;
                int nb = n - n0 < LUT_NB ? n - n0 : LUT_NB;
                compute_block(tables, scales, idx_t, y, 0, m, n, n0,
                              nb, g);
            }
            free(q);
        }
        free(tables);
        free(scales);
        return 0;
    }

    /* Large batch: parallelize over token blocks; each thread
     * builds tables for its MB tokens and streams idx_t once
     * per block, feeding MB lookups per index byte. */
    int nblocks = (m + LUT_MB - 1) / LUT_MB;
    int oom = 0;
#pragma omp parallel num_threads(nt)
    {
        int32_t *tables =
            malloc((size_t)LUT_MB * g * 81 * sizeof(int32_t));
        int8_t *q = malloc((size_t)k);
        if (!tables || !q) {
#pragma omp atomic write
            oom = 1;
        } else {
#pragma omp for schedule(dynamic, 1)
            for (int b = 0; b < nblocks; b++) {
                int m0 = b * LUT_MB;
                int mm = m - m0 < LUT_MB ? m - m0 : LUT_MB;
                float scales[LUT_MB];
                build_tables(x, m0, mm, k, weight_scale, tables,
                             scales, q);
                for (int nb_i = 0; nb_i < nnb; nb_i++) {
                    int n0 = nb_i * LUT_NB;
                    int nb = n - n0 < LUT_NB ? n - n0 : LUT_NB;
                    compute_block(tables, scales, idx_t, y, m0, mm,
                                  n, n0, nb, g);
                }
            }
        }
        free(tables);
        free(q);
    }
    return oom ? 2 : 0;
}

#ifndef LUT_BITNET_NO_MAIN
/* ---- standalone benchmark harness ---- */

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint64_t rng_next(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static int cmp_double(const void *a, const void *b) {
    double d = *(const double *)a - *(const double *)b;
    return (d > 0) - (d < 0);
}

int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : 4096;
    int k = argc > 2 ? atoi(argv[2]) : 4096;
    if (n <= 0 || k <= 0 || k % 4 != 0) {
        fprintf(stderr, "usage: %s [N] [K]  (K divisible by 4)\n",
                argv[0]);
        return 1;
    }
    int g = k / 4;
    const float weight_scale = 0.01f;
    uint8_t *packed = malloc((size_t)n * g);
    uint8_t *idx_t = malloc((size_t)g * n);
    int8_t *w = malloc((size_t)n * k); /* ternary, for reference */
    if (!packed || !idx_t || !w) return 1;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < g; j++) {
            uint8_t b = 0;
            for (int t = 0; t < 4; t++) {
                int code = (int)(rng_next() % 3);
                w[(size_t)i * k + 4 * j + t] = (int8_t)(code - 1);
                b |= (uint8_t)(code << (2 * t));
            }
            packed[(size_t)i * g + j] = b;
        }
    double t0 = now_s();
    lut_bitnet_prepare_idx(packed, idx_t, n, g);
    double prepare_ms = (now_s() - t0) * 1e3;

    int batches[] = {1, 32, 512};
    int max_m = 512;
    float *x = malloc((size_t)max_m * k * sizeof(float));
    float *y = malloc((size_t)max_m * n * sizeof(float));
    if (!x || !y) return 1;
    for (size_t i = 0; i < (size_t)max_m * k; i++)
        x[i] = (float)((int)(rng_next() % 2000) - 1000) / 1000.0f;

    /* Verify against a naive reference with the same int8
     * activation quantization, on the first 7 tokens. */
    int vm = 7;
    if (lut_bitnet_matmul_idx(x, idx_t, y, vm, n, k, weight_scale,
                              1) != 0)
        return 1;
    double err2 = 0, ref2 = 0;
    for (int mm = 0; mm < vm; mm++) {
        const float *xr = x + (size_t)mm * k;
        float amax = 0;
        for (int i = 0; i < k; i++)
            if (fabsf(xr[i]) > amax) amax = fabsf(xr[i]);
        float scale = fmaxf(amax, 1e-5f) / 127.0f;
        for (int i = 0; i < n; i++) {
            long acc = 0;
            const int8_t *wr = w + (size_t)i * k;
            for (int j = 0; j < k; j++) {
                long qv = lrintf(xr[j] / scale);
                if (qv > 127) qv = 127;
                if (qv < -127) qv = -127;
                acc += (long)wr[j] * qv;
            }
            double ref = acc * (double)scale * weight_scale;
            double d = y[(size_t)mm * n + i] - ref;
            err2 += d * d;
            ref2 += ref * ref;
        }
    }
    double rel = sqrt(err2 / ref2);
    printf("lut_bitnet %dx%d avx512=%d omp_threads=%d "
           "prepare_idx=%.2f ms verify_rel_err=%.2e\n",
           n, k,
#ifdef LUT_HAVE_AVX512
           1,
#else
           0,
#endif
#ifdef _OPENMP
           omp_get_max_threads(),
#else
           1,
#endif
           prepare_ms, rel);
    if (rel > 1e-5) {
        fprintf(stderr, "verification failed\n");
        return 1;
    }
    printf("%6s %12s %12s\n", "batch", "1thr ms", "omp ms");
    for (int bi = 0; bi < 3; bi++) {
        int m = batches[bi];
        int reps = m == 1 ? 20 : (m == 32 ? 5 : 3);
        double med[2];
        for (int mode = 0; mode < 2; mode++) {
            double times[20];
            /* warmup */
            lut_bitnet_matmul_idx(x, idx_t, y, m, n, k,
                                  weight_scale, mode ? 0 : 1);
            for (int r = 0; r < reps; r++) {
                double s = now_s();
                lut_bitnet_matmul_idx(x, idx_t, y, m, n, k,
                                      weight_scale, mode ? 0 : 1);
                times[r] = (now_s() - s) * 1e3;
            }
            qsort(times, reps, sizeof(double), cmp_double);
            med[mode] = times[reps / 2];
        }
        printf("%6d %12.2f %12.2f  (y0=%.4f)\n", m, med[0], med[1],
               y[0]);
    }
    free(packed);
    free(idx_t);
    free(w);
    free(x);
    free(y);
    return 0;
}
#endif /* LUT_BITNET_NO_MAIN */
