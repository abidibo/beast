/* kernels.c - quantized matmul kernels.
 *
 * Weights stay in their GGUF block-quantized form (mmap'd, read in place).
 * Activations are quantized once per matmul group to int8 blocks carrying
 * a scale (and block sums for the K-quant min/offset corrections), so the
 * inner loops are pure int8 dot products. On AVX2 these run through
 * maddubs/madd, and through vpdpbusd where AVX-512 VNNI is available.
 *
 * Every SIMD kernel has a scalar twin that doubles as the reference
 * implementation for the self-test (tests/test_kernels.c).
 */
#include "beast.h"
#include "quants.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __AVX2__
#include <immintrin.h>
#endif

/* ------------------------------------------------------------------ f16 -- */

static float f16_table[1 << 16];

static float f16_compute(uint16_t h) {
    int sign = h >> 15, exp = (h >> 10) & 31, man = h & 1023;
    float v;
    if (exp == 0)       v = ldexpf((float)man, -24);
    else if (exp == 31) v = man ? NAN : INFINITY;
    else                v = ldexpf((float)(man + 1024), exp - 25);
    return sign ? -v : v;
}

void kernels_init(void) {
    for (int i = 0; i < (1 << 16); i++) f16_table[i] = f16_compute((uint16_t)i);
}

float f16_to_f32(uint16_t h) { return f16_table[h]; }

/* block layouts live in quants.h (shared with the CUDA backend) */

size_t ggml_row_bytes(uint32_t t, int64_t n) {
    switch (t) {
    case GGML_TYPE_F32:  return (size_t)n * 4;
    case GGML_TYPE_F16:  return (size_t)n * 2;
    case GGML_TYPE_Q4_0: return (size_t)n / QK * sizeof(block_q4_0);
    case GGML_TYPE_Q4_1: return (size_t)n / QK * sizeof(block_q4_1);
    case GGML_TYPE_Q5_0: return (size_t)n / QK * sizeof(block_q5_0);
    case GGML_TYPE_Q5_1: return (size_t)n / QK * sizeof(block_q5_1);
    case GGML_TYPE_Q8_0: return (size_t)n / QK * sizeof(block_q8_0);
    case GGML_TYPE_Q4_K: return (size_t)n / QK_K * sizeof(block_q4_K);
    case GGML_TYPE_Q5_K: return (size_t)n / QK_K * sizeof(block_q5_K);
    case GGML_TYPE_Q6_K: return (size_t)n / QK_K * sizeof(block_q6_K);
    default: return 0;
    }
}

bool ggml_type_supported(uint32_t t) { return ggml_row_bytes(t, QK_K) != 0; }

/* kind of activation buffer each weight type consumes */
int kernels_act_kind(uint32_t t) {
    switch (t) {
    case GGML_TYPE_F32: case GGML_TYPE_F16: return 0;
    case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: return 2;
    default: return 1;
    }
}

/* ---------------------------------------------------- activation quantizing */

static void quantize_act32(blk_act32 *out, const float *x, int n) {
    for (int i = 0; i < n / QK; i++, x += QK) {
        float amax = 0;
        for (int j = 0; j < QK; j++) amax = fmaxf(amax, fabsf(x[j]));
        float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
        int sum = 0;
        for (int j = 0; j < QK; j++) {
            int q = (int)lrintf(x[j] * id);
            out[i].qs[j] = (int8_t)q;
            sum += q;
        }
        out[i].d = d;
        out[i].s = d * sum;
    }
}

static void quantize_act256(blk_act256 *out, const float *x, int n) {
    for (int i = 0; i < n / QK_K; i++, x += QK_K) {
        float amax = 0;
        for (int j = 0; j < QK_K; j++) amax = fmaxf(amax, fabsf(x[j]));
        float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
        for (int g = 0; g < QK_K / 16; g++) {
            int sum = 0;
            for (int j = 0; j < 16; j++) {
                int q = (int)lrintf(x[g * 16 + j] * id);
                out[i].qs[g * 16 + j] = (int8_t)q;
                sum += q;
            }
            out[i].bsums[g] = (int16_t)sum;
        }
        out[i].d = d;
    }
}

void acts_alloc(acts *a, int max_T, int max_n) {
    memset(a, 0, sizeof(*a));
    a->max_T = max_T;
    a->max_n = max_n;
    a->q8b = aligned_alloc(64, (size_t)max_T * (max_n / QK) * sizeof(blk_act32));
    a->q8k = aligned_alloc(64, (size_t)max_T * ((max_n + QK_K - 1) / QK_K) * sizeof(blk_act256));
    if (!a->q8b || !a->q8k) { fprintf(stderr, "oom\n"); exit(1); }
}

void acts_free(acts *a) { free(a->q8b); free(a->q8k); }

void acts_set(acts *a, const float *x, int T, int n) {
    assert(T <= a->max_T && n <= a->max_n && n % QK == 0);
    a->f32 = x;
    a->T = T;
    a->n = n;
    a->has_q8b = a->has_q8k = false;
}

static void acts_ensure(acts *a, int kind) {
    if (kind == 1 && !a->has_q8b) {
        for (int t = 0; t < a->T; t++)
            quantize_act32((blk_act32 *)a->q8b + (size_t)t * (a->n / QK),
                           a->f32 + (size_t)t * a->n, a->n);
        a->has_q8b = true;
    } else if (kind == 2 && !a->has_q8k) {
        assert(a->n % QK_K == 0);
        for (int t = 0; t < a->T; t++)
            quantize_act256((blk_act256 *)a->q8k + (size_t)t * (a->n / QK_K),
                            a->f32 + (size_t)t * a->n, a->n);
        a->has_q8k = true;
    }
}

/* ----------------------------------------------------------- scalar kernels */

typedef float (*vec_dot_fn)(const void *row, const void *act, int n);

static float dot_f32_scalar(const void *row, const void *act, int n) {
    const float *w = row, *x = act;
    float s = 0;
#pragma omp simd reduction(+ : s)
    for (int i = 0; i < n; i++) s += w[i] * x[i];
    return s;
}

static float dot_f16_scalar(const void *row, const void *act, int n) {
    const uint16_t *w = row;
    const float *x = act;
    float s = 0;
    for (int i = 0; i < n; i++) s += f16_table[w[i]] * x[i];
    return s;
}

static float dot_q4_0_scalar(const void *row, const void *act, int n) {
    const block_q4_0 *w = row;
    const blk_act32 *y = act;
    float acc = 0;
    for (int i = 0; i < n / QK; i++) {
        int sumi = 0;
        for (int j = 0; j < QK / 2; j++) {
            sumi += (w[i].qs[j] & 0xF) * y[i].qs[j];
            sumi += (w[i].qs[j] >> 4) * y[i].qs[j + 16];
        }
        acc += f16_table[w[i].d] * (y[i].d * sumi - 8.0f * y[i].s);
    }
    return acc;
}

static float dot_q4_1_scalar(const void *row, const void *act, int n) {
    const block_q4_1 *w = row;
    const blk_act32 *y = act;
    float acc = 0;
    for (int i = 0; i < n / QK; i++) {
        int sumi = 0;
        for (int j = 0; j < QK / 2; j++) {
            sumi += (w[i].qs[j] & 0xF) * y[i].qs[j];
            sumi += (w[i].qs[j] >> 4) * y[i].qs[j + 16];
        }
        acc += f16_table[w[i].d] * y[i].d * sumi + f16_table[w[i].m] * y[i].s;
    }
    return acc;
}

static float dot_q5_0_scalar(const void *row, const void *act, int n) {
    const block_q5_0 *w = row;
    const blk_act32 *y = act;
    float acc = 0;
    for (int i = 0; i < n / QK; i++) {
        uint32_t qh;
        memcpy(&qh, w[i].qh, 4);
        int sumi = 0;
        for (int j = 0; j < QK / 2; j++) {
            int x0 = (w[i].qs[j] & 0xF) | (((qh >> j) & 1) << 4);
            int x1 = (w[i].qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4);
            sumi += x0 * y[i].qs[j] + x1 * y[i].qs[j + 16];
        }
        acc += f16_table[w[i].d] * (y[i].d * sumi - 16.0f * y[i].s);
    }
    return acc;
}

static float dot_q5_1_scalar(const void *row, const void *act, int n) {
    const block_q5_1 *w = row;
    const blk_act32 *y = act;
    float acc = 0;
    for (int i = 0; i < n / QK; i++) {
        uint32_t qh;
        memcpy(&qh, w[i].qh, 4);
        int sumi = 0;
        for (int j = 0; j < QK / 2; j++) {
            int x0 = (w[i].qs[j] & 0xF) | (((qh >> j) & 1) << 4);
            int x1 = (w[i].qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4);
            sumi += x0 * y[i].qs[j] + x1 * y[i].qs[j + 16];
        }
        acc += f16_table[w[i].d] * y[i].d * sumi + f16_table[w[i].m] * y[i].s;
    }
    return acc;
}

static float dot_q8_0_scalar(const void *row, const void *act, int n) {
    const block_q8_0 *w = row;
    const blk_act32 *y = act;
    float acc = 0;
    for (int i = 0; i < n / QK; i++) {
        int sumi = 0;
        for (int j = 0; j < QK; j++) sumi += w[i].qs[j] * y[i].qs[j];
        acc += f16_table[w[i].d] * y[i].d * sumi;
    }
    return acc;
}

static float dot_q4_K_scalar(const void *row, const void *act, int n) {
    const block_q4_K *w = row;
    const blk_act256 *y = act;
    float acc = 0;
    for (int i = 0; i < n / QK_K; i++) {
        const float d = f16_table[w[i].d] * y[i].d;
        const float dmin = f16_table[w[i].dmin] * y[i].d;
        const uint8_t *q = w[i].qs;
        const int8_t *q8 = y[i].qs;
        int isum = 0, imins = 0;
        for (int j = 0; j < QK_K / 64; j++) {   /* 64 elems per iteration */
            uint8_t sc1, mn1, sc2, mn2;
            get_scale_min_k4(2 * j + 0, w[i].scales, &sc1, &mn1);
            get_scale_min_k4(2 * j + 1, w[i].scales, &sc2, &mn2);
            int s1 = 0, s2 = 0;
            for (int l = 0; l < 32; l++) {
                s1 += (q[l] & 0xF) * q8[l];
                s2 += (q[l] >> 4) * q8[l + 32];
            }
            isum += sc1 * s1 + sc2 * s2;
            imins += mn1 * (y[i].bsums[4 * j + 0] + y[i].bsums[4 * j + 1]) +
                     mn2 * (y[i].bsums[4 * j + 2] + y[i].bsums[4 * j + 3]);
            q += 32;
            q8 += 64;
        }
        acc += d * isum - dmin * imins;
    }
    return acc;
}

static float dot_q5_K_scalar(const void *row, const void *act, int n) {
    const block_q5_K *w = row;
    const blk_act256 *y = act;
    float acc = 0;
    for (int i = 0; i < n / QK_K; i++) {
        const float d = f16_table[w[i].d] * y[i].d;
        const float dmin = f16_table[w[i].dmin] * y[i].d;
        const uint8_t *q = w[i].qs, *qh = w[i].qh;
        const int8_t *q8 = y[i].qs;
        int isum = 0, imins = 0;
        for (int j = 0; j < QK_K / 64; j++) {
            uint8_t sc1, mn1, sc2, mn2;
            get_scale_min_k4(2 * j + 0, w[i].scales, &sc1, &mn1);
            get_scale_min_k4(2 * j + 1, w[i].scales, &sc2, &mn2);
            int b1 = 1 << (2 * j), b2 = 2 << (2 * j);
            int s1 = 0, s2 = 0;
            for (int l = 0; l < 32; l++) {
                s1 += ((q[l] & 0xF) | (qh[l] & b1 ? 16 : 0)) * q8[l];
                s2 += ((q[l] >> 4) | (qh[l] & b2 ? 16 : 0)) * q8[l + 32];
            }
            isum += sc1 * s1 + sc2 * s2;
            imins += mn1 * (y[i].bsums[4 * j + 0] + y[i].bsums[4 * j + 1]) +
                     mn2 * (y[i].bsums[4 * j + 2] + y[i].bsums[4 * j + 3]);
            q += 32;
            q8 += 64;
        }
        acc += d * isum - dmin * imins;
    }
    return acc;
}

static float dot_q6_K_scalar(const void *row, const void *act, int n) {
    const block_q6_K *w = row;
    const blk_act256 *y = act;
    float acc = 0;
    for (int i = 0; i < n / QK_K; i++) {
        const float d = f16_table[w[i].d] * y[i].d;
        const uint8_t *ql = w[i].ql, *qh = w[i].qh;
        const int8_t *q8 = y[i].qs;
        int32_t gsum[16] = {0};
        for (int half = 0; half < 2; half++) {
            int p = half * 128;
            for (int l = 0; l < 32; l++) {
                int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                gsum[(p + l) / 16] += q1 * q8[p + l];
                gsum[(p + l + 32) / 16] += q2 * q8[p + l + 32];
                gsum[(p + l + 64) / 16] += q3 * q8[p + l + 64];
                gsum[(p + l + 96) / 16] += q4 * q8[p + l + 96];
            }
            ql += 64;
            qh += 32;
        }
        int32_t isum = 0;
        for (int g = 0; g < 16; g++) isum += w[i].scales[g] * gsum[g];
        acc += d * isum;
    }
    return acc;
}

/* ------------------------------------------------------------ AVX2 kernels */

#ifdef __AVX2__

static inline float hsum_ps(__m256 v) {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
    return _mm_cvtss_f32(lo);
}

static inline int hsum_epi32(__m256i v) {
    __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
    return _mm_cvtsi128_si32(lo);
}

/* sum of u[i]*s[i] over 32 bytes as 8 x i32 (u unsigned, s signed) */
static inline __m256i dot_us8(__m256i u, __m256i s) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
#endif
}

/* expand 16 packed nibble bytes into 32 bytes: low nibbles then high nibbles */
static inline __m256i nibbles32(const uint8_t *qs) {
    __m128i lo = _mm_loadu_si128((const __m128i *)qs);
    __m256i v = _mm256_set_m128i(_mm_srli_epi16(lo, 4), lo);
    return _mm256_and_si256(v, _mm256_set1_epi8(0xF));
}

static float dot_f32_avx2(const void *row, const void *act, int n) {
    const float *w = row, *x = act;
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), acc);
    float s = hsum_ps(acc);
    for (; i < n; i++) s += w[i] * x[i];
    return s;
}

static float dot_f16_avx2(const void *row, const void *act, int n) {
    const uint16_t *w = row;
    const float *x = act;
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 wf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i)));
        acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + i), acc);
    }
    float s = hsum_ps(acc);
    for (; i < n; i++) s += f16_table[w[i]] * x[i];
    return s;
}

static float dot_q4_0_avx2(const void *row, const void *act, int n) {
    const block_q4_0 *w = row;
    const blk_act32 *y = act;
    __m256 acc = _mm256_setzero_ps();
    float summs = 0;
    for (int i = 0; i < n / QK; i++) {
        const float d = f16_table[w[i].d];
        summs += d * y[i].s;
        __m256i q8 = _mm256_loadu_si256((const __m256i *)y[i].qs);
        __m256i si = dot_us8(nibbles32(w[i].qs), q8);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * y[i].d), _mm256_cvtepi32_ps(si), acc);
    }
    return hsum_ps(acc) - 8.0f * summs;
}

/* expand the 32 bits of qh into bytes of 0x10 (the 5th quant bit) */
static inline __m256i fifth_bits(const uint8_t *qh) {
    const __m256i shuf = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                           0x0101010101010101LL, 0x0000000000000000LL);
    const __m256i sel = _mm256_set1_epi64x((int64_t)0x8040201008040201ULL);
    uint32_t bits;
    memcpy(&bits, qh, 4);
    __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi32((int32_t)bits), shuf);
    v = _mm256_cmpeq_epi8(_mm256_and_si256(v, sel), sel);
    return _mm256_and_si256(v, _mm256_set1_epi8(0x10));
}

static float dot_q5_0_avx2(const void *row, const void *act, int n) {
    const block_q5_0 *w = row;
    const blk_act32 *y = act;
    __m256 acc = _mm256_setzero_ps();
    float summs = 0;
    for (int i = 0; i < n / QK; i++) {
        const float d = f16_table[w[i].d];
        summs += d * y[i].s;
        __m256i q5 = _mm256_or_si256(nibbles32(w[i].qs), fifth_bits(w[i].qh));
        __m256i q8 = _mm256_loadu_si256((const __m256i *)y[i].qs);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * y[i].d),
                              _mm256_cvtepi32_ps(dot_us8(q5, q8)), acc);
    }
    return hsum_ps(acc) - 16.0f * summs;
}

static float dot_q5_1_avx2(const void *row, const void *act, int n) {
    const block_q5_1 *w = row;
    const blk_act32 *y = act;
    __m256 acc = _mm256_setzero_ps();
    float summs = 0;
    for (int i = 0; i < n / QK; i++) {
        summs += f16_table[w[i].m] * y[i].s;
        __m256i q5 = _mm256_or_si256(nibbles32(w[i].qs), fifth_bits(w[i].qh));
        __m256i q8 = _mm256_loadu_si256((const __m256i *)y[i].qs);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(f16_table[w[i].d] * y[i].d),
                              _mm256_cvtepi32_ps(dot_us8(q5, q8)), acc);
    }
    return hsum_ps(acc) + summs;
}

static float dot_q4_1_avx2(const void *row, const void *act, int n) {
    const block_q4_1 *w = row;
    const blk_act32 *y = act;
    __m256 acc = _mm256_setzero_ps();
    float summs = 0;
    for (int i = 0; i < n / QK; i++) {
        summs += f16_table[w[i].m] * y[i].s;
        __m256i q8 = _mm256_loadu_si256((const __m256i *)y[i].qs);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(f16_table[w[i].d] * y[i].d),
                              _mm256_cvtepi32_ps(dot_us8(nibbles32(w[i].qs), q8)), acc);
    }
    return hsum_ps(acc) + summs;
}

static float dot_q8_0_avx2(const void *row, const void *act, int n) {
    const block_q8_0 *w = row;
    const blk_act32 *y = act;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / QK; i++) {
        __m256i wq = _mm256_loadu_si256((const __m256i *)w[i].qs);
        __m256i q8 = _mm256_loadu_si256((const __m256i *)y[i].qs);
        /* maddubs needs an unsigned operand: |w| * sign(q8, w) */
        __m256i si = dot_us8(_mm256_sign_epi8(wq, wq), _mm256_sign_epi8(q8, wq));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(f16_table[w[i].d] * y[i].d),
                              _mm256_cvtepi32_ps(si), acc);
    }
    return hsum_ps(acc);
}

static float dot_q4_K_avx2(const void *row, const void *act, int n) {
    const block_q4_K *w = row;
    const blk_act256 *y = act;
    float acc = 0;
    for (int i = 0; i < n / QK_K; i++) {
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; j++) get_scale_min_k4(j, w[i].scales, &sc[j], &mn[j]);
        int imins = 0;
        for (int j = 0; j < 8; j++)
            imins += mn[j] * (y[i].bsums[2 * j] + y[i].bsums[2 * j + 1]);
        const uint8_t *q = w[i].qs;
        const int8_t *q8 = y[i].qs;
        __m256i isum = _mm256_setzero_si256();
        for (int j = 0; j < 4; j++) {
            __m256i qv = _mm256_loadu_si256((const __m256i *)q);
            __m256i lo = _mm256_and_si256(qv, _mm256_set1_epi8(0xF));
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), _mm256_set1_epi8(0xF));
            __m256i p1 = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)q8));
            __m256i p2 = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(q8 + 32)));
            isum = _mm256_add_epi32(isum, _mm256_madd_epi16(p1, _mm256_set1_epi16(sc[2 * j])));
            isum = _mm256_add_epi32(isum, _mm256_madd_epi16(p2, _mm256_set1_epi16(sc[2 * j + 1])));
            q += 32;
            q8 += 64;
        }
        acc += f16_table[w[i].d] * y[i].d * hsum_epi32(isum) -
               f16_table[w[i].dmin] * y[i].d * imins;
    }
    return acc;
}

static float dot_q5_K_avx2(const void *row, const void *act, int n) {
    const block_q5_K *w = row;
    const blk_act256 *y = act;
    float acc = 0;
    for (int i = 0; i < n / QK_K; i++) {
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; j++) get_scale_min_k4(j, w[i].scales, &sc[j], &mn[j]);
        int imins = 0;
        for (int j = 0; j < 8; j++)
            imins += mn[j] * (y[i].bsums[2 * j] + y[i].bsums[2 * j + 1]);
        const uint8_t *q = w[i].qs;
        const int8_t *q8 = y[i].qs;
        __m256i qhv = _mm256_loadu_si256((const __m256i *)w[i].qh);
        __m256i isum = _mm256_setzero_si256();
        for (int j = 0; j < 4; j++) {
            __m256i qv = _mm256_loadu_si256((const __m256i *)q);
            __m256i lo = _mm256_and_si256(qv, _mm256_set1_epi8(0xF));
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), _mm256_set1_epi8(0xF));
            __m256i h1 = _mm256_slli_epi16(
                _mm256_and_si256(_mm256_srli_epi16(qhv, 2 * j), _mm256_set1_epi8(1)), 4);
            __m256i h2 = _mm256_slli_epi16(
                _mm256_and_si256(_mm256_srli_epi16(qhv, 2 * j + 1), _mm256_set1_epi8(1)), 4);
            lo = _mm256_or_si256(lo, h1);
            hi = _mm256_or_si256(hi, h2);
            __m256i p1 = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)q8));
            __m256i p2 = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(q8 + 32)));
            isum = _mm256_add_epi32(isum, _mm256_madd_epi16(p1, _mm256_set1_epi16(sc[2 * j])));
            isum = _mm256_add_epi32(isum, _mm256_madd_epi16(p2, _mm256_set1_epi16(sc[2 * j + 1])));
            q += 32;
            q8 += 64;
        }
        acc += f16_table[w[i].d] * y[i].d * hsum_epi32(isum) -
               f16_table[w[i].dmin] * y[i].d * imins;
    }
    return acc;
}

static float dot_q6_K_avx2(const void *row, const void *act, int n) {
    const block_q6_K *w = row;
    const blk_act256 *y = act;
    float acc = 0;
    const __m256i m4 = _mm256_set1_epi8(0xF), m3 = _mm256_set1_epi8(3);
    for (int i = 0; i < n / QK_K; i++) {
        const int8_t *sc = w[i].scales;
        const uint8_t *ql = w[i].ql, *qh = w[i].qh;
        const int8_t *q8 = y[i].qs;
        __m256i isum = _mm256_setzero_si256();
        for (int half = 0; half < 2; half++) {
            __m256i qlv = _mm256_loadu_si256((const __m256i *)ql);
            __m256i ql32 = _mm256_loadu_si256((const __m256i *)(ql + 32));
            __m256i qhv = _mm256_loadu_si256((const __m256i *)qh);
            __m256i q[4];
            q[0] = _mm256_or_si256(_mm256_and_si256(qlv, m4),
                   _mm256_slli_epi16(_mm256_and_si256(qhv, m3), 4));
            q[1] = _mm256_or_si256(_mm256_and_si256(ql32, m4),
                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m3), 4));
            q[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qlv, 4), m4),
                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m3), 4));
            q[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql32, 4), m4),
                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m3), 4));
            for (int k = 0; k < 4; k++) {
                /* groups of 16 share a scale: i16 lanes 0-7 vs 8-15 */
                int g = half * 8 + 2 * k;
                __m256i scv = _mm256_set_m128i(_mm_set1_epi16(sc[g + 1]), _mm_set1_epi16(sc[g]));
                __m256i p = _mm256_maddubs_epi16(q[k],
                        _mm256_loadu_si256((const __m256i *)(q8 + 32 * k)));
                isum = _mm256_add_epi32(isum, _mm256_madd_epi16(p, scv));
            }
            ql += 64;
            qh += 32;
            q8 += 128;
        }
        /* the quants above are biased by +32: subtract 32 * sum(sc_g * bsum_g) */
        int bias = 0;
        for (int g = 0; g < 16; g++) bias += sc[g] * y[i].bsums[g];
        acc += f16_table[w[i].d] * y[i].d * (hsum_epi32(isum) - 32 * bias);
    }
    return acc;
}

#endif /* __AVX2__ */

/* -------------------------------------------------------- dispatch + matmul */

vec_dot_fn kernels_get_dot(uint32_t type, bool simd) {
    if (simd) {
#ifdef __AVX2__
        switch (type) {
        case GGML_TYPE_F32:  return dot_f32_avx2;
        case GGML_TYPE_F16:  return dot_f16_avx2;
        case GGML_TYPE_Q4_0: return dot_q4_0_avx2;
        case GGML_TYPE_Q4_1: return dot_q4_1_avx2;
        case GGML_TYPE_Q5_0: return dot_q5_0_avx2;
        case GGML_TYPE_Q5_1: return dot_q5_1_avx2;
        case GGML_TYPE_Q8_0: return dot_q8_0_avx2;
        case GGML_TYPE_Q4_K: return dot_q4_K_avx2;
        case GGML_TYPE_Q5_K: return dot_q5_K_avx2;
        case GGML_TYPE_Q6_K: return dot_q6_K_avx2;
        default: return NULL;
        }
#else
        return NULL;
#endif
    }
    switch (type) {
    case GGML_TYPE_F32:  return dot_f32_scalar;
    case GGML_TYPE_F16:  return dot_f16_scalar;
    case GGML_TYPE_Q4_0: return dot_q4_0_scalar;
    case GGML_TYPE_Q4_1: return dot_q4_1_scalar;
    case GGML_TYPE_Q5_0: return dot_q5_0_scalar;
    case GGML_TYPE_Q5_1: return dot_q5_1_scalar;
    case GGML_TYPE_Q8_0: return dot_q8_0_scalar;
    case GGML_TYPE_Q4_K: return dot_q4_K_scalar;
    case GGML_TYPE_Q5_K: return dot_q5_K_scalar;
    case GGML_TYPE_Q6_K: return dot_q6_K_scalar;
    default: return NULL;
    }
}

float vec_dot_f32(const float *a, const float *b, int n) {
#ifdef __AVX2__
    return dot_f32_avx2(a, b, n);
#else
    return dot_f32_scalar(a, b, n);
#endif
}

void matmul(float *out, int out_stride, const gguf_tensor *w, acts *x) {
    const int cols = (int)w->ne[0], rows = (int)w->ne[1], T = x->T;
    assert(cols == x->n);

    vec_dot_fn dot = kernels_get_dot(w->type, true);
    if (!dot) dot = kernels_get_dot(w->type, false);
    if (!dot) {
        fprintf(stderr, "matmul: unsupported tensor type %u (%s)\n", w->type, w->name);
        exit(1);
    }

    const int kind = kernels_act_kind(w->type);
    acts_ensure(x, kind);
    const size_t rstride = ggml_row_bytes(w->type, cols);
    const size_t astride = kind == 0 ? (size_t)cols * 4
                         : kind == 1 ? (size_t)(cols / QK) * sizeof(blk_act32)
                                     : (size_t)(cols / QK_K) * sizeof(blk_act256);
    const uint8_t *abase = kind == 0 ? (const uint8_t *)x->f32
                         : kind == 1 ? (const uint8_t *)x->q8b
                                     : (const uint8_t *)x->q8k;
    const uint8_t *wbase = w->data;

    /* rows outer (parallel), tokens inner: the weight row stays hot in
     * cache across the T dot products, which is what makes batched
     * prefill ~T times more arithmetic-dense than token-by-token */
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) {
        const void *wrow = wbase + (size_t)r * rstride;
        for (int t = 0; t < T; t++)
            out[(size_t)t * out_stride + r] = dot(wrow, abase + (size_t)t * astride, cols);
    }
}

/* ------------------------------------------------------------- dequant_row */

void dequant_row(const void *row, uint32_t type, float *out, int n) {
    switch (type) {
    case GGML_TYPE_F32:
        memcpy(out, row, (size_t)n * 4);
        return;
    case GGML_TYPE_F16: {
        const uint16_t *w = row;
        for (int i = 0; i < n; i++) out[i] = f16_table[w[i]];
        return;
    }
    case GGML_TYPE_Q4_0: {
        const block_q4_0 *w = row;
        for (int i = 0; i < n / QK; i++, out += QK) {
            float d = f16_table[w[i].d];
            for (int j = 0; j < QK / 2; j++) {
                out[j] = ((w[i].qs[j] & 0xF) - 8) * d;
                out[j + 16] = ((w[i].qs[j] >> 4) - 8) * d;
            }
        }
        return;
    }
    case GGML_TYPE_Q4_1: {
        const block_q4_1 *w = row;
        for (int i = 0; i < n / QK; i++, out += QK) {
            float d = f16_table[w[i].d], m = f16_table[w[i].m];
            for (int j = 0; j < QK / 2; j++) {
                out[j] = (w[i].qs[j] & 0xF) * d + m;
                out[j + 16] = (w[i].qs[j] >> 4) * d + m;
            }
        }
        return;
    }
    case GGML_TYPE_Q5_0: {
        const block_q5_0 *w = row;
        for (int i = 0; i < n / QK; i++, out += QK) {
            float d = f16_table[w[i].d];
            uint32_t qh;
            memcpy(&qh, w[i].qh, 4);
            for (int j = 0; j < QK / 2; j++) {
                int x0 = (w[i].qs[j] & 0xF) | (int)(((qh >> j) & 1) << 4);
                int x1 = (w[i].qs[j] >> 4) | (int)(((qh >> (j + 16)) & 1) << 4);
                out[j] = (x0 - 16) * d;
                out[j + 16] = (x1 - 16) * d;
            }
        }
        return;
    }
    case GGML_TYPE_Q5_1: {
        const block_q5_1 *w = row;
        for (int i = 0; i < n / QK; i++, out += QK) {
            float d = f16_table[w[i].d], m = f16_table[w[i].m];
            uint32_t qh;
            memcpy(&qh, w[i].qh, 4);
            for (int j = 0; j < QK / 2; j++) {
                out[j] = ((w[i].qs[j] & 0xF) | (((qh >> j) & 1) << 4)) * d + m;
                out[j + 16] = ((w[i].qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4)) * d + m;
            }
        }
        return;
    }
    case GGML_TYPE_Q8_0: {
        const block_q8_0 *w = row;
        for (int i = 0; i < n / QK; i++, out += QK) {
            float d = f16_table[w[i].d];
            for (int j = 0; j < QK; j++) out[j] = w[i].qs[j] * d;
        }
        return;
    }
    case GGML_TYPE_Q4_K: {
        const block_q4_K *w = row;
        for (int i = 0; i < n / QK_K; i++) {
            float d = f16_table[w[i].d], dmin = f16_table[w[i].dmin];
            const uint8_t *q = w[i].qs;
            for (int j = 0; j < QK_K / 64; j++) {
                uint8_t sc1, mn1, sc2, mn2;
                get_scale_min_k4(2 * j + 0, w[i].scales, &sc1, &mn1);
                get_scale_min_k4(2 * j + 1, w[i].scales, &sc2, &mn2);
                for (int l = 0; l < 32; l++) {
                    out[l] = d * sc1 * (q[l] & 0xF) - dmin * mn1;
                    out[l + 32] = d * sc2 * (q[l] >> 4) - dmin * mn2;
                }
                q += 32;
                out += 64;
            }
        }
        return;
    }
    case GGML_TYPE_Q5_K: {
        const block_q5_K *w = row;
        for (int i = 0; i < n / QK_K; i++) {
            float d = f16_table[w[i].d], dmin = f16_table[w[i].dmin];
            const uint8_t *q = w[i].qs, *qh = w[i].qh;
            for (int j = 0; j < QK_K / 64; j++) {
                uint8_t sc1, mn1, sc2, mn2;
                get_scale_min_k4(2 * j + 0, w[i].scales, &sc1, &mn1);
                get_scale_min_k4(2 * j + 1, w[i].scales, &sc2, &mn2);
                int b1 = 1 << (2 * j), b2 = 2 << (2 * j);
                for (int l = 0; l < 32; l++) {
                    out[l] = d * sc1 * ((q[l] & 0xF) | (qh[l] & b1 ? 16 : 0)) - dmin * mn1;
                    out[l + 32] = d * sc2 * ((q[l] >> 4) | (qh[l] & b2 ? 16 : 0)) - dmin * mn2;
                }
                q += 32;
                out += 64;
            }
        }
        return;
    }
    case GGML_TYPE_Q6_K: {
        const block_q6_K *w = row;
        for (int i = 0; i < n / QK_K; i++, out += QK_K) {
            float d = f16_table[w[i].d];
            const uint8_t *ql = w[i].ql, *qh = w[i].qh;
            const int8_t *sc = w[i].scales;
            for (int half = 0; half < 2; half++) {
                int p = half * 128;
                for (int l = 0; l < 32; l++) {
                    int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    out[p + l] = d * sc[(l / 16) + half * 8 + 0] * q1;
                    out[p + l + 32] = d * sc[(l / 16) + half * 8 + 2] * q2;
                    out[p + l + 64] = d * sc[(l / 16) + half * 8 + 4] * q3;
                    out[p + l + 96] = d * sc[(l / 16) + half * 8 + 6] * q4;
                }
                ql += 64;
                qh += 32;
            }
        }
        return;
    }
    default:
        fprintf(stderr, "dequant_row: unsupported type %u\n", type);
        exit(1);
    }
}
