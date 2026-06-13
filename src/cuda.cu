/* cuda.cu - CUDA backend: the whole forward pass on the GPU.
 *
 * Same philosophy as the CPU path: weights are uploaded to VRAM in their
 * GGUF block format and never dequantized; activations are quantized to
 * int8 once per matmul group, on the GPU, so the matmul inner loops are
 * dp4a int8 dot products. The KV cache lives in VRAM (f32, matching the
 * CPU layout exactly); only the final logits cross PCIe each step.
 *
 * Beyond a straight port, several ops are fused to cut kernel launches
 * and round trips through VRAM (~11 launches per layer):
 *   - RMSNorm + int8 activation quantization in one kernel
 *   - bias add and residual accumulation in the matmul epilogues
 *   - gate/up FFN matmuls + SiLU in a single kernel
 *   - attention as one flash-decoding kernel (online softmax, no
 *     score scratch buffer and no separate softmax pass)
 *
 * Every block-dot function mirrors its scalar twin in kernels.c; integer
 * arithmetic is exact on both sides, so CPU and GPU logits differ only by
 * float accumulation order (see --gpu-check).
 *
 * Weight blocks are packed (e.g. 18 bytes for q4_0), so 32-bit loads from
 * them may be misaligned; all offsets are even, so ints are assembled from
 * two 16-bit loads (ld32b2). Activation blocks use our own SoA layout,
 * padded so qs loads are naturally aligned.
 */
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern "C" {
#include "beast.h"
}
#include "quants.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define CU_CHECK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) {     \
    fprintf(stderr, "cuda: %s at %s:%d\n", cudaGetErrorString(err_),            \
            __FILE__, __LINE__); exit(1); } } while (0)

#define MAX_HEAD_DIM 256        /* shared-memory q/acc buffers in k_attn */

/* ------------------------------------------------------- device helpers -- */

static __device__ __forceinline__ float f16d(uint16_t u) {
    __half_raw r;
    r.x = u;
    return __half2float(__half(r));
}

static __device__ __forceinline__ uint16_t ld16(const void *p) {
    return *(const uint16_t *)p;
}

/* 32-bit load from 2-byte-aligned packed weight blocks */
static __device__ __forceinline__ int ld32b2(const void *p) {
    const uint16_t *u = (const uint16_t *)p;
    return (int)u[0] | ((int)u[1] << 16);
}

static __device__ __forceinline__ int dp4a(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    char4 va = *(char4 *)&a, vb = *(char4 *)&b;
    return c + va.x * vb.x + va.y * vb.y + va.z * vb.z + va.w * vb.w;
#endif
}

/* spread 4 bits into bit 4 of 4 consecutive bytes (the 5th quant bit) */
static __device__ __forceinline__ int bit5(uint32_t b) {
    return (int)(((b & 1u) << 4) | ((b & 2u) << 11) | ((b & 4u) << 18) | ((b & 8u) << 25));
}

static __device__ __forceinline__ float warp_sum(float v) {     /* lane 0 */
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
static __device__ __forceinline__ float warp_bsum(float v) {    /* all lanes */
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
static __device__ __forceinline__ float warp_bmax(float v) {    /* all lanes */
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
static __device__ __forceinline__ int warp_bsumi(int v) {       /* all lanes */
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

/* --------------------------------------------------------- block layouts -- */

template <uint32_t TYPE> struct qtraits;
template <> struct qtraits<GGML_TYPE_Q4_0> { static const int bs = sizeof(block_q4_0), qk = 32; };
template <> struct qtraits<GGML_TYPE_Q4_1> { static const int bs = sizeof(block_q4_1), qk = 32; };
template <> struct qtraits<GGML_TYPE_Q5_0> { static const int bs = sizeof(block_q5_0), qk = 32; };
template <> struct qtraits<GGML_TYPE_Q5_1> { static const int bs = sizeof(block_q5_1), qk = 32; };
template <> struct qtraits<GGML_TYPE_Q8_0> { static const int bs = sizeof(block_q8_0), qk = 32; };
template <> struct qtraits<GGML_TYPE_Q4_K> { static const int bs = sizeof(block_q4_K), qk = 256; };
template <> struct qtraits<GGML_TYPE_Q5_K> { static const int bs = sizeof(block_q5_K), qk = 256; };
template <> struct qtraits<GGML_TYPE_Q6_K> { static const int bs = sizeof(block_q6_K), qk = 256; };

/* ------------------------------------------ 32-block dot (one full block) -- */
/* weight block x int8 activation block; ad/as are the activation block's
 * scale and d*sum (see blk_act32 in quants.h). Nibble values are < 128 so
 * the signed dp4a interpretation is exact. */

template <uint32_t TYPE>
static __device__ __forceinline__ float bdot32(const uint8_t *wb, const int8_t *aqs,
                                               float ad, float as) {
    const int *ya = (const int *)aqs;
    int sumi = 0;

    if (TYPE == GGML_TYPE_Q8_0) {
#pragma unroll
        for (int k = 0; k < 8; k++)
            sumi = dp4a(ld32b2(wb + 2 + 4 * k), ya[k], sumi);
        return f16d(ld16(wb)) * ad * sumi;
    }
    if (TYPE == GGML_TYPE_Q4_0 || TYPE == GGML_TYPE_Q4_1) {
        const int qs_off = TYPE == GGML_TYPE_Q4_0 ? 2 : 4;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            int w = ld32b2(wb + qs_off + 4 * k);
            sumi = dp4a(w & 0x0F0F0F0F, ya[k], sumi);
            sumi = dp4a((w >> 4) & 0x0F0F0F0F, ya[k + 4], sumi);
        }
        if (TYPE == GGML_TYPE_Q4_0)
            return f16d(ld16(wb)) * (ad * sumi - 8.0f * as);
        return f16d(ld16(wb)) * ad * sumi + f16d(ld16(wb + 2)) * as;
    }
    /* Q5_0 / Q5_1 */
    const int qh_off = TYPE == GGML_TYPE_Q5_0 ? 2 : 4;
    const uint32_t qh = (uint32_t)ld32b2(wb + qh_off);
#pragma unroll
    for (int k = 0; k < 4; k++) {
        int w = ld32b2(wb + qh_off + 4 + 4 * k);
        sumi = dp4a((w & 0x0F0F0F0F) | bit5(qh >> (4 * k)), ya[k], sumi);
        sumi = dp4a(((w >> 4) & 0x0F0F0F0F) | bit5(qh >> (16 + 4 * k)), ya[k + 4], sumi);
    }
    if (TYPE == GGML_TYPE_Q5_0)
        return f16d(ld16(wb)) * (ad * sumi - 16.0f * as);
    return f16d(ld16(wb)) * ad * sumi + f16d(ld16(wb + 2)) * as;
}

/* ----------------------------- 256-block dot (one 64-element quarter) -- */
/* K-quant blocks are processed in quarters so 4 lanes share one block;
 * with the narrow rows of small models a lane-per-block mapping would
 * leave most of the warp idle. Summed over quarters this matches the
 * scalar kernels exactly. */

template <uint32_t TYPE>
static __device__ __forceinline__ float bdotk(const uint8_t *wb, const int8_t *aqs,
                                              float ad, const int16_t *bsums, int qtr) {
    if (TYPE == GGML_TYPE_Q6_K) {
        const float d = f16d(ld16(wb + 208)) * ad;
        const int half = qtr >> 1;
        const uint8_t *ql = wb + 64 * half, *qh = wb + 128 + 32 * half;
        const int8_t *sc = (const int8_t *)(wb + 192);
        const int *ya = (const int *)(aqs + 128 * half);
        int isum = 0, bias = 0;
#pragma unroll
        for (int x = 0; x < 2; x++) {           /* two 32-elem subchunks */
            const int sub = (qtr & 1) * 2 + x;
            const int nib = (sub / 2) * 4;
            const uint8_t *qlb = ql + (sub % 2) * 32;
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                int lw = ld32b2(qlb + 4 * k);
                int hw = ld32b2(qh + 4 * k);
                int qv = ((lw >> nib) & 0x0F0F0F0F) |
                         (((hw >> (2 * sub)) & 0x03030303) << 4);
                if (k < 4) s0 = dp4a(qv, ya[8 * sub + k], s0);
                else       s1 = dp4a(qv, ya[8 * sub + k], s1);
            }
            const int g = half * 8 + sub * 2;
            isum += sc[g] * s0 + sc[g + 1] * s1;
            bias += sc[g] * bsums[g] + sc[g + 1] * bsums[g + 1];
        }
        return d * (isum - 32 * bias);
    }

    /* Q4_K / Q5_K: quarter qtr is the scalar kernels' j-loop iteration */
    const float d = f16d(ld16(wb)) * ad;
    const float dmin = f16d(ld16(wb + 2)) * ad;
    const uint8_t *scales = wb + 4;
    uint8_t sc1, mn1, sc2, mn2;
    get_scale_min_k4(2 * qtr + 0, scales, &sc1, &mn1);
    get_scale_min_k4(2 * qtr + 1, scales, &sc2, &mn2);

    const uint8_t *q = (TYPE == GGML_TYPE_Q4_K ? wb + 16 : wb + 48) + 32 * qtr;
    const int *ya = (const int *)aqs + 16 * qtr;
    int s1 = 0, s2 = 0;
    if (TYPE == GGML_TYPE_Q4_K) {
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int w = ld32b2(q + 4 * k);
            s1 = dp4a(w & 0x0F0F0F0F, ya[k], s1);
            s2 = dp4a((w >> 4) & 0x0F0F0F0F, ya[k + 8], s2);
        }
    } else {
        const uint8_t *qh = wb + 16;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int w = ld32b2(q + 4 * k);
            int h = ld32b2(qh + 4 * k);
            s1 = dp4a((w & 0x0F0F0F0F) | (((h >> (2 * qtr)) & 0x01010101) << 4),
                      ya[k], s1);
            s2 = dp4a(((w >> 4) & 0x0F0F0F0F) | (((h >> (2 * qtr + 1)) & 0x01010101) << 4),
                      ya[k + 8], s2);
        }
    }
    const int imins = mn1 * (bsums[4 * qtr] + bsums[4 * qtr + 1]) +
                      mn2 * (bsums[4 * qtr + 2] + bsums[4 * qtr + 3]);
    return d * (sc1 * s1 + sc2 * s2) - dmin * imins;
}

/* --------------------------------------- block dequant (embedding rows) -- */

template <uint32_t TYPE>
static __device__ void dequant_block(const uint8_t *wb, float *out) {
    if (TYPE == GGML_TYPE_Q4_0 || TYPE == GGML_TYPE_Q4_1) {
        const float d = f16d(ld16(wb));
        const float mq = TYPE == GGML_TYPE_Q4_1 ? f16d(ld16(wb + 2)) : 0.0f;
        const uint8_t *qs = wb + (TYPE == GGML_TYPE_Q4_0 ? 2 : 4);
        for (int j = 0; j < 16; j++) {
            if (TYPE == GGML_TYPE_Q4_0) {
                out[j] = ((qs[j] & 0xF) - 8) * d;
                out[j + 16] = ((qs[j] >> 4) - 8) * d;
            } else {
                out[j] = (qs[j] & 0xF) * d + mq;
                out[j + 16] = (qs[j] >> 4) * d + mq;
            }
        }
    } else if (TYPE == GGML_TYPE_Q5_0 || TYPE == GGML_TYPE_Q5_1) {
        const float d = f16d(ld16(wb));
        const float mq = TYPE == GGML_TYPE_Q5_1 ? f16d(ld16(wb + 2)) : 0.0f;
        const int qh_off = TYPE == GGML_TYPE_Q5_0 ? 2 : 4;
        const uint32_t qh = (uint32_t)ld32b2(wb + qh_off);
        const uint8_t *qs = wb + qh_off + 4;
        for (int j = 0; j < 16; j++) {
            int x0 = (qs[j] & 0xF) | (int)(((qh >> j) & 1) << 4);
            int x1 = (qs[j] >> 4) | (int)(((qh >> (j + 16)) & 1) << 4);
            if (TYPE == GGML_TYPE_Q5_0) {
                out[j] = (x0 - 16) * d;
                out[j + 16] = (x1 - 16) * d;
            } else {
                out[j] = x0 * d + mq;
                out[j + 16] = x1 * d + mq;
            }
        }
    } else if (TYPE == GGML_TYPE_Q8_0) {
        const float d = f16d(ld16(wb));
        const int8_t *qs = (const int8_t *)(wb + 2);
        for (int j = 0; j < 32; j++) out[j] = qs[j] * d;
    } else if (TYPE == GGML_TYPE_Q4_K || TYPE == GGML_TYPE_Q5_K) {
        const float d = f16d(ld16(wb)), dmin = f16d(ld16(wb + 2));
        const uint8_t *scales = wb + 4;
        const uint8_t *qh = wb + 16;
        const uint8_t *q = TYPE == GGML_TYPE_Q4_K ? wb + 16 : wb + 48;
        for (int j = 0; j < 4; j++) {
            uint8_t sc1, mn1, sc2, mn2;
            get_scale_min_k4(2 * j + 0, scales, &sc1, &mn1);
            get_scale_min_k4(2 * j + 1, scales, &sc2, &mn2);
            const int b1 = 1 << (2 * j), b2 = 2 << (2 * j);
            for (int l = 0; l < 32; l++) {
                int x0 = q[l] & 0xF, x1 = q[l] >> 4;
                if (TYPE == GGML_TYPE_Q5_K) {
                    x0 |= qh[l] & b1 ? 16 : 0;
                    x1 |= qh[l] & b2 ? 16 : 0;
                }
                out[l] = d * sc1 * x0 - dmin * mn1;
                out[l + 32] = d * sc2 * x1 - dmin * mn2;
            }
            q += 32;
            out += 64;
        }
    } else if (TYPE == GGML_TYPE_Q6_K) {
        const float d = f16d(ld16(wb + 208));
        const uint8_t *ql = wb, *qh = wb + 128;
        const int8_t *sc = (const int8_t *)(wb + 192);
        for (int half = 0; half < 2; half++) {
            const int p = half * 128;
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
}

/* ----------------------------------------------------------- the kernels -- */

/* token embedding lookup: grid = T */
template <uint32_t TYPE>
static __global__ void k_embed(float *x, const uint8_t *embd, const int *tokens,
                               int dim, size_t rstride) {
    const uint8_t *row = embd + (size_t)tokens[blockIdx.x] * rstride;
    float *out = x + (size_t)blockIdx.x * dim;
    if constexpr (TYPE == GGML_TYPE_F32) {
        for (int i = threadIdx.x; i < dim; i += blockDim.x)
            out[i] = ((const float *)row)[i];
    } else if constexpr (TYPE == GGML_TYPE_F16) {
        for (int i = threadIdx.x; i < dim; i += blockDim.x)
            out[i] = f16d(((const uint16_t *)row)[i]);
    } else {
        const int qk = qtraits<TYPE>::qk, bs = qtraits<TYPE>::bs;
        for (int b = threadIdx.x; b < dim / qk; b += blockDim.x)
            dequant_block<TYPE>(row + (size_t)b * bs, out + (size_t)b * qk);
    }
}

/* fused RMSNorm + int8 activation quantization. grid = T, block = 256.
 * With do_norm: xout[i] = x[i] * rsqrt(mean(x^2)+eps) * g[i], then the
 * requested int8 forms are quantized from xout. Without: x is quantized
 * as-is (xout unused). Lane-parallel amax/sum are order-independent, so
 * the int8 values match the CPU's exactly when the input does. */
static __global__ void k_rmsnorm_q(const float *x, const float *g, float *xout,
                                   int8_t *q32, float *d32, float *s32,
                                   int8_t *q256, float *d256, int16_t *bs256,
                                   int n, float eps, int do_norm) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5, nw = blockDim.x >> 5;
    x += (size_t)t * n;
    __shared__ float sw[8];

    const float *y = x;
    if (do_norm) {
        float ss = 0;
        for (int i = tid; i < n; i += blockDim.x) ss += x[i] * x[i];
        ss = warp_sum(ss);
        if (lane == 0) sw[wid] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0;
            for (int w = 0; w < nw; w++) tot += sw[w];
            sw[0] = rsqrtf(tot / n + eps);
        }
        __syncthreads();
        const float s = sw[0];
        float *xo = xout + (size_t)t * n;
        for (int i = tid; i < n; i += blockDim.x) xo[i] = x[i] * s * g[i];
        __syncthreads();        /* xo must be visible to the quant phase */
        y = xo;
    }

    if (q32) {
        const int nb = n / 32;
        for (int b = wid; b < nb; b += nw) {
            const float v = y[b * 32 + lane];
            const float amax = warp_bmax(fabsf(v));
            const float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
            const int q = __float2int_rn(v * id);
            q32[((size_t)t * nb + b) * 32 + lane] = (int8_t)q;
            const int sum = warp_bsumi(q);
            if (lane == 0) {
                d32[(size_t)t * nb + b] = d;
                s32[(size_t)t * nb + b] = d * sum;
            }
        }
    }
    if (q256) {
        const int nb = n / 256;
        for (int b = wid; b < nb; b += nw) {
            const float *yb = y + b * 256;
            float vv[8], amax = 0;
#pragma unroll
            for (int e = 0; e < 8; e++) {
                vv[e] = yb[lane * 8 + e];
                amax = fmaxf(amax, fabsf(vv[e]));
            }
            amax = warp_bmax(amax);
            const float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
            int8_t *qb = q256 + ((size_t)t * nb + b) * 256;
            int psum = 0;
#pragma unroll
            for (int e = 0; e < 8; e++) {
                const int q = __float2int_rn(vv[e] * id);
                qb[lane * 8 + e] = (int8_t)q;
                psum += q;
            }
            /* bsums are per 16 elements = per lane pair */
            const int pair = __shfl_xor_sync(0xffffffffu, psum, 1);
            if ((lane & 1) == 0)
                bs256[((size_t)t * nb + b) * 16 + lane / 2] = (int16_t)(psum + pair);
            if (lane == 0) d256[(size_t)t * nb + b] = d;
        }
    }
}

/* quantized matmul: one warp per output row, token loop inside so the row's
 * blocks stay hot in L1 across the batch (the CPU prefill trick). Bias and
 * residual accumulation are fused into the epilogue. */
template <uint32_t TYPE>
static __global__ void k_mmv_q(float *out, int out_stride,
                               const uint8_t *__restrict__ w, size_t rstride,
                               int rows, int T, int nb,
                               const int8_t *__restrict__ aqs,
                               const float *__restrict__ ad,
                               const float *__restrict__ as,
                               const int16_t *__restrict__ bsums,
                               const float *__restrict__ bias, int accumulate) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const uint8_t *wrow = w + (size_t)r * rstride;
    const int lane = threadIdx.x & 31;
    const int bs = qtraits<TYPE>::bs;

    for (int t = 0; t < T; t++) {
        const size_t ab = (size_t)t * nb;
        float acc = 0;
        if (qtraits<TYPE>::qk == 32) {
            for (int i = lane; i < nb; i += 32)
                acc += bdot32<TYPE>(wrow + (size_t)i * bs, aqs + (ab + i) * 32,
                                    ad[ab + i], as[ab + i]);
        } else {
            for (int u = lane; u < nb * 4; u += 32) {
                const int i = u >> 2;
                acc += bdotk<TYPE>(wrow + (size_t)i * bs, aqs + (ab + i) * 256,
                                   ad[ab + i], bsums + (ab + i) * 16, u & 3);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            if (bias) acc += bias[r];
            float *o = out + (size_t)t * out_stride + r;
            *o = accumulate ? *o + acc : acc;
        }
    }
}

/* f32/f16 weight matmul over f32 activations */
template <bool ISF16>
static __global__ void k_mmv_f(float *out, int out_stride,
                               const uint8_t *__restrict__ w, size_t rstride,
                               int rows, int T, int n, const float *__restrict__ x,
                               const float *__restrict__ bias, int accumulate) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const uint8_t *wrow = w + (size_t)r * rstride;
    const int lane = threadIdx.x & 31;
    for (int t = 0; t < T; t++) {
        float acc = 0;
        for (int i = lane; i < n; i += 32) {
            const float wv = ISF16 ? f16d(((const uint16_t *)wrow)[i])
                                   : ((const float *)wrow)[i];
            acc += wv * x[(size_t)t * n + i];
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            if (bias) acc += bias[r];
            float *o = out + (size_t)t * out_stride + r;
            *o = accumulate ? *o + acc : acc;
        }
    }
}

/* fused FFN: out[t][r] = silu(gate_r . x_t) * (up_r . x_t); gate and up
 * share the activation loads and the epilogue skips a hb/hb2 round trip */
template <uint32_t TYPE>
static __global__ void k_mmv_gateup(float *out, const uint8_t *__restrict__ wg,
                                    const uint8_t *__restrict__ wu, size_t rstride,
                                    int rows, int T, int nb,
                                    const int8_t *__restrict__ aqs,
                                    const float *__restrict__ ad,
                                    const float *__restrict__ as,
                                    const int16_t *__restrict__ bsums) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const uint8_t *grow = wg + (size_t)r * rstride;
    const uint8_t *urow = wu + (size_t)r * rstride;
    const int lane = threadIdx.x & 31;
    const int bs = qtraits<TYPE>::bs;

    for (int t = 0; t < T; t++) {
        const size_t ab = (size_t)t * nb;
        float ag = 0, au = 0;
        if (qtraits<TYPE>::qk == 32) {
            for (int i = lane; i < nb; i += 32) {
                const int8_t *a = aqs + (ab + i) * 32;
                const float d = ad[ab + i], s = as[ab + i];
                ag += bdot32<TYPE>(grow + (size_t)i * bs, a, d, s);
                au += bdot32<TYPE>(urow + (size_t)i * bs, a, d, s);
            }
        } else {
            for (int u = lane; u < nb * 4; u += 32) {
                const int i = u >> 2, qtr = u & 3;
                const int8_t *a = aqs + (ab + i) * 256;
                const float d = ad[ab + i];
                const int16_t *bsm = bsums + (ab + i) * 16;
                ag += bdotk<TYPE>(grow + (size_t)i * bs, a, d, bsm, qtr);
                au += bdotk<TYPE>(urow + (size_t)i * bs, a, d, bsm, qtr);
            }
        }
        ag = warp_sum(ag);
        au = warp_sum(au);
        if (lane == 0)
            out[(size_t)t * rows + r] = ag / (1.0f + expf(-ag)) * au;
    }
}

/* fallback when gate/up types differ */
static __global__ void k_swiglu(float *hb, const float *hb2, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
        hb[i] = hb[i] / (1.0f + expf(-hb[i])) * hb2[i];
}

/* RoPE over q (n_heads) and this batch's freshly written K cache rows
 * (n_kv_heads). grid = (T, n_heads + n_kv_heads), block = head_dim/2. */
static __global__ void k_rope(float *q, float *kc, const float *freq,
                              int n_heads, int hd, int qdim, int kvd,
                              int pos, int rope_type) {
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    float *p = h < n_heads ? q + (size_t)t * qdim + (size_t)h * hd
                           : kc + (size_t)t * kvd + (size_t)(h - n_heads) * hd;
    float s, c;
    sincosf((pos + t) * freq[i], &s, &c);
    float x0, x1;
    if (rope_type == ROPE_NORM) { x0 = p[2 * i]; x1 = p[2 * i + 1]; }
    else                        { x0 = p[i]; x1 = p[i + hd / 2]; }
    const float r0 = x0 * c - x1 * s;
    const float r1 = x0 * s + x1 * c;
    if (rope_type == ROPE_NORM) { p[2 * i] = r0; p[2 * i + 1] = r1; }
    else                        { p[i] = r0; p[i + hd / 2] = r1; }
}

/* flash-decoding attention: one block per (head, token), online softmax,
 * no score scratch. Each of the 4 warps streams a strided subset of the
 * KV positions keeping running (max, sum, acc) in registers; the partials
 * merge through shared memory at the end. grid = (n_heads, T). */
static __global__ void k_attn(float *out, const float *__restrict__ q,
                              const float *__restrict__ kl,
                              const float *__restrict__ vl,
                              int hd, int qdim, int kvd, int kv_mul,
                              int pos, float scale) {
    const int h = blockIdx.x, t = blockIdx.y;
    const int n_att = pos + t + 1;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const size_t kvoff = (size_t)(h / kv_mul) * hd;

    __shared__ float shq[MAX_HEAD_DIM];
    __shared__ float shacc[4][MAX_HEAD_DIM];
    __shared__ float shm[4], shl[4];

    for (int i = tid; i < hd; i += blockDim.x)
        shq[i] = q[(size_t)t * qdim + (size_t)h * hd + i];
    __syncthreads();

    float m = -1e30f, l = 0.0f, acc[MAX_HEAD_DIM / 32];
#pragma unroll
    for (int e = 0; e < MAX_HEAD_DIM / 32; e++) acc[e] = 0;

    for (int j = wid; j < n_att; j += 4) {
        const float *kj = kl + (size_t)j * kvd + kvoff;
        float s = 0;
        for (int i = lane; i < hd; i += 32) s += shq[i] * kj[i];
        s = warp_bsum(s) * scale;

        const float mn = fmaxf(m, s);
        const float corr = expf(m - mn);    /* 0 when m is still -inf-ish */
        const float p = expf(s - mn);
        l = l * corr + p;
        const float *vj = vl + (size_t)j * kvd + kvoff;
        int e = 0;
        for (int i = lane; i < hd; i += 32, e++)
            acc[e] = acc[e] * corr + p * vj[i];
        m = mn;
    }

    if (lane == 0) { shm[wid] = m; shl[wid] = l; }
    {
        int e = 0;
        for (int i = lane; i < hd; i += 32, e++) shacc[wid][i] = acc[e];
    }
    __syncthreads();

    if (wid == 0) {
        float M = fmaxf(fmaxf(shm[0], shm[1]), fmaxf(shm[2], shm[3]));
        float c0 = expf(shm[0] - M), c1 = expf(shm[1] - M);
        float c2 = expf(shm[2] - M), c3 = expf(shm[3] - M);
        const float inv = 1.0f / (shl[0] * c0 + shl[1] * c1 + shl[2] * c2 + shl[3] * c3);
        for (int i = lane; i < hd; i += 32)
            out[(size_t)t * qdim + (size_t)h * hd + i] =
                (shacc[0][i] * c0 + shacc[1][i] * c1 + shacc[2][i] * c2 + shacc[3][i] * c3) * inv;
    }
}

/* --------------------------------------------------------------- host side */

typedef struct {
    const uint8_t *w;       /* device pointer, GGUF block format */
    uint32_t type;
    size_t   rstride;
    int      rows, cols, nb, kind;
} dtensor;

typedef struct {
    dtensor wq, wk, wv, wo, w_gate, w_down, w_up;
    float *attn_norm, *ffn_norm, *bq, *bk, *bv;
} dlayer;

typedef struct {
    dlayer  *layers;
    dtensor  tok_embd, output;
    float   *out_norm, *rope_freq;
    /* scratch (device), sized for MAX_BATCH tokens */
    float *x, *xb, *q, *xb2, *hb, *hb2, *logits;
    /* int8 activations, SoA so the qs arrays stay aligned */
    int8_t *aq32;  float *ad32, *as32;
    int8_t *aq256; float *ad256; int16_t *abs256;
    float *k_cache, *v_cache;   /* [n_layers][seq_len][kv_dim], f32 like CPU */
    int    *d_tokens;
    float  *h_logits;           /* pinned host buffer returned to the caller */
    size_t  vram;
} gpu_ctx;

static void *gmalloc(gpu_ctx *g, size_t sz) {
    void *p = NULL;
    CU_CHECK(cudaMalloc(&p, sz));
    g->vram += sz;
    return p;
}

static void *gupload(gpu_ctx *g, const void *src, size_t sz) {
    if (!src) return NULL;
    void *p = gmalloc(g, sz);
    CU_CHECK(cudaMemcpy(p, src, sz, cudaMemcpyHostToDevice));
    return p;
}

static dtensor upload_tensor(gpu_ctx *g, const gguf_tensor *t) {
    dtensor d;
    d.type = t->type;
    d.cols = (int)t->ne[0];
    d.rows = (int)(t->n_elements / t->ne[0]);
    d.rstride = ggml_row_bytes(t->type, d.cols);
    d.kind = kernels_act_kind(t->type);
    d.nb = d.kind == 1 ? d.cols / QK : d.kind == 2 ? d.cols / QK_K : 0;
    d.w = (const uint8_t *)gupload(g, t->data, t->nbytes);
    return d;
}

/* which activation forms a matmul group needs: bit1 = 32-blocks,
 * bit2 = 256-blocks (kind 0 reads the normed f32 directly) */
static int kindbits(const dtensor *t) {
    return t->kind == 0 ? 0 : 1 << t->kind;
}

static void rmsq(gpu_ctx *g, const float *x, const float *normw, float *xout,
                 int kinds, int T, int n, float eps) {
    const bool q32 = kinds & 2, q256 = kinds & 4;
    if (!normw && !q32 && !q256) return;
    k_rmsnorm_q<<<T, 256>>>(x, normw, xout,
                            q32 ? g->aq32 : NULL, g->ad32, g->as32,
                            q256 ? g->aq256 : NULL, g->ad256, g->abs256,
                            n, eps, normw != NULL);
}

/* xf32: the f32 activations this group was quantized from (kind-0 path) */
static void mmv(gpu_ctx *g, float *out, int out_stride, const dtensor *w, int T,
                const float *bias, bool accumulate, const float *xf32) {
    const int wpb = 4;                          /* warps (rows) per block */
    const dim3 block(32 * wpb);
    const dim3 grid((w->rows + wpb - 1) / wpb);
#define MMVQ(T_) k_mmv_q<T_><<<grid, block>>>(out, out_stride, w->w, w->rstride,    \
        w->rows, T, w->nb, w->kind == 1 ? g->aq32 : g->aq256,                       \
        w->kind == 1 ? g->ad32 : g->ad256, g->as32, g->abs256, bias, accumulate)
    switch (w->type) {
    case GGML_TYPE_F32:
        k_mmv_f<false><<<grid, block>>>(out, out_stride, w->w, w->rstride,
                                        w->rows, T, w->cols, xf32, bias, accumulate);
        break;
    case GGML_TYPE_F16:
        k_mmv_f<true><<<grid, block>>>(out, out_stride, w->w, w->rstride,
                                       w->rows, T, w->cols, xf32, bias, accumulate);
        break;
    case GGML_TYPE_Q4_0: MMVQ(GGML_TYPE_Q4_0); break;
    case GGML_TYPE_Q4_1: MMVQ(GGML_TYPE_Q4_1); break;
    case GGML_TYPE_Q5_0: MMVQ(GGML_TYPE_Q5_0); break;
    case GGML_TYPE_Q5_1: MMVQ(GGML_TYPE_Q5_1); break;
    case GGML_TYPE_Q8_0: MMVQ(GGML_TYPE_Q8_0); break;
    case GGML_TYPE_Q4_K: MMVQ(GGML_TYPE_Q4_K); break;
    case GGML_TYPE_Q5_K: MMVQ(GGML_TYPE_Q5_K); break;
    case GGML_TYPE_Q6_K: MMVQ(GGML_TYPE_Q6_K); break;
    default:
        fprintf(stderr, "cuda: unsupported tensor type %u\n", w->type);
        exit(1);
    }
#undef MMVQ
}

static bool gateup(gpu_ctx *g, float *out, const dtensor *wg, const dtensor *wu, int T) {
    if (wg->type != wu->type || wg->kind == 0) return false;
    const int wpb = 4;
    const dim3 block(32 * wpb);
    const dim3 grid((wg->rows + wpb - 1) / wpb);
#define GUQ(T_) k_mmv_gateup<T_><<<grid, block>>>(out, wg->w, wu->w, wg->rstride,   \
        wg->rows, T, wg->nb, wg->kind == 1 ? g->aq32 : g->aq256,                    \
        wg->kind == 1 ? g->ad32 : g->ad256, g->as32, g->abs256)
    switch (wg->type) {
    case GGML_TYPE_Q4_0: GUQ(GGML_TYPE_Q4_0); break;
    case GGML_TYPE_Q4_1: GUQ(GGML_TYPE_Q4_1); break;
    case GGML_TYPE_Q5_0: GUQ(GGML_TYPE_Q5_0); break;
    case GGML_TYPE_Q5_1: GUQ(GGML_TYPE_Q5_1); break;
    case GGML_TYPE_Q8_0: GUQ(GGML_TYPE_Q8_0); break;
    case GGML_TYPE_Q4_K: GUQ(GGML_TYPE_Q4_K); break;
    case GGML_TYPE_Q5_K: GUQ(GGML_TYPE_Q5_K); break;
    case GGML_TYPE_Q6_K: GUQ(GGML_TYPE_Q6_K); break;
    default: return false;
    }
#undef GUQ
    return true;
}

static void embed(gpu_ctx *g, const dtensor *e, int T, int dim) {
#define EMB(T_) k_embed<T_><<<T, 128>>>(g->x, e->w, g->d_tokens, dim, e->rstride)
    switch (e->type) {
    case GGML_TYPE_F32:  EMB(GGML_TYPE_F32); break;
    case GGML_TYPE_F16:  EMB(GGML_TYPE_F16); break;
    case GGML_TYPE_Q4_0: EMB(GGML_TYPE_Q4_0); break;
    case GGML_TYPE_Q4_1: EMB(GGML_TYPE_Q4_1); break;
    case GGML_TYPE_Q5_0: EMB(GGML_TYPE_Q5_0); break;
    case GGML_TYPE_Q5_1: EMB(GGML_TYPE_Q5_1); break;
    case GGML_TYPE_Q8_0: EMB(GGML_TYPE_Q8_0); break;
    case GGML_TYPE_Q4_K: EMB(GGML_TYPE_Q4_K); break;
    case GGML_TYPE_Q5_K: EMB(GGML_TYPE_Q5_K); break;
    case GGML_TYPE_Q6_K: EMB(GGML_TYPE_Q6_K); break;
    default:
        fprintf(stderr, "cuda: unsupported embedding type %u\n", e->type);
        exit(1);
    }
#undef EMB
}

extern "C" bool cuda_backend_init(model *m) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return false;
    CU_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop;
    CU_CHECK(cudaGetDeviceProperties(&prop, 0));

    const model_config *c = &m->cfg;
    if (c->head_dim > MAX_HEAD_DIM) {
        fprintf(stderr, "cuda: head_dim %d > %d unsupported, using CPU\n",
                c->head_dim, MAX_HEAD_DIM);
        return false;
    }

    gpu_ctx *g = (gpu_ctx *)calloc(1, sizeof(gpu_ctx));
    const int T = MAX_BATCH;
    const int qdim = c->n_heads * c->head_dim;
    int max_n = c->dim > qdim ? c->dim : qdim;
    if (c->hidden_dim > max_n) max_n = c->hidden_dim;

    g->layers = (dlayer *)calloc(c->n_layers, sizeof(dlayer));
    for (int l = 0; l < c->n_layers; l++) {
        const layer_weights *w = &m->layers[l];
        dlayer *d = &g->layers[l];
        d->wq = upload_tensor(g, w->wq);
        d->wk = upload_tensor(g, w->wk);
        d->wv = upload_tensor(g, w->wv);
        d->wo = upload_tensor(g, w->wo);
        d->w_gate = upload_tensor(g, w->w_gate);
        d->w_down = upload_tensor(g, w->w_down);
        d->w_up = upload_tensor(g, w->w_up);
        d->attn_norm = (float *)gupload(g, w->attn_norm, c->dim * sizeof(float));
        d->ffn_norm = (float *)gupload(g, w->ffn_norm, c->dim * sizeof(float));
        d->bq = (float *)gupload(g, w->bq, (size_t)qdim * sizeof(float));
        d->bk = (float *)gupload(g, w->bk, (size_t)c->kv_dim * sizeof(float));
        d->bv = (float *)gupload(g, w->bv, (size_t)c->kv_dim * sizeof(float));
    }
    g->tok_embd = upload_tensor(g, m->tok_embd);
    g->output = m->output == m->tok_embd ? g->tok_embd : upload_tensor(g, m->output);
    g->out_norm = (float *)gupload(g, m->out_norm, c->dim * sizeof(float));
    g->rope_freq = (float *)gupload(g, m->rope_freq, (c->head_dim / 2) * sizeof(float));

    g->x   = (float *)gmalloc(g, (size_t)T * c->dim * sizeof(float));
    g->xb  = (float *)gmalloc(g, (size_t)T * c->dim * sizeof(float));
    g->q   = (float *)gmalloc(g, (size_t)T * qdim * sizeof(float));
    g->xb2 = (float *)gmalloc(g, (size_t)T * qdim * sizeof(float));
    g->hb  = (float *)gmalloc(g, (size_t)T * c->hidden_dim * sizeof(float));
    g->hb2 = (float *)gmalloc(g, (size_t)T * c->hidden_dim * sizeof(float));
    g->logits = (float *)gmalloc(g, (size_t)c->vocab_size * sizeof(float));

    g->aq32   = (int8_t *)gmalloc(g, (size_t)T * max_n);
    g->ad32   = (float *)gmalloc(g, (size_t)T * (max_n / QK) * sizeof(float));
    g->as32   = (float *)gmalloc(g, (size_t)T * (max_n / QK) * sizeof(float));
    g->aq256  = (int8_t *)gmalloc(g, (size_t)T * max_n);
    g->ad256  = (float *)gmalloc(g, (size_t)T * (max_n / QK_K + 1) * sizeof(float));
    g->abs256 = (int16_t *)gmalloc(g, (size_t)T * (max_n / QK_K + 1) * 16 * sizeof(int16_t));

    const size_t cache = (size_t)c->n_layers * c->seq_len * c->kv_dim * sizeof(float);
    g->k_cache = (float *)gmalloc(g, cache);
    g->v_cache = (float *)gmalloc(g, cache);
    g->d_tokens = (int *)gmalloc(g, MAX_BATCH * sizeof(int));
    CU_CHECK(cudaMallocHost(&g->h_logits, (size_t)c->vocab_size * sizeof(float)));

    m->gpu = g;
    fprintf(stderr, "cuda: %s, %.0f MiB allocated (weights + f32 KV cache)\n",
            prop.name, g->vram / (1024.0 * 1024.0));
    return true;
}

extern "C" void cuda_backend_free(model *m) {
    gpu_ctx *g = (gpu_ctx *)m->gpu;
    if (!g) return;
    for (int l = 0; l < m->cfg.n_layers; l++) {
        dlayer *d = &g->layers[l];
        cudaFree((void *)d->wq.w); cudaFree((void *)d->wk.w);
        cudaFree((void *)d->wv.w); cudaFree((void *)d->wo.w);
        cudaFree((void *)d->w_gate.w); cudaFree((void *)d->w_down.w);
        cudaFree((void *)d->w_up.w);
        cudaFree(d->attn_norm); cudaFree(d->ffn_norm);
        cudaFree(d->bq); cudaFree(d->bk); cudaFree(d->bv);
    }
    free(g->layers);
    cudaFree((void *)g->tok_embd.w);
    if (g->output.w != g->tok_embd.w) cudaFree((void *)g->output.w);
    cudaFree(g->out_norm); cudaFree(g->rope_freq);
    cudaFree(g->x); cudaFree(g->xb); cudaFree(g->q); cudaFree(g->xb2);
    cudaFree(g->hb); cudaFree(g->hb2); cudaFree(g->logits);
    cudaFree(g->aq32); cudaFree(g->ad32); cudaFree(g->as32);
    cudaFree(g->aq256); cudaFree(g->ad256); cudaFree(g->abs256);
    cudaFree(g->k_cache); cudaFree(g->v_cache); cudaFree(g->d_tokens);
    cudaFreeHost(g->h_logits);
    free(g);
    m->gpu = NULL;
}

extern "C" float *cuda_forward(model *m, const int *tokens, int T, int pos) {
    gpu_ctx *g = (gpu_ctx *)m->gpu;
    const model_config *c = &m->cfg;
    const int dim = c->dim, hd = c->head_dim, kvd = c->kv_dim;
    const int qdim = c->n_heads * hd;
    const int kv_mul = c->n_heads / c->n_kv_heads;
    const float scale = 1.0f / sqrtf((float)hd);

    if (T > MAX_BATCH || pos + T > c->seq_len) {
        fprintf(stderr, "context overflow (pos %d + %d > %d)\n", pos, T, c->seq_len);
        exit(1);
    }

    CU_CHECK(cudaMemcpyAsync(g->d_tokens, tokens, (size_t)T * sizeof(int),
                             cudaMemcpyHostToDevice));
    embed(g, &g->tok_embd, T, dim);

    for (int l = 0; l < c->n_layers; l++) {
        const dlayer *w = &g->layers[l];
        float *kl = g->k_cache + (size_t)l * c->seq_len * kvd;
        float *vl = g->v_cache + (size_t)l * c->seq_len * kvd;
        float *kc = kl + (size_t)pos * kvd;     /* this batch's cache rows */
        float *vc = vl + (size_t)pos * kvd;

        /* attention */
        rmsq(g, g->x, w->attn_norm, g->xb,
             kindbits(&w->wq) | kindbits(&w->wk) | kindbits(&w->wv),
             T, dim, c->rms_eps);
        mmv(g, g->q, qdim, &w->wq, T, w->bq, false, g->xb);
        mmv(g, kc, kvd, &w->wk, T, w->bk, false, g->xb);
        mmv(g, vc, kvd, &w->wv, T, w->bv, false, g->xb);
        k_rope<<<dim3(T, c->n_heads + c->n_kv_heads), hd / 2>>>(
            g->q, kc, g->rope_freq, c->n_heads, hd, qdim, kvd, pos, c->rope_type);
        k_attn<<<dim3(c->n_heads, T), 128>>>(g->xb2, g->q, kl, vl,
                                             hd, qdim, kvd, kv_mul, pos, scale);
        rmsq(g, g->xb2, NULL, NULL, kindbits(&w->wo), T, qdim, 0);
        mmv(g, g->x, dim, &w->wo, T, NULL, true, g->xb2);   /* += residual */

        /* feed-forward */
        rmsq(g, g->x, w->ffn_norm, g->xb,
             kindbits(&w->w_gate) | kindbits(&w->w_up), T, dim, c->rms_eps);
        if (!gateup(g, g->hb, &w->w_gate, &w->w_up, T)) {
            mmv(g, g->hb, c->hidden_dim, &w->w_gate, T, NULL, false, g->xb);
            mmv(g, g->hb2, c->hidden_dim, &w->w_up, T, NULL, false, g->xb);
            const size_t nh = (size_t)T * c->hidden_dim;
            k_swiglu<<<(int)((nh + 255) / 256), 256>>>(g->hb, g->hb2, nh);
        }
        rmsq(g, g->hb, NULL, NULL, kindbits(&w->w_down), T, c->hidden_dim, 0);
        mmv(g, g->x, dim, &w->w_down, T, NULL, true, g->hb);    /* += residual */
    }

    /* logits for the last token only */
    rmsq(g, g->x + (size_t)(T - 1) * dim, g->out_norm, g->xb,
         kindbits(&g->output), 1, dim, c->rms_eps);
    mmv(g, g->logits, c->vocab_size, &g->output, 1, NULL, false, g->xb);

    CU_CHECK(cudaMemcpyAsync(g->h_logits, g->logits,
                             (size_t)c->vocab_size * sizeof(float),
                             cudaMemcpyDeviceToHost));
    CU_CHECK(cudaStreamSynchronize(0));
    return g->h_logits;
}
