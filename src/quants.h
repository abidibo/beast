/* quants.h - GGUF quantized block layouts, shared between the CPU kernels
 * (kernels.c), the CUDA backend (cuda.cu) and the self-test. The structs
 * mirror ggml's wire format exactly; sizes in the comments are bytes. */
#ifndef BEAST_QUANTS_H
#define BEAST_QUANTS_H

#include <stdint.h>

#ifdef __CUDACC__
#define QH_INLINE static inline __host__ __device__
#else
#define QH_INLINE static inline
#endif

#define QK   32
#define QK_K 256

typedef struct { uint16_t d; uint8_t qs[QK / 2]; } block_q4_0;                      /* 18 */
typedef struct { uint16_t d, m; uint8_t qs[QK / 2]; } block_q4_1;                   /* 20 */
typedef struct { uint16_t d; uint8_t qh[4]; uint8_t qs[QK / 2]; } block_q5_0;       /* 22 */
typedef struct { uint16_t d, m; uint8_t qh[4]; uint8_t qs[QK / 2]; } block_q5_1;    /* 24 */
typedef struct { uint16_t d; int8_t qs[QK]; } block_q8_0;                           /* 34 */
typedef struct { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[QK_K / 2]; } block_q4_K;                       /* 144 */
typedef struct { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[QK_K / 8]; uint8_t qs[QK_K / 2]; } block_q5_K; /* 176 */
typedef struct { uint8_t ql[QK_K / 2]; uint8_t qh[QK_K / 4]; int8_t scales[QK_K / 16]; uint16_t d; } block_q6_K; /* 210 */

/* int8 activation blocks (our own layout, not part of GGUF) */
typedef struct { float d, s; int8_t qs[QK]; } blk_act32;                /* s = d * sum(qs) */
typedef struct { float d; int16_t bsums[QK_K / 16]; int8_t qs[QK_K]; } blk_act256;

/* 6-bit scales/mins of K-quants, packed in 12 bytes (from ggml) */
QH_INLINE void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

#endif
