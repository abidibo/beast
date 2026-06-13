/* Kernel self-test: for every supported quant type, build random quantized
 * rows and verify that (a) the scalar fused dot matches a reference dot of
 * the dequantized weights against the dequantized int8 activations, and
 * (b) the SIMD kernel matches the scalar one. Also smoke-tests matmul().
 *
 * Includes kernels.c directly to reach the internal block layouts. */
#include "../src/kernels.c"

#include <time.h>

static uint16_t f32_to_f16(float f) {
#ifdef __F16C__
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT);
#else
    /* crude truncating fallback, fine for test scales */
    uint32_t b;
    memcpy(&b, &f, 4);
    uint32_t sign = (b >> 16) & 0x8000;
    int32_t exp = ((b >> 23) & 0xFF) - 127 + 15;
    uint32_t man = (b >> 13) & 0x3FF;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00);
    return (uint16_t)(sign | (exp << 10) | man);
#endif
}

static uint64_t rng_state = 0x853c49e6748fea9bULL;
static uint32_t rnd(void) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(rng_state >> 32);
}
static float rndf(float lo, float hi) {
    return lo + (hi - lo) * (rnd() / 4294967296.0f);
}

/* fill a quantized row with random-but-valid content */
static void random_row(uint32_t type, uint8_t *row, int n) {
    size_t bytes = ggml_row_bytes(type, n);
    for (size_t i = 0; i < bytes; i++) row[i] = (uint8_t)rnd();
    /* overwrite scale fields with sane f16 values */
    if (type == GGML_TYPE_F32) {
        float *f = (float *)row;
        for (int i = 0; i < n; i++) f[i] = rndf(-1, 1);
    } else if (type == GGML_TYPE_F16) {
        uint16_t *h = (uint16_t *)row;
        for (int i = 0; i < n; i++) h[i] = f32_to_f16(rndf(-1, 1));
    } else if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q5_0) {
        size_t bs = ggml_row_bytes(type, QK);
        for (int i = 0; i < n / QK; i++) {
            uint16_t d = f32_to_f16(rndf(0.001f, 0.1f));
            memcpy(row + i * bs, &d, 2);
        }
    } else if (type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_1) {
        size_t bs = ggml_row_bytes(type, QK);
        for (int i = 0; i < n / QK; i++) {
            uint16_t d = f32_to_f16(rndf(0.001f, 0.1f));
            uint16_t m = f32_to_f16(rndf(-0.5f, 0.5f));
            memcpy(row + i * bs, &d, 2);
            memcpy(row + i * bs + 2, &m, 2);
        }
    } else if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        size_t bs = ggml_row_bytes(type, QK_K);
        for (int i = 0; i < n / QK_K; i++) {
            uint16_t d = f32_to_f16(rndf(0.001f, 0.05f));
            uint16_t dmin = f32_to_f16(rndf(0.001f, 0.05f));
            memcpy(row + i * bs, &d, 2);
            memcpy(row + i * bs + 2, &dmin, 2);
        }
    } else if (type == GGML_TYPE_Q6_K) {
        for (int i = 0; i < n / QK_K; i++) {
            uint16_t d = f32_to_f16(rndf(0.001f, 0.05f));
            memcpy(row + i * sizeof(block_q6_K) + offsetof(block_q6_K, d), &d, 2);
        }
    }
}

/* dequantize the int8 activation blocks back to f32 */
static void dequant_act(int kind, const acts *a, float *out, int n) {
    if (kind == 0) {
        memcpy(out, a->f32, (size_t)n * 4);
    } else if (kind == 1) {
        const blk_act32 *b = a->q8b;
        for (int i = 0; i < n / QK; i++)
            for (int j = 0; j < QK; j++) out[i * QK + j] = b[i].d * b[i].qs[j];
    } else {
        const blk_act256 *b = a->q8k;
        for (int i = 0; i < n / QK_K; i++)
            for (int j = 0; j < QK_K; j++) out[i * QK_K + j] = b[i].d * b[i].qs[j];
    }
}

static int failures = 0;

static void check(const char *what, uint32_t type, float got, float want, float tol) {
    float err = fabsf(got - want) / fmaxf(1.0f, fabsf(want));
    if (err > tol || isnan(got)) {
        printf("FAIL %-6s %-8s got=%.6f want=%.6f relerr=%.2e\n",
               ggml_type_name(type), what, got, want, err);
        failures++;
    }
}

static void test_type(uint32_t type, int n) {
    uint8_t *row = malloc(ggml_row_bytes(type, n));
    float *x = malloc(n * 4), *wf = malloc(n * 4), *xf = malloc(n * 4);
    acts a;
    acts_alloc(&a, 1, n);

    for (int iter = 0; iter < 20; iter++) {
        random_row(type, row, n);
        for (int i = 0; i < n; i++) x[i] = rndf(-1, 1);
        acts_set(&a, x, 1, n);
        int kind = kernels_act_kind(type);
        acts_ensure(&a, kind);

        dequant_row(row, type, wf, n);
        dequant_act(kind, &a, xf, n);
        float ref = 0;
        for (int i = 0; i < n; i++) ref += wf[i] * xf[i];

        const void *act = kind == 0 ? (const void *)a.f32
                        : kind == 1 ? (const void *)a.q8b : (const void *)a.q8k;
        vec_dot_fn scalar = kernels_get_dot(type, false);
        /* reference accumulates in float, kernels in int32: allow for
         * the reference's own rounding */
        float s = scalar(row, act, n);
        check("scalar", type, s, ref, 1e-3f);

        vec_dot_fn simd = kernels_get_dot(type, true);
        if (simd && simd != scalar) {
            /* simd kernels accumulate across blocks/lanes in a different
             * order than scalar; genuine kernel bugs show up as relerr
             * near 1, not 1e-5 */
            float v = simd(row, act, n);
            check("simd", type, v, s, 1e-4f);
        }
    }
    acts_free(&a);
    free(row); free(x); free(wf); free(xf);
}

static void test_matmul(void) {
    const int rows = 33, cols = 1280, T = 4;
    gguf_tensor w = { .name = "test", .type = GGML_TYPE_Q4_K,
                      .ne = {cols, rows, 1, 1}, .n_elements = (uint64_t)rows * cols };
    w.nbytes = ggml_row_bytes(w.type, cols) * rows;
    uint8_t *wd = malloc(w.nbytes);
    for (int r = 0; r < rows; r++)
        random_row(w.type, wd + r * ggml_row_bytes(w.type, cols), cols);
    w.data = wd;

    float *x = malloc((size_t)T * cols * 4);
    for (int i = 0; i < T * cols; i++) x[i] = rndf(-1, 1);
    float *out = malloc((size_t)T * rows * 4);

    acts a;
    acts_alloc(&a, T, cols);
    acts_set(&a, x, T, cols);
    matmul(out, rows, &w, &a);

    vec_dot_fn scalar = kernels_get_dot(w.type, false);
    acts_ensure(&a, 2);
    for (int t = 0; t < T; t++)
        for (int r = 0; r < rows; r++) {
            float want = scalar(wd + r * ggml_row_bytes(w.type, cols),
                                (const blk_act256 *)a.q8k + (size_t)t * (cols / QK_K), cols);
            check("matmul", w.type, out[t * rows + r], want, 1e-5f);
        }
    acts_free(&a);
    free(wd); free(x); free(out);
}

int main(void) {
    kernels_init();
    rng_state ^= (uint64_t)time(NULL);

    uint32_t types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0,
                         GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
                         GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
                         GGML_TYPE_Q6_K };
    for (size_t i = 0; i < sizeof(types) / sizeof(*types); i++)
        test_type(types[i], 1280);
    test_matmul();

    if (failures) {
        printf("%d failure(s)\n", failures);
        return 1;
    }
    printf("all kernel tests passed"
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
           " (AVX2 + AVX512-VNNI)"
#elif defined(__AVX2__)
           " (AVX2)"
#else
           " (scalar only)"
#endif
           "\n");
    return 0;
}
