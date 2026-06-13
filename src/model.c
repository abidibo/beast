/* model.c - llama/qwen2 architecture forward pass.
 *
 * Decoding runs token by token; prompt prefill runs in micro-batches of
 * MAX_BATCH tokens so every weight row fetched from memory is reused
 * across the whole batch (see matmul in kernels.c). */
#include "beast.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static gguf_tensor *find_fmt(gguf_file *g, const char *fmt, ...) {
    char name[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    return gguf_find_tensor(g, name);
}

/* dequantize a whole (small) tensor into a fresh f32 array */
static float *tensor_to_f32(gguf_tensor *t) {
    if (!t) return NULL;
    float *out = malloc(t->n_elements * sizeof(float));
    size_t rows = t->n_elements / t->ne[0];
    for (size_t r = 0; r < rows; r++)
        dequant_row((uint8_t *)t->data + r * ggml_row_bytes(t->type, t->ne[0]),
                    t->type, out + r * t->ne[0], (int)t->ne[0]);
    return out;
}

static void *xmalloc(size_t sz) {
    void *p = calloc(1, sz);
    if (!p) { fprintf(stderr, "oom allocating %zu bytes\n", sz); exit(1); }
    return p;
}

bool model_load(model *m, const char *path, int ctx) {
    memset(m, 0, sizeof(*m));
    kernels_init();

    m->g = gguf_open(path);
    if (!m->g) return false;
    gguf_file *g = m->g;

    const char *arch = gguf_get_str(g, "general.architecture", "?");
    if (strcmp(arch, "llama") != 0 && strcmp(arch, "qwen2") != 0) {
        fprintf(stderr, "unsupported architecture '%s' (supported: llama, qwen2)\n", arch);
        return false;
    }
    model_config *c = &m->cfg;
    snprintf(c->arch, sizeof(c->arch), "%s", arch);
    char key[96];
#define IKEY(suffix, def) (snprintf(key, sizeof(key), "%s." suffix, arch), \
                           (int)gguf_get_int(g, key, def))
#define FKEY(suffix, def) (snprintf(key, sizeof(key), "%s." suffix, arch), \
                           gguf_get_f32(g, key, def))
    c->dim        = IKEY("embedding_length", 0);
    c->hidden_dim = IKEY("feed_forward_length", 0);
    c->n_layers   = IKEY("block_count", 0);
    c->n_heads    = IKEY("attention.head_count", 0);
    c->n_kv_heads = IKEY("attention.head_count_kv", c->n_heads);
    c->train_ctx  = IKEY("context_length", 2048);
    c->head_dim   = IKEY("attention.key_length", c->n_heads ? c->dim / c->n_heads : 0);
    c->rms_eps    = FKEY("attention.layer_norm_rms_epsilon", 1e-5f);
    c->rope_theta = FKEY("rope.freq_base", 10000.0f);
#undef IKEY
#undef FKEY
    c->rope_type = strcmp(arch, "qwen2") == 0 ? ROPE_NEOX : ROPE_NORM;
    c->kv_dim = c->n_kv_heads * c->head_dim;
    c->seq_len = ctx > 0 ? ctx : c->train_ctx;
    if (c->seq_len > c->train_ctx) c->seq_len = c->train_ctx;
    if (ctx <= 0 && c->seq_len > 4096) c->seq_len = 4096;
    if (!c->dim || !c->n_layers || !c->n_heads) {
        fprintf(stderr, "incomplete model metadata\n");
        return false;
    }

    if (!tokenizer_init(&m->tok, g)) return false;
    c->vocab_size = m->tok.n_vocab;

    /* ---- bind weights ---- */
    m->tok_embd = gguf_find_tensor(g, "token_embd.weight");
    m->output = gguf_find_tensor(g, "output.weight");
    if (!m->output) m->output = m->tok_embd;  /* tied embeddings */
    gguf_tensor *onorm = gguf_find_tensor(g, "output_norm.weight");
    if (!m->tok_embd || !onorm) {
        fprintf(stderr, "missing output tensors\n");
        return false;
    }
    m->out_norm = tensor_to_f32(onorm);

    m->layers = xmalloc(c->n_layers * sizeof(layer_weights));
    for (int l = 0; l < c->n_layers; l++) {
        layer_weights *w = &m->layers[l];
        w->wq = find_fmt(g, "blk.%d.attn_q.weight", l);
        w->wk = find_fmt(g, "blk.%d.attn_k.weight", l);
        w->wv = find_fmt(g, "blk.%d.attn_v.weight", l);
        w->wo = find_fmt(g, "blk.%d.attn_output.weight", l);
        w->w_gate = find_fmt(g, "blk.%d.ffn_gate.weight", l);
        w->w_down = find_fmt(g, "blk.%d.ffn_down.weight", l);
        w->w_up = find_fmt(g, "blk.%d.ffn_up.weight", l);
        w->attn_norm = tensor_to_f32(find_fmt(g, "blk.%d.attn_norm.weight", l));
        w->ffn_norm = tensor_to_f32(find_fmt(g, "blk.%d.ffn_norm.weight", l));
        w->bq = tensor_to_f32(find_fmt(g, "blk.%d.attn_q.bias", l));
        w->bk = tensor_to_f32(find_fmt(g, "blk.%d.attn_k.bias", l));
        w->bv = tensor_to_f32(find_fmt(g, "blk.%d.attn_v.bias", l));
        if (!w->wq || !w->wk || !w->wv || !w->wo ||
            !w->w_gate || !w->w_down || !w->w_up ||
            !w->attn_norm || !w->ffn_norm) {
            fprintf(stderr, "layer %d: missing tensors\n", l);
            return false;
        }
        if (!ggml_type_supported(w->wq->type) || !ggml_type_supported(w->w_down->type)) {
            fprintf(stderr, "layer %d: unsupported quantization %s\n",
                    l, ggml_type_name(w->wq->type));
            return false;
        }
    }

    m->rope_freq = xmalloc((c->head_dim / 2) * sizeof(float));
    for (int i = 0; i < c->head_dim / 2; i++)
        m->rope_freq[i] = powf(c->rope_theta, -2.0f * i / c->head_dim);

    /* ---- scratch ---- */
    const int T = MAX_BATCH;
    const int qdim = c->n_heads * c->head_dim;
    m->x   = xmalloc((size_t)T * c->dim * sizeof(float));
    m->xb  = xmalloc((size_t)T * c->dim * sizeof(float));
    m->xb2 = xmalloc((size_t)T * qdim * sizeof(float));
    m->q   = xmalloc((size_t)T * qdim * sizeof(float));
    m->hb  = xmalloc((size_t)T * c->hidden_dim * sizeof(float));
    m->hb2 = xmalloc((size_t)T * c->hidden_dim * sizeof(float));
    m->att = xmalloc((size_t)c->n_heads * c->seq_len * sizeof(float));
    m->logits = xmalloc((size_t)c->vocab_size * sizeof(float));
    m->k_cache = xmalloc((size_t)c->n_layers * c->seq_len * c->kv_dim * sizeof(float));
    m->v_cache = xmalloc((size_t)c->n_layers * c->seq_len * c->kv_dim * sizeof(float));
    acts_alloc(&m->ax, T, c->dim);
    acts_alloc(&m->axb, T, qdim);
    acts_alloc(&m->ahb, T, c->hidden_dim);
    return true;
}

void model_free(model *m) {
    if (m->layers)
        for (int l = 0; l < m->cfg.n_layers; l++) {
            layer_weights *w = &m->layers[l];
            free(w->attn_norm); free(w->ffn_norm);
            free(w->bq); free(w->bk); free(w->bv);
        }
    free(m->layers);
    free(m->out_norm); free(m->rope_freq);
    free(m->x); free(m->xb); free(m->xb2); free(m->q);
    free(m->hb); free(m->hb2); free(m->att); free(m->logits);
    free(m->k_cache); free(m->v_cache);
    acts_free(&m->ax); acts_free(&m->axb); acts_free(&m->ahb);
    tokenizer_free(&m->tok);
    gguf_close(m->g);
}

/* ------------------------------------------------------------ math pieces */

static void rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    float ss = 0;
#pragma omp simd reduction(+ : ss)
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float s = 1.0f / sqrtf(ss / n + eps);
#pragma omp simd
    for (int i = 0; i < n; i++) out[i] = x[i] * s * w[i];
}

static void rope(float *v, int n_vec_heads, int head_dim, const float *freq,
                 int pos, int type) {
    for (int h = 0; h < n_vec_heads; h++) {
        float *p = v + h * head_dim;
        for (int i = 0; i < head_dim / 2; i++) {
            float a = pos * freq[i];
            float c = cosf(a), s = sinf(a);
            float x0, x1;
            if (type == ROPE_NORM) { x0 = p[2 * i]; x1 = p[2 * i + 1]; }
            else                   { x0 = p[i]; x1 = p[i + head_dim / 2]; }
            float r0 = x0 * c - x1 * s;
            float r1 = x0 * s + x1 * c;
            if (type == ROPE_NORM) { p[2 * i] = r0; p[2 * i + 1] = r1; }
            else                   { p[i] = r0; p[i + head_dim / 2] = r1; }
        }
    }
}

static void add_bias(float *v, const float *b, int n, int T, int stride) {
    if (!b) return;
    for (int t = 0; t < T; t++)
#pragma omp simd
        for (int i = 0; i < n; i++) v[(size_t)t * stride + i] += b[i];
}

/* --------------------------------------------------------------- forward */

float *model_forward(model *m, const int *tokens, int T, int pos) {
#ifdef BEAST_CUDA
    if (m->gpu) return cuda_forward(m, tokens, T, pos);
#endif
    return model_forward_cpu(m, tokens, T, pos);
}

float *model_forward_cpu(model *m, const int *tokens, int T, int pos) {
    const model_config *c = &m->cfg;
    const int dim = c->dim, hd = c->head_dim, kvd = c->kv_dim;
    const int qdim = c->n_heads * hd;
    const int kv_mul = c->n_heads / c->n_kv_heads;
    const float scale = 1.0f / sqrtf((float)hd);

    if (T > MAX_BATCH || pos + T > c->seq_len) {
        fprintf(stderr, "context overflow (pos %d + %d > %d)\n", pos, T, c->seq_len);
        exit(1);
    }

    for (int t = 0; t < T; t++)
        dequant_row((uint8_t *)m->tok_embd->data +
                        (size_t)tokens[t] * ggml_row_bytes(m->tok_embd->type, dim),
                    m->tok_embd->type, m->x + (size_t)t * dim, dim);

    for (int l = 0; l < c->n_layers; l++) {
        layer_weights *w = &m->layers[l];
        float *kc = m->k_cache + ((size_t)l * c->seq_len + pos) * kvd;
        float *vc = m->v_cache + ((size_t)l * c->seq_len + pos) * kvd;

        /* attention */
        for (int t = 0; t < T; t++)
            rmsnorm(m->xb + (size_t)t * dim, m->x + (size_t)t * dim,
                    w->attn_norm, dim, c->rms_eps);
        acts_set(&m->ax, m->xb, T, dim);
        matmul(m->q, qdim, w->wq, &m->ax);
        matmul(kc, kvd, w->wk, &m->ax);     /* K/V land directly in the cache */
        matmul(vc, kvd, w->wv, &m->ax);
        add_bias(m->q, w->bq, qdim, T, qdim);
        add_bias(kc, w->bk, kvd, T, kvd);
        add_bias(vc, w->bv, kvd, T, kvd);

        for (int t = 0; t < T; t++) {
            rope(m->q + (size_t)t * qdim, c->n_heads, hd, m->rope_freq, pos + t, c->rope_type);
            rope(kc + (size_t)t * kvd, c->n_kv_heads, hd, m->rope_freq, pos + t, c->rope_type);
        }

        for (int t = 0; t < T; t++) {
            const float *kl = m->k_cache + (size_t)l * c->seq_len * kvd;
            const float *vl = m->v_cache + (size_t)l * c->seq_len * kvd;
            const int n_att = pos + t + 1;
#pragma omp parallel for schedule(static)
            for (int h = 0; h < c->n_heads; h++) {
                const float *qh = m->q + (size_t)t * qdim + (size_t)h * hd;
                const int kvh = h / kv_mul;
                float *att = m->att + (size_t)h * c->seq_len;
                float maxv = -1e30f;
                for (int j = 0; j < n_att; j++) {
                    att[j] = vec_dot_f32(qh, kl + (size_t)j * kvd + (size_t)kvh * hd, hd) * scale;
                    if (att[j] > maxv) maxv = att[j];
                }
                float sum = 0;
                for (int j = 0; j < n_att; j++) {
                    att[j] = expf(att[j] - maxv);
                    sum += att[j];
                }
                float inv = 1.0f / sum;
                float *out = m->xb2 + (size_t)t * qdim + (size_t)h * hd;
                memset(out, 0, hd * sizeof(float));
                for (int j = 0; j < n_att; j++) {
                    const float a = att[j] * inv;
                    const float *vj = vl + (size_t)j * kvd + (size_t)kvh * hd;
#pragma omp simd
                    for (int i = 0; i < hd; i++) out[i] += a * vj[i];
                }
            }
        }

        acts_set(&m->axb, m->xb2, T, qdim);
        matmul(m->xb, dim, w->wo, &m->axb);
        for (size_t i = 0; i < (size_t)T * dim; i++) m->x[i] += m->xb[i];

        /* feed-forward: silu(gate(x)) * up(x) -> down */
        for (int t = 0; t < T; t++)
            rmsnorm(m->xb + (size_t)t * dim, m->x + (size_t)t * dim,
                    w->ffn_norm, dim, c->rms_eps);
        acts_set(&m->ax, m->xb, T, dim);
        matmul(m->hb, c->hidden_dim, w->w_gate, &m->ax);
        matmul(m->hb2, c->hidden_dim, w->w_up, &m->ax);
        const size_t nh = (size_t)T * c->hidden_dim;
#pragma omp parallel for simd schedule(static)
        for (size_t i = 0; i < nh; i++)
            m->hb[i] = m->hb[i] / (1.0f + expf(-m->hb[i])) * m->hb2[i];
        acts_set(&m->ahb, m->hb, T, c->hidden_dim);
        matmul(m->xb, dim, w->w_down, &m->ahb);
        for (size_t i = 0; i < (size_t)T * dim; i++) m->x[i] += m->xb[i];
    }

    /* logits for the last token only */
    float *xl = m->x + (size_t)(T - 1) * dim;
    rmsnorm(m->xb, xl, m->out_norm, dim, c->rms_eps);
    acts_set(&m->ax, m->xb, 1, dim);
    matmul(m->logits, c->vocab_size, m->output, &m->ax);
    return m->logits;
}
