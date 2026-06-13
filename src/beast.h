/* beast - a minimal CPU-only GGUF inference engine in C */
#ifndef BEAST_H
#define BEAST_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* ---------------------------------------------------------------- gguf -- */

/* GGML tensor data types (subset we care about; ids match ggml) */
enum ggml_type {
    GGML_TYPE_F32  = 0,
    GGML_TYPE_F16  = 1,
    GGML_TYPE_Q4_0 = 2,
    GGML_TYPE_Q4_1 = 3,
    GGML_TYPE_Q5_0 = 6,
    GGML_TYPE_Q5_1 = 7,
    GGML_TYPE_Q8_0 = 8,
    GGML_TYPE_Q2_K = 10,
    GGML_TYPE_Q3_K = 11,
    GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q5_K = 13,
    GGML_TYPE_Q6_K = 14,
};

/* GGUF metadata value types */
enum gguf_type {
    GGUF_TYPE_UINT8 = 0, GGUF_TYPE_INT8, GGUF_TYPE_UINT16, GGUF_TYPE_INT16,
    GGUF_TYPE_UINT32, GGUF_TYPE_INT32, GGUF_TYPE_FLOAT32, GGUF_TYPE_BOOL,
    GGUF_TYPE_STRING, GGUF_TYPE_ARRAY, GGUF_TYPE_UINT64, GGUF_TYPE_INT64,
    GGUF_TYPE_FLOAT64,
};

typedef struct {
    char    *key;
    uint32_t type;      /* enum gguf_type */
    uint32_t arr_type;  /* element type when type == ARRAY */
    uint64_t n;         /* element count (1 for scalars) */
    void    *data;      /* scalars/numeric arrays: raw values; strings: char** */
} gguf_kv;

typedef struct {
    char    *name;
    uint32_t type;      /* enum ggml_type */
    uint32_t n_dims;
    uint64_t ne[4];     /* ne[0] is the fastest dim (row length) */
    uint64_t n_elements;
    void    *data;      /* points into the mmap'd file */
    size_t   nbytes;
} gguf_tensor;

typedef struct {
    int          fd;
    void        *map;
    size_t       map_size;
    uint32_t     version;
    uint64_t     n_kv, n_tensors;
    gguf_kv     *kv;
    gguf_tensor *tensors;
} gguf_file;

gguf_file   *gguf_open(const char *path);
void         gguf_close(gguf_file *g);
gguf_kv     *gguf_get(gguf_file *g, const char *key);
gguf_tensor *gguf_find_tensor(gguf_file *g, const char *name);

/* typed metadata accessors; return `def` when the key is absent.
 * integer accessors accept any integer-typed scalar. */
int64_t     gguf_get_int(gguf_file *g, const char *key, int64_t def);
float       gguf_get_f32(gguf_file *g, const char *key, float def);
bool        gguf_get_bool(gguf_file *g, const char *key, bool def);
const char *gguf_get_str(gguf_file *g, const char *key, const char *def);

const char *ggml_type_name(uint32_t t);

/* ------------------------------------------------------------- kernels -- */

void  kernels_init(void);                       /* builds the f16 table */
float f16_to_f32(uint16_t h);
bool  ggml_type_supported(uint32_t t);
size_t ggml_row_bytes(uint32_t t, int64_t n);   /* bytes per row of n elems */
int   kernels_act_kind(uint32_t t);             /* 0=f32, 1=q8/32-blk, 2=q8/256-blk */

/* Activation batch: T rows of n floats, lazily quantized to int8 on first
 * use by a quantized matmul. Quantizing the activations once lets every
 * weight matmul run as int8 dot products (llama.cpp's q8 trick). */
typedef struct {
    const float *f32;       /* [T][n], borrowed */
    int   T, n;
    int   max_T, max_n;
    void *q8b; bool has_q8b;    /* 32-elem blocks: {f d; f s; i8 q[32]}  */
    void *q8k; bool has_q8k;    /* 256-elem blocks: {f d; i16 bsum[16]; i8 q[256]} */
} acts;

void acts_alloc(acts *a, int max_T, int max_n);
void acts_free(acts *a);
void acts_set(acts *a, const float *x, int T, int n);

/* out[t*out_stride + r] = dot(W[r,:], x_t) for all rows r and tokens t */
void matmul(float *out, int out_stride, const gguf_tensor *w, acts *x);
/* dequantize one row of n elements into out */
void dequant_row(const void *row, uint32_t type, float *out, int n);
/* dot product of two f32 vectors (SIMD) */
float vec_dot_f32(const float *a, const float *b, int n);

/* ----------------------------------------------------------- tokenizer -- */

typedef struct strmap strmap;   /* string -> int hash map (tokenizer.c) */

typedef struct {
    int      n_vocab;
    char   **text;       /* token strings as stored in the gguf */
    float   *scores;     /* SPM only, may be NULL */
    int32_t *types;      /* may be NULL; 3 = control, 4 = user-defined, 6 = byte */
    bool     is_spm;     /* SentencePiece (llama2) vs byte-level BPE (llama3 etc) */
    bool     add_bos;
    bool     add_space_prefix;
    int      bos_id, eos_id;
    strmap  *vocab;      /* token string -> id */
    strmap  *merges;     /* "left right" -> rank, BPE only */
    int      byte_id[256];   /* SPM <0xXX> fallback ids, -1 if absent */
} tokenizer;

bool tokenizer_init(tokenizer *t, gguf_file *g);
void tokenizer_free(tokenizer *t);
/* encodes text; returns malloc'd id array, sets *n. control/user-defined
 * tokens appearing verbatim in the text are matched as single tokens. */
int *tokenizer_encode(tokenizer *t, const char *text, bool add_bos, int *n);
/* returns the decoded piece for one token in a static buffer */
const char *tokenizer_decode(tokenizer *t, int prev_id, int id);
bool tokenizer_is_eog(tokenizer *t, int id);    /* end-of-generation? */

/* --------------------------------------------------------------- model -- */

#define MAX_BATCH 32    /* prefill micro-batch size */

enum rope_type { ROPE_NORM, ROPE_NEOX };    /* llama vs qwen2/neox style */

typedef struct {
    char  arch[32];
    int   dim, hidden_dim, n_layers, n_heads, n_kv_heads;
    int   head_dim, kv_dim, vocab_size, seq_len /* runtime context size */;
    int   train_ctx, rope_type;
    float rms_eps, rope_theta;
} model_config;

typedef struct {
    gguf_tensor *wq, *wk, *wv, *wo;
    gguf_tensor *w_gate, *w_down, *w_up;
    float *attn_norm, *ffn_norm;    /* dequantized at load */
    float *bq, *bk, *bv;            /* optional QKV bias (qwen2), dequantized */
} layer_weights;

typedef struct {
    model_config   cfg;
    gguf_file     *g;
    tokenizer      tok;
    layer_weights *layers;
    gguf_tensor   *tok_embd, *output;   /* output may equal tok_embd (tied) */
    float         *out_norm;
    float         *rope_freq;           /* [head_dim/2] precomputed */
    /* scratch, sized for MAX_BATCH tokens */
    float *x, *xb, *xb2, *hb, *hb2, *q, *att, *logits;
    acts   ax, axb, ahb;
    float *k_cache, *v_cache;   /* [n_layers][seq_len][kv_dim] */
    void  *gpu;                 /* CUDA backend context, NULL = CPU */
} model;

bool   model_load(model *m, const char *path, int ctx);
void   model_free(model *m);
/* runs T tokens (T <= MAX_BATCH) starting at position pos; returns the
 * logits[vocab_size] of the last token in the batch. Dispatches to the
 * CUDA backend when m->gpu is set. */
float *model_forward(model *m, const int *tokens, int T, int pos);
float *model_forward_cpu(model *m, const int *tokens, int T, int pos);

/* ------------------------------------------------------------ cuda (cuda.cu) */

/* Optional CUDA backend, compiled in with `make CUDA=1`. cuda_backend_init
 * uploads the (still-quantized) weights to the GPU and allocates the device
 * KV cache; returns false (leaving m->gpu NULL) when no usable device. */
#ifdef BEAST_CUDA
bool   cuda_backend_init(model *m);
void   cuda_backend_free(model *m);
float *cuda_forward(model *m, const int *tokens, int T, int pos);
#endif

/* ------------------------------------------------------ sampling (main.c) */

typedef struct {
    float temp, top_p, min_p;
    int top_k;
    uint64_t rng;
} sampler;

int    sample(sampler *s, float *logits, int n);
/* feed n tokens in micro-batches; returns logits of the last one and
 * advances *pos */
float *prefill(model *m, const int *toks, int n, int *pos);

/* --------------------------------------------------------- tools (tools.c) */

/* runs a SearXNG query (format=json); returns a malloc'd plain-text result
 * list suitable for feeding back to the model, never NULL */
char *tool_web_search(const char *base_url, const char *query, int max_results);

/* fetches a URL and returns malloc'd readable article text (density-based
 * boilerplate removal, with a plain tag-strip fallback), never NULL */
char *tool_fetch_url(const char *url);

/* ----------------------------------------------------------- chat (chat.c) */

enum tmpl_kind { TMPL_CHATML, TMPL_LLAMA3 };

typedef struct { char *p; size_t n, cap; } strbuf;
void sb_put(strbuf *s, const char *t);

int  chat_detect_template(model *m);    /* enum tmpl_kind, from the gguf */
/* append one transcript message / an open assistant header */
void chat_fmt_msg(strbuf *b, int kind, const char *role, const char *content);
void chat_fmt_open(strbuf *b, int kind);

int chat_main(model *m, const char *searxng_url, const char *system_prompt,
              sampler *smp);

/* ------------------------------------------------------- server (server.c) */

/* OpenAI- and Anthropic-compatible HTTP API (/v1/chat/completions,
 * /v1/messages); serves one request at a time, stateless per request */
int server_main(model *m, sampler *smp, const char *host, int port);

#endif
