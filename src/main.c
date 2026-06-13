/* beast - CPU-only GGUF inference engine */
#include "beast.h"

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* ----------------------------------------------------------------- banner */

static void banner(void) {
    if (!isatty(2)) return;   /* skip for pipes/logs */
    static const char *art[] = {
        " ____  _____    _    ____ _____ ",
        "| __ )| ____|  / \\  / ___|_   _|",
        "|  _ \\|  _|   / _ \\ \\___ \\ | |  ",
        "| |_) | |___ / ___ \\ ___) || |  ",
        "|____/|_____/_/   \\_\\____/ |_|  ",
    };
    fputs("\x1b[1m\x1b[36m\n", stderr);
    for (int i = 0; i < 5; i++) fprintf(stderr, "%s\n", art[i]);
    fputs("\x1b[0m\x1b[2m"
          "        a from-scratch GGUF inference engine\x1b[0m\n\n", stderr);
}

/* ---------------------------------------------------------------- sampler */

static uint32_t rng_u32(uint64_t *s) {
    *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(*s >> 33);
}
static float rng_f32(uint64_t *s) { return rng_u32(s) / 4294967296.0f; }

typedef struct { float p; int id; } cand;

static int cand_cmp(const void *a, const void *b) {
    float d = ((const cand *)b)->p - ((const cand *)a)->p;
    return d > 0 ? 1 : d < 0 ? -1 : 0;
}

int sample(sampler *s, float *logits, int n) {
    int best = 0;
    for (int i = 1; i < n; i++)
        if (logits[i] > logits[best]) best = i;
    if (s->temp <= 0) return best;

    /* softmax with temperature */
    float maxl = logits[best], sum = 0;
    for (int i = 0; i < n; i++) {
        logits[i] = expf((logits[i] - maxl) / s->temp);
        sum += logits[i];
    }
    /* gather plausible candidates only (cheap pre-filter), sort by prob */
    static cand *cands;
    static int cands_cap;
    if (cands_cap < n) { cands = realloc(cands, n * sizeof(cand)); cands_cap = n; }
    float cutoff = 1e-6f * sum;
    int nc = 0;
    for (int i = 0; i < n; i++)
        if (logits[i] >= cutoff) cands[nc++] = (cand){ logits[i] / sum, i };
    qsort(cands, nc, sizeof(cand), cand_cmp);

    if (s->top_k > 0 && nc > s->top_k) nc = s->top_k;
    if (s->min_p > 0) {
        float floor_p = cands[0].p * s->min_p;
        while (nc > 1 && cands[nc - 1].p < floor_p) nc--;
    }
    if (s->top_p < 1.0f) {
        float cum = 0;
        int keep = nc;
        for (int i = 0; i < nc; i++) {
            cum += cands[i].p;
            if (cum >= s->top_p) { keep = i + 1; break; }
        }
        nc = keep;
    }
    float total = 0;
    for (int i = 0; i < nc; i++) total += cands[i].p;
    float r = rng_f32(&s->rng) * total;
    for (int i = 0; i < nc; i++) {
        r -= cands[i].p;
        if (r <= 0) return cands[i].id;
    }
    return cands[nc - 1].id;
}

/* ------------------------------------------------------------------ utils */

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

/* prefill all but the last token in micro-batches, then return logits for
 * the final one; *pos advances past all consumed tokens */
float *prefill(model *m, const int *toks, int n, int *pos) {
    float *logits = NULL;
    for (int i = 0; i < n; i += MAX_BATCH) {
        int T = n - i < MAX_BATCH ? n - i : MAX_BATCH;
        logits = model_forward(m, toks + i, T, *pos);
        *pos += T;
    }
    return logits;
}

static void print_info(model *m) {
    gguf_file *g = m->g;
    model_config *c = &m->cfg;
    printf("name        : %s\n", gguf_get_str(g, "general.name", "?"));
    printf("arch        : %s\n", c->arch);
    printf("params      : dim=%d hidden=%d layers=%d heads=%d kv_heads=%d head_dim=%d\n",
           c->dim, c->hidden_dim, c->n_layers, c->n_heads, c->n_kv_heads, c->head_dim);
    printf("context     : train=%d run=%d\n", c->train_ctx, c->seq_len);
    printf("rope        : theta=%.0f type=%s\n", c->rope_theta,
           c->rope_type == ROPE_NEOX ? "neox" : "norm");
    printf("vocab       : %d (%s)%s\n", c->vocab_size,
           m->tok.is_spm ? "sentencepiece" : "byte-level bpe",
           m->output == m->tok_embd ? ", tied embeddings" : "");
    int hist[40] = {0};
    for (uint64_t i = 0; i < g->n_tensors; i++)
        if (g->tensors[i].type < 40) hist[g->tensors[i].type]++;
    printf("tensors     :");
    for (int i = 0; i < 40; i++)
        if (hist[i]) printf(" %s x%d", ggml_type_name(i), hist[i]);
    printf("\n");
    const char *tmpl = gguf_get_str(g, "tokenizer.chat_template", NULL);
    if (tmpl) {
        printf("chat tmpl   : %.60s...\n", tmpl);
    }
}

static void usage(const char *argv0) {
    fprintf(stderr,
        "usage: %s <model.gguf> [options]\n"
        "  -p <text>      prompt (raw completion mode)\n"
        "  --chat         interactive chat with web_search tool\n"
        "  --serve <port> OpenAI/Anthropic-compatible API server\n"
        "  --host <addr>  bind address for --serve (default 127.0.0.1)\n"
        "  --system <s>   system prompt for chat mode\n"
        "  --searxng <u>  SearXNG base url (default $SEARXNG_URL or http://localhost:8888)\n"
        "  -n <int>       max tokens to generate (default 512)\n"
        "  -t <float>     temperature (default 0.8, 0 = greedy)\n"
        "  -k <int>       top-k (default 40, 0 = off)\n"
        "  -P <float>     top-p (default 0.95)\n"
        "  -m <float>     min-p (default 0.05)\n"
        "  -s <int>       rng seed (default time)\n"
        "  -c <int>       context length (default min(train,4096))\n"
        "  -j <int>       threads (default all cores)\n"
        "  --cpu          force the CPU path (CUDA builds default to the GPU)\n"
        "  --gpu-check    run CPU and GPU forward side by side, compare logits\n"
        "  --info         print model info and exit\n",
        argv0);
}

/* run the same tokens through both backends, batch by batch, comparing the
 * logits each time. Integer dot products are exact on both sides; the float
 * accumulation order differs, so small drift is expected and only argmax
 * disagreement or large drift fails. */
#ifdef BEAST_CUDA
static int argmax(const float *v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[best]) best = i;
    return best;
}

static int gpu_check(model *m, const char *prompt) {
    if (!m->gpu) {
        fprintf(stderr, "gpu-check: CUDA backend not initialized\n");
        return 1;
    }
    if (!prompt) prompt = "The quick brown fox jumps over the lazy dog because";
    int n;
    int *toks = tokenizer_encode(&m->tok, prompt, m->tok.add_bos, &n);
    const int vocab = m->cfg.vocab_size;
    float *cpu = malloc((size_t)vocab * sizeof(float));

    double maxd = 0;
    int steps = 0, agree = 0, pos = 0;
    for (int i = 0; i < n; i += MAX_BATCH) {     /* prefill, both caches fill */
        int T = n - i < MAX_BATCH ? n - i : MAX_BATCH;
        memcpy(cpu, model_forward_cpu(m, toks + i, T, pos), (size_t)vocab * sizeof(float));
        float *gpu = cuda_forward(m, toks + i, T, pos);
        pos += T;
        for (int v = 0; v < vocab; v++) {
            double d = fabs((double)cpu[v] - gpu[v]);
            if (d > maxd) maxd = d;
        }
        agree += argmax(cpu, vocab) == argmax(gpu, vocab);
        steps++;
    }
    int prev = argmax(cpu, vocab);
    for (int s = 0; s < 16 && pos < m->cfg.seq_len; s++) {   /* greedy decode */
        memcpy(cpu, model_forward_cpu(m, &prev, 1, pos), (size_t)vocab * sizeof(float));
        float *gpu = cuda_forward(m, &prev, 1, pos);
        pos++;
        for (int v = 0; v < vocab; v++) {
            double d = fabs((double)cpu[v] - gpu[v]);
            if (d > maxd) maxd = d;
        }
        agree += argmax(cpu, vocab) == argmax(gpu, vocab);
        steps++;
        prev = argmax(cpu, vocab);
    }
    bool ok = agree == steps && maxd < 0.25;
    printf("gpu-check: %d steps, argmax agreement %d/%d, max |logit diff| %.4g -> %s\n",
           steps, agree, steps, maxd, ok ? "PASS" : "FAIL");
    free(toks);
    free(cpu);
    return ok ? 0 : 1;
}
#endif

int main(int argc, char **argv) {
    if (argc < 2) { usage(argv[0]); return 1; }
    banner();
    const char *model_path = argv[1];
    const char *prompt = NULL, *system_prompt = NULL;
    const char *searxng = getenv("SEARXNG_URL");
    int n_predict = 512, ctx = 0, threads = 0, serve_port = 0;
    const char *host = "127.0.0.1";
    bool info = false, chat = false, force_cpu = false, check = false;
    sampler smp = { .temp = 0.8f, .top_p = 0.95f, .min_p = 0.05f, .top_k = 40,
                    .rng = (uint64_t)time(NULL) };

    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-p") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "--system") && i + 1 < argc) system_prompt = argv[++i];
        else if (!strcmp(argv[i], "--searxng") && i + 1 < argc) searxng = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n_predict = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) smp.temp = atof(argv[++i]);
        else if (!strcmp(argv[i], "-k") && i + 1 < argc) smp.top_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-P") && i + 1 < argc) smp.top_p = atof(argv[++i]);
        else if (!strcmp(argv[i], "-m") && i + 1 < argc) smp.min_p = atof(argv[++i]);
        else if (!strcmp(argv[i], "-s") && i + 1 < argc) smp.rng = strtoull(argv[++i], 0, 10);
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-j") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--serve") && i + 1 < argc) serve_port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--host") && i + 1 < argc) host = argv[++i];
        else if (!strcmp(argv[i], "--info")) info = true;
        else if (!strcmp(argv[i], "--chat")) chat = true;
        else if (!strcmp(argv[i], "--cpu")) force_cpu = true;
        else if (!strcmp(argv[i], "--gpu-check")) check = true;
        else { usage(argv[0]); return 1; }
    }
    if (threads <= 0) {
        /* SMT siblings fight over the vector units: default to physical cores */
        FILE *f = fopen("/sys/devices/system/cpu/smt/active", "r");
        int smt = 0;
        if (f) {
            if (fscanf(f, "%d", &smt) != 1) smt = 0;
            fclose(f);
        }
        threads = omp_get_num_procs() / (smt ? 2 : 1);
    }
    omp_set_num_threads(threads > 0 ? threads : 1);

    model m;
    if (!model_load(&m, model_path, ctx)) return 1;

#ifdef BEAST_CUDA
    if (!force_cpu && !info) {
        if (!cuda_backend_init(&m))
            fprintf(stderr, "cuda: no usable device, falling back to CPU\n");
    }
#else
    if (check) {
        fprintf(stderr, "--gpu-check requires a CUDA build (make CUDA=1)\n");
        model_free(&m);
        return 1;
    }
    (void)force_cpu;
#endif

    if (info) { print_info(&m); model_free(&m); return 0; }

#ifdef BEAST_CUDA
    if (check) {
        int rc = gpu_check(&m, prompt);
        cuda_backend_free(&m);
        model_free(&m);
        return rc;
    }
#endif

    if (serve_port > 0) {
        int rc = server_main(&m, &smp, host, serve_port);
#ifdef BEAST_CUDA
        cuda_backend_free(&m);
#endif
        model_free(&m);
        return rc;
    }

    if (chat) {
        if (!searxng) searxng = "http://localhost:8888";
        int rc = chat_main(&m, searxng, system_prompt, &smp);
#ifdef BEAST_CUDA
        cuda_backend_free(&m);
#endif
        model_free(&m);
        return rc;
    }

    if (!prompt) prompt = "Once upon a time";
    int n_prompt;
    int *toks = tokenizer_encode(&m.tok, prompt, m.tok.add_bos, &n_prompt);
    if (n_prompt == 0) { fprintf(stderr, "empty prompt\n"); return 1; }

    double t0 = now_ms();
    int pos = 0;
    float *logits = prefill(&m, toks, n_prompt, &pos);
    double t1 = now_ms();

    printf("%s", prompt);
    fflush(stdout);

    int prev = toks[n_prompt - 1], generated = 0;
    double t2 = t1;
    for (int i = 0; i < n_predict && pos < m.cfg.seq_len; i++) {
        int next = sample(&smp, logits, m.cfg.vocab_size);
        if (tokenizer_is_eog(&m.tok, next)) break;
        fputs(tokenizer_decode(&m.tok, prev, next), stdout);
        fflush(stdout);
        logits = model_forward(&m, &next, 1, pos);
        pos++;
        prev = next;
        generated++;
        t2 = now_ms();
    }
    printf("\n");
    fprintf(stderr, "\n[prefill %d tok in %.0f ms (%.1f tok/s) | decode %d tok in %.0f ms (%.1f tok/s)]\n",
            n_prompt, t1 - t0, n_prompt / ((t1 - t0) / 1e3),
            generated, t2 - t1, generated > 0 ? generated / ((t2 - t1) / 1e3) : 0.0);

    free(toks);
#ifdef BEAST_CUDA
    cuda_backend_free(&m);
#endif
    model_free(&m);
    return 0;
}
