/* tokenizer.c - SentencePiece (llama2 family) and byte-level BPE (gpt2/
 * llama3/qwen family) tokenizers, both driven entirely by the vocab,
 * scores and merges embedded in the GGUF metadata.
 *
 * BPE note: instead of the model-specific pretokenizer regexes (which need
 * full unicode tables) we use an approximate splitter (word / digit-triple /
 * punctuation / whitespace runs). Token boundaries can differ slightly from
 * the reference implementation on edge cases; instruct models are robust to
 * this. It also keeps encoding O(piece^2) with tiny pieces instead of
 * O(text^2). */
#include "beast.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------ string -> int map */

struct strmap {
    const char **keys;  /* borrowed pointers */
    int *vals;
    size_t cap;         /* power of two */
};

static uint64_t fnv1a(const char *s) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (; *s; s++) h = (h ^ (uint8_t)*s) * 0x100000001b3ULL;
    return h;
}

static strmap *strmap_new(size_t expected) {
    size_t cap = 16;
    while (cap < expected * 2) cap <<= 1;
    strmap *m = malloc(sizeof(*m));
    m->keys = calloc(cap, sizeof(char *));
    m->vals = malloc(cap * sizeof(int));
    m->cap = cap;
    return m;
}

static void strmap_free(strmap *m) {
    if (!m) return;
    free(m->keys);
    free(m->vals);
    free(m);
}

static void strmap_put(strmap *m, const char *key, int val) {
    size_t i = fnv1a(key) & (m->cap - 1);
    while (m->keys[i] && strcmp(m->keys[i], key) != 0) i = (i + 1) & (m->cap - 1);
    m->keys[i] = key;
    m->vals[i] = val;
}

static int strmap_get(const strmap *m, const char *key) {
    size_t i = fnv1a(key) & (m->cap - 1);
    while (m->keys[i]) {
        if (strcmp(m->keys[i], key) == 0) return m->vals[i];
        i = (i + 1) & (m->cap - 1);
    }
    return -1;
}

/* ------------------------------------------------------------ utf8 + bytes */

static int utf8_len(uint8_t c) {
    if (c < 0x80) return 1;
    if ((c >> 5) == 6) return 2;
    if ((c >> 4) == 14) return 3;
    if ((c >> 3) == 30) return 4;
    return 1; /* invalid byte: treat as one */
}

static int cp_to_utf8(uint32_t cp, char *out) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 63));
        return 2;
    }
    out[0] = (char)(0xE0 | (cp >> 12));
    out[1] = (char)(0x80 | ((cp >> 6) & 63));
    out[2] = (char)(0x80 | (cp & 63));
    return 3;
}

static uint32_t utf8_to_cp(const char *s, int len) {
    const uint8_t *u = (const uint8_t *)s;
    switch (len) {
    case 2: return ((u[0] & 0x1F) << 6) | (u[1] & 63);
    case 3: return ((u[0] & 0xF) << 12) | ((u[1] & 63) << 6) | (u[2] & 63);
    case 4: return ((u[0] & 7) << 18) | ((u[1] & 63) << 12) | ((u[2] & 63) << 6) | (u[3] & 63);
    default: return u[0];
    }
}

/* gpt2 byte <-> "printable unicode" bijection used by byte-level BPE */
static int byte_to_cp[256];
static int cp_to_byte[512];
static bool byte_maps_ready;

static void build_byte_maps(void) {
    if (byte_maps_ready) return;
    for (int i = 0; i < 512; i++) cp_to_byte[i] = -1;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        int cp;
        if ((b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE)
            cp = b;
        else
            cp = 256 + n++;
        byte_to_cp[b] = cp;
        cp_to_byte[cp] = b;
    }
    byte_maps_ready = true;
}

/* -------------------------------------------------------------- init/free */

static char **kv_strings(gguf_file *g, const char *key, uint64_t *n) {
    gguf_kv *kv = gguf_get(g, key);
    if (!kv || kv->type != GGUF_TYPE_ARRAY || kv->arr_type != GGUF_TYPE_STRING) return NULL;
    *n = kv->n;
    return kv->data;
}

bool tokenizer_init(tokenizer *t, gguf_file *g) {
    memset(t, 0, sizeof(*t));
    build_byte_maps();

    const char *kind = gguf_get_str(g, "tokenizer.ggml.model", "llama");
    t->is_spm = strcmp(kind, "llama") == 0;

    uint64_t n = 0;
    t->text = kv_strings(g, "tokenizer.ggml.tokens", &n);
    if (!t->text) {
        fprintf(stderr, "gguf has no tokenizer vocabulary\n");
        return false;
    }
    t->n_vocab = (int)n;

    gguf_kv *kv = gguf_get(g, "tokenizer.ggml.scores");
    if (kv && kv->type == GGUF_TYPE_ARRAY && kv->arr_type == GGUF_TYPE_FLOAT32)
        t->scores = kv->data;
    kv = gguf_get(g, "tokenizer.ggml.token_type");
    if (kv && kv->type == GGUF_TYPE_ARRAY && kv->arr_type == GGUF_TYPE_INT32)
        t->types = kv->data;

    t->bos_id = (int)gguf_get_int(g, "tokenizer.ggml.bos_token_id", -1);
    t->eos_id = (int)gguf_get_int(g, "tokenizer.ggml.eos_token_id", -1);
    t->add_bos = gguf_get_bool(g, "tokenizer.ggml.add_bos_token", t->is_spm);
    t->add_space_prefix = gguf_get_bool(g, "tokenizer.ggml.add_space_prefix", t->is_spm);

    t->vocab = strmap_new(t->n_vocab);
    for (int i = 0; i < t->n_vocab; i++) strmap_put(t->vocab, t->text[i], i);

    uint64_t n_merges = 0;
    char **merges = kv_strings(g, "tokenizer.ggml.merges", &n_merges);
    if (merges) {
        t->merges = strmap_new(n_merges);
        for (uint64_t i = 0; i < n_merges; i++) strmap_put(t->merges, merges[i], (int)i);
    }
    if (!t->is_spm && !t->merges) {
        fprintf(stderr, "BPE tokenizer without merges\n");
        return false;
    }

    for (int b = 0; b < 256; b++) {
        char name[8];
        snprintf(name, sizeof(name), "<0x%02X>", b);
        t->byte_id[b] = strmap_get(t->vocab, name);
    }
    return true;
}

void tokenizer_free(tokenizer *t) {
    strmap_free(t->vocab);
    strmap_free(t->merges);
}

bool tokenizer_is_eog(tokenizer *t, int id) {
    if (id < 0 || id >= t->n_vocab) return true;
    if (id == t->eos_id) return true;
    const char *s = t->text[id];
    return strcmp(s, "<|im_end|>") == 0 || strcmp(s, "<|eot_id|>") == 0 ||
           strcmp(s, "<|end|>") == 0 || strcmp(s, "<|endoftext|>") == 0;
}

/* -------------------------------------------------------------- id buffer */

typedef struct { int *v; int n, cap; } ivec;

static void ivec_push(ivec *a, int x) {
    if (a->n == a->cap) {
        a->cap = a->cap ? a->cap * 2 : 64;
        a->v = realloc(a->v, a->cap * sizeof(int));
    }
    a->v[a->n++] = x;
}

/* ------------------------------------------------------------- spm encode */

/* symbols are spans over the working buffer; merging joins spans */
typedef struct { int start, len, next, prev; } sym;

static void spm_encode(tokenizer *t, const char *frag, int frag_len, ivec *out) {
    /* " " prefix, then ' ' -> U+2581 */
    int cap = (frag_len + 1) * 3 + 1;
    char *buf = malloc(cap);
    int blen = 0;
    for (int i = -1; i < frag_len; i++) {
        char c = i < 0 ? ' ' : frag[i];
        if (i < 0 && !t->add_space_prefix) continue;
        if (c == ' ') {
            memcpy(buf + blen, "\xe2\x96\x81", 3);
            blen += 3;
        } else {
            buf[blen++] = c;
        }
    }
    buf[blen] = 0;

    int max_syms = blen + 1;
    sym *syms = malloc(max_syms * sizeof(sym));
    int n_syms = 0;
    for (int i = 0; i < blen;) {
        int l = utf8_len((uint8_t)buf[i]);
        if (i + l > blen) l = 1;
        syms[n_syms] = (sym){ i, l, n_syms + 1, n_syms - 1 };
        n_syms++;
        i += l;
    }
    if (n_syms) syms[n_syms - 1].next = -1;

    /* greedily merge the adjacent pair with the best score */
    char pair[512];
    for (;;) {
        float best_score = -1e30f;
        int best = -1, best_id = -1;
        for (int i = 0; i != -1 && syms[i].next != -1; i = syms[i].next) {
            sym *a = &syms[i], *b = &syms[a->next];
            int len = a->len + b->len;
            if (len >= (int)sizeof(pair)) continue;
            memcpy(pair, buf + a->start, len);
            pair[len] = 0;
            int id = strmap_get(t->vocab, pair);
            if (id >= 0 && t->scores && t->scores[id] > best_score) {
                best_score = t->scores[id];
                best = i;
                best_id = id;
            }
        }
        if (best < 0) break;
        (void)best_id;
        sym *a = &syms[best], *b = &syms[a->next];
        a->len += b->len;
        a->next = b->next;
        if (b->next != -1) syms[b->next].prev = best;
    }

    for (int i = 0; i != -1; i = syms[i].next) {
        int len = syms[i].len;
        if (len < (int)sizeof(pair)) {
            memcpy(pair, buf + syms[i].start, len);
            pair[len] = 0;
            int id = strmap_get(t->vocab, pair);
            if (id >= 0) { ivec_push(out, id); continue; }
        }
        /* unknown piece: byte fallback */
        for (int j = 0; j < len; j++) {
            int bid = t->byte_id[(uint8_t)buf[syms[i].start + j]];
            if (bid >= 0) ivec_push(out, bid);
        }
    }
    free(syms);
    free(buf);
}

/* ------------------------------------------------------------- bpe encode */

static bool is_digit(uint8_t c) { return c >= '0' && c <= '9'; }
static bool is_alpha(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80;
}
static bool is_space(uint8_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

/* approximate gpt2-style pretokenizer: returns length of the next piece */
static int next_piece(const char *s, int n) {
    int i = 0;
    if (i < n && s[i] == ' ') i++;                       /* one leading space */
    if (i < n && is_alpha((uint8_t)s[i])) {
        while (i < n && is_alpha((uint8_t)s[i])) i++;
        return i;
    }
    if (i < n && is_digit((uint8_t)s[i])) {
        int d = 0;
        while (i < n && d < 3 && is_digit((uint8_t)s[i])) i++, d++;
        return i;
    }
    if (i < n && !is_space((uint8_t)s[i])) {             /* punctuation run */
        while (i < n && !is_space((uint8_t)s[i]) &&
               !is_alpha((uint8_t)s[i]) && !is_digit((uint8_t)s[i])) i++;
        return i;
    }
    if (i > 0 && i == n) return i;                       /* lone trailing space */
    /* whitespace run (the space at i=0, if any, belongs to it) */
    i = 0;
    while (i < n && is_space((uint8_t)s[i])) i++;
    /* leave the last space attached to the next word, gpt2-style */
    if (i < n && i > 1 && s[i - 1] == ' ') i--;
    return i > 0 ? i : 1;
}

#define BPE_MAX_PIECE 512

static void bpe_encode_piece(tokenizer *t, const char *piece, int plen, ivec *out) {
    /* map every byte through the gpt2 byte->unicode table */
    char buf[BPE_MAX_PIECE * 2];
    sym syms[BPE_MAX_PIECE];
    int blen = 0, n_syms = 0;
    for (int i = 0; i < plen; i++) {
        int start = blen;
        blen += cp_to_utf8((uint32_t)byte_to_cp[(uint8_t)piece[i]], buf + blen);
        syms[n_syms] = (sym){ start, blen - start, n_syms + 1, n_syms - 1 };
        n_syms++;
    }
    if (!n_syms) return;
    syms[n_syms - 1].next = -1;

    /* repeatedly apply the lowest-ranked merge */
    char pair[BPE_MAX_PIECE * 4 + 2];
    for (;;) {
        int best_rank = INT32_MAX, best = -1;
        for (int i = 0; i != -1 && syms[i].next != -1; i = syms[i].next) {
            sym *a = &syms[i], *b = &syms[a->next];
            memcpy(pair, buf + a->start, a->len);
            pair[a->len] = ' ';
            memcpy(pair + a->len + 1, buf + b->start, b->len);
            pair[a->len + 1 + b->len] = 0;
            int rank = strmap_get(t->merges, pair);
            if (rank >= 0 && rank < best_rank) {
                best_rank = rank;
                best = i;
            }
        }
        if (best < 0) break;
        sym *a = &syms[best], *b = &syms[a->next];
        a->len += b->len;
        a->next = b->next;
        if (b->next != -1) syms[b->next].prev = best;
    }

    for (int i = 0; i != -1; i = syms[i].next) {
        memcpy(pair, buf + syms[i].start, syms[i].len);
        pair[syms[i].len] = 0;
        int id = strmap_get(t->vocab, pair);
        if (id >= 0) {
            ivec_push(out, id);
        } else {
            /* shouldn't happen with a complete vocab; emit per-char */
            for (int j = 0; j < syms[i].len;) {
                int l = utf8_len((uint8_t)buf[syms[i].start + j]);
                memcpy(pair, buf + syms[i].start + j, l);
                pair[l] = 0;
                int cid = strmap_get(t->vocab, pair);
                if (cid >= 0) ivec_push(out, cid);
                j += l;
            }
        }
    }
}

static void bpe_encode(tokenizer *t, const char *frag, int frag_len, ivec *out) {
    for (int i = 0; i < frag_len;) {
        int l = next_piece(frag + i, frag_len - i);
        if (l > BPE_MAX_PIECE) l = BPE_MAX_PIECE;
        bpe_encode_piece(t, frag + i, l, out);
        i += l;
    }
}

/* ----------------------------------------------------------- entry points */

/* match control/user-defined tokens verbatim so chat templates and
 * tool-call markers survive a round trip through the tokenizer */
static int match_special(tokenizer *t, const char *s, int n, int *id) {
    if (!t->types || s[0] != '<') return 0;
    int best = 0;
    for (int i = 0; i < t->n_vocab; i++) {
        if (t->types[i] != 3 && t->types[i] != 4) continue;
        int l = (int)strlen(t->text[i]);
        if (l > best && l <= n && memcmp(s, t->text[i], l) == 0) {
            best = l;
            *id = i;
        }
    }
    return best;
}

int *tokenizer_encode(tokenizer *t, const char *text, bool add_bos, int *n) {
    ivec out = {0};
    if (add_bos && t->bos_id >= 0) ivec_push(&out, t->bos_id);

    int len = (int)strlen(text);
    int frag_start = 0;
    for (int i = 0; i <= len;) {
        int id = -1, sl = i < len ? match_special(t, text + i, len - i, &id) : 0;
        if (i == len || sl > 0) {
            if (i > frag_start) {
                if (t->is_spm) spm_encode(t, text + frag_start, i - frag_start, &out);
                else bpe_encode(t, text + frag_start, i - frag_start, &out);
            }
            if (sl > 0) ivec_push(&out, id);
            i += sl ? sl : 1;
            frag_start = i;
        } else {
            i++;
        }
    }
    *n = out.n;
    return out.v;
}

const char *tokenizer_decode(tokenizer *t, int prev_id, int id) {
    static char buf[1024];
    if (id < 0 || id >= t->n_vocab) return "";
    const char *s = t->text[id];
    if (t->types && (t->types[id] == 3 || t->types[id] == 5)) return ""; /* control/unused */

    int o = 0;
    if (t->is_spm) {
        /* byte token? */
        unsigned b;
        if (s[0] == '<' && sscanf(s, "<0x%02X>", &b) == 1 && strlen(s) == 6) {
            buf[0] = (char)b;
            buf[1] = 0;
            return buf;
        }
        for (int i = 0; s[i] && o < (int)sizeof(buf) - 4;) {
            if ((uint8_t)s[i] == 0xE2 && s[i + 1] &&
                memcmp(s + i, "\xe2\x96\x81", 3) == 0) {
                /* drop the prefix space right after BOS */
                if (!(o == 0 && i == 0 && prev_id == t->bos_id)) buf[o++] = ' ';
                i += 3;
            } else {
                buf[o++] = s[i++];
            }
        }
    } else {
        for (int i = 0; s[i] && o < (int)sizeof(buf) - 4;) {
            int l = utf8_len((uint8_t)s[i]);
            uint32_t cp = utf8_to_cp(s + i, l);
            int b = cp < 512 ? cp_to_byte[cp] : -1;
            if (b >= 0) buf[o++] = (char)b;
            else { memcpy(buf + o, s + i, l); o += l; }
            i += l;
        }
    }
    buf[o] = 0;
    return buf;
}
