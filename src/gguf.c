/* gguf.c - GGUF v2/v3 file parser. Metadata is copied out of the file;
 * tensor data stays mmap'd and is read in place during inference. */
#include "beast.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define GGUF_MAGIC 0x46554747u /* "GGUF" */

typedef struct { const uint8_t *p, *end; bool fail; } cursor;

static bool need(cursor *c, size_t n) {
    if (c->fail || (size_t)(c->end - c->p) < n) { c->fail = true; return false; }
    return true;
}
static uint32_t rd_u32(cursor *c) {
    uint32_t v = 0;
    if (need(c, 4)) { memcpy(&v, c->p, 4); c->p += 4; }
    return v;
}
static uint64_t rd_u64(cursor *c) {
    uint64_t v = 0;
    if (need(c, 8)) { memcpy(&v, c->p, 8); c->p += 8; }
    return v;
}
/* gguf string: u64 length + bytes (not NUL terminated) -> malloc'd C string */
static char *rd_str(cursor *c) {
    uint64_t len = rd_u64(c);
    if (!need(c, len)) return NULL;
    char *s = malloc(len + 1);
    if (!s) { c->fail = true; return NULL; }
    memcpy(s, c->p, len);
    s[len] = 0;
    c->p += len;
    return s;
}

static const size_t scalar_size[] = {
    [GGUF_TYPE_UINT8] = 1, [GGUF_TYPE_INT8] = 1,
    [GGUF_TYPE_UINT16] = 2, [GGUF_TYPE_INT16] = 2,
    [GGUF_TYPE_UINT32] = 4, [GGUF_TYPE_INT32] = 4,
    [GGUF_TYPE_FLOAT32] = 4, [GGUF_TYPE_BOOL] = 1,
    [GGUF_TYPE_UINT64] = 8, [GGUF_TYPE_INT64] = 8,
    [GGUF_TYPE_FLOAT64] = 8,
};

static bool rd_kv(cursor *c, gguf_kv *kv) {
    kv->key = rd_str(c);
    kv->type = rd_u32(c);
    if (c->fail) return false;

    if (kv->type == GGUF_TYPE_STRING) {
        kv->n = 1;
        char **arr = malloc(sizeof(char *));
        arr[0] = rd_str(c);
        kv->data = arr;
    } else if (kv->type == GGUF_TYPE_ARRAY) {
        kv->arr_type = rd_u32(c);
        kv->n = rd_u64(c);
        if (c->fail) return false;
        if (kv->arr_type == GGUF_TYPE_STRING) {
            char **arr = calloc(kv->n, sizeof(char *));
            for (uint64_t i = 0; i < kv->n && !c->fail; i++) arr[i] = rd_str(c);
            kv->data = arr;
        } else {
            /* nested arrays don't occur in practice and are not supported */
            size_t es = kv->arr_type <= GGUF_TYPE_FLOAT64 &&
                        kv->arr_type != GGUF_TYPE_ARRAY ? scalar_size[kv->arr_type] : 0;
            if (es == 0 || !need(c, es * kv->n)) { c->fail = true; return false; }
            kv->data = malloc(es * kv->n);
            memcpy(kv->data, c->p, es * kv->n);
            c->p += es * kv->n;
        }
    } else {
        size_t es = kv->type <= GGUF_TYPE_FLOAT64 ? scalar_size[kv->type] : 0;
        if (es == 0 || !need(c, es)) { c->fail = true; return false; }
        kv->n = 1;
        kv->data = malloc(es);
        memcpy(kv->data, c->p, es);
        c->p += es;
    }
    return !c->fail;
}

gguf_kv *gguf_get(gguf_file *g, const char *key) {
    for (uint64_t i = 0; i < g->n_kv; i++)
        if (strcmp(g->kv[i].key, key) == 0) return &g->kv[i];
    return NULL;
}

int64_t gguf_get_int(gguf_file *g, const char *key, int64_t def) {
    gguf_kv *kv = gguf_get(g, key);
    if (!kv || !kv->data) return def;
    switch (kv->type) {
    case GGUF_TYPE_UINT8:  return *(uint8_t *)kv->data;
    case GGUF_TYPE_INT8:   return *(int8_t *)kv->data;
    case GGUF_TYPE_UINT16: return *(uint16_t *)kv->data;
    case GGUF_TYPE_INT16:  return *(int16_t *)kv->data;
    case GGUF_TYPE_UINT32: return *(uint32_t *)kv->data;
    case GGUF_TYPE_INT32:  return *(int32_t *)kv->data;
    case GGUF_TYPE_UINT64: return (int64_t)*(uint64_t *)kv->data;
    case GGUF_TYPE_INT64:  return *(int64_t *)kv->data;
    case GGUF_TYPE_BOOL:   return *(uint8_t *)kv->data;
    default: return def;
    }
}

float gguf_get_f32(gguf_file *g, const char *key, float def) {
    gguf_kv *kv = gguf_get(g, key);
    if (!kv || !kv->data) return def;
    if (kv->type == GGUF_TYPE_FLOAT32) return *(float *)kv->data;
    if (kv->type == GGUF_TYPE_FLOAT64) return (float)*(double *)kv->data;
    return (float)gguf_get_int(g, key, (int64_t)def);
}

bool gguf_get_bool(gguf_file *g, const char *key, bool def) {
    gguf_kv *kv = gguf_get(g, key);
    if (!kv || kv->type != GGUF_TYPE_BOOL || !kv->data) return def;
    return *(uint8_t *)kv->data != 0;
}

const char *gguf_get_str(gguf_file *g, const char *key, const char *def) {
    gguf_kv *kv = gguf_get(g, key);
    if (!kv || kv->type != GGUF_TYPE_STRING || !kv->data) return def;
    return ((char **)kv->data)[0];
}

gguf_tensor *gguf_find_tensor(gguf_file *g, const char *name) {
    for (uint64_t i = 0; i < g->n_tensors; i++)
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    return NULL;
}

const char *ggml_type_name(uint32_t t) {
    switch (t) {
    case GGML_TYPE_F32:  return "F32";
    case GGML_TYPE_F16:  return "F16";
    case GGML_TYPE_Q4_0: return "Q4_0";
    case GGML_TYPE_Q4_1: return "Q4_1";
    case GGML_TYPE_Q5_0: return "Q5_0";
    case GGML_TYPE_Q5_1: return "Q5_1";
    case GGML_TYPE_Q8_0: return "Q8_0";
    case GGML_TYPE_Q2_K: return "Q2_K";
    case GGML_TYPE_Q3_K: return "Q3_K";
    case GGML_TYPE_Q4_K: return "Q4_K";
    case GGML_TYPE_Q5_K: return "Q5_K";
    case GGML_TYPE_Q6_K: return "Q6_K";
    default: return "?";
    }
}

gguf_file *gguf_open(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return NULL; }
    struct stat st;
    fstat(fd, &st);

    void *map = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); close(fd); return NULL; }

    gguf_file *g = calloc(1, sizeof(*g));
    g->fd = fd;
    g->map = map;
    g->map_size = st.st_size;

    cursor c = { .p = map, .end = (uint8_t *)map + st.st_size };

    if (rd_u32(&c) != GGUF_MAGIC) {
        fprintf(stderr, "%s: not a GGUF file\n", path);
        goto fail;
    }
    g->version = rd_u32(&c);
    if (g->version < 2 || g->version > 3) {
        fprintf(stderr, "%s: unsupported GGUF version %u\n", path, g->version);
        goto fail;
    }
    g->n_tensors = rd_u64(&c);
    g->n_kv = rd_u64(&c);

    g->kv = calloc(g->n_kv, sizeof(gguf_kv));
    for (uint64_t i = 0; i < g->n_kv; i++) {
        if (!rd_kv(&c, &g->kv[i])) {
            fprintf(stderr, "%s: corrupt metadata\n", path);
            goto fail;
        }
    }

    g->tensors = calloc(g->n_tensors, sizeof(gguf_tensor));
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        gguf_tensor *t = &g->tensors[i];
        t->name = rd_str(&c);
        t->n_dims = rd_u32(&c);
        if (c.fail || t->n_dims > 4) goto corrupt;
        t->n_elements = 1;
        for (uint32_t d = 0; d < 4; d++) t->ne[d] = 1;
        for (uint32_t d = 0; d < t->n_dims; d++) {
            t->ne[d] = rd_u64(&c);
            t->n_elements *= t->ne[d];
        }
        t->type = rd_u32(&c);
        t->data = (void *)(uintptr_t)rd_u64(&c); /* offset for now */
        if (c.fail) goto corrupt;
    }

    /* tensor data section starts at the end of the header, aligned */
    uint64_t align = (uint64_t)gguf_get_int(g, "general.alignment", 32);
    size_t off = (size_t)(c.p - (const uint8_t *)map);
    off = (off + align - 1) / align * align;

    for (uint64_t i = 0; i < g->n_tensors; i++) {
        gguf_tensor *t = &g->tensors[i];
        size_t rows = t->n_elements / t->ne[0];
        t->nbytes = ggml_row_bytes(t->type, t->ne[0]) * rows;
        size_t tof = off + (size_t)(uintptr_t)t->data;
        if (tof + t->nbytes > g->map_size) goto corrupt;
        t->data = (uint8_t *)map + tof;
    }
    return g;

corrupt:
    fprintf(stderr, "%s: corrupt tensor table\n", path);
fail:
    gguf_close(g);
    return NULL;
}

void gguf_close(gguf_file *g) {
    if (!g) return;
    for (uint64_t i = 0; i < g->n_kv; i++) {
        gguf_kv *kv = &g->kv[i];
        if (kv->type == GGUF_TYPE_STRING ||
            (kv->type == GGUF_TYPE_ARRAY && kv->arr_type == GGUF_TYPE_STRING)) {
            char **arr = kv->data;
            for (uint64_t j = 0; arr && j < kv->n; j++) free(arr[j]);
        }
        free(kv->data);
        free(kv->key);
    }
    free(g->kv);
    for (uint64_t i = 0; i < g->n_tensors; i++) free(g->tensors[i].name);
    free(g->tensors);
    if (g->map) munmap(g->map, g->map_size);
    if (g->fd >= 0) close(g->fd);
    free(g);
}
