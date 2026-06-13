/* json.c - small recursive-descent JSON parser, enough for SearXNG
 * responses and model tool calls. */
#include "json.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const char *p; int depth; } parser;

static jval *parse_value(parser *ps);

static void skip_ws(parser *ps) {
    while (*ps->p == ' ' || *ps->p == '\t' || *ps->p == '\n' || *ps->p == '\r') ps->p++;
}

static jval *jnew(jtype t) {
    jval *v = calloc(1, sizeof(jval));
    v->t = t;
    return v;
}

void json_free(jval *v) {
    if (!v) return;
    free(v->str);
    for (int i = 0; i < v->n; i++) {
        json_free(v->items[i]);
        if (v->keys) free(v->keys[i]);
    }
    free(v->items);
    free(v->keys);
    free(v);
}

static int utf8_out(unsigned cp, char *out) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 63));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 63));
        out[2] = (char)(0x80 | (cp & 63));
        return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 63));
    out[2] = (char)(0x80 | ((cp >> 6) & 63));
    out[3] = (char)(0x80 | (cp & 63));
    return 4;
}

static int hex4(const char *s) {
    int v = 0;
    for (int i = 0; i < 4; i++) {
        char c = s[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= c - '0';
        else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
        else return -1;
    }
    return v;
}

static char *parse_string_raw(parser *ps) {
    if (*ps->p != '"') return NULL;
    ps->p++;
    size_t cap = 32, n = 0;
    char *out = malloc(cap);
    while (*ps->p && *ps->p != '"') {
        if (n + 8 > cap) out = realloc(out, cap *= 2);
        char c = *ps->p;
        if (c == '\\') {
            ps->p++;
            switch (*ps->p) {
            case '"': out[n++] = '"'; break;
            case '\\': out[n++] = '\\'; break;
            case '/': out[n++] = '/'; break;
            case 'b': out[n++] = '\b'; break;
            case 'f': out[n++] = '\f'; break;
            case 'n': out[n++] = '\n'; break;
            case 'r': out[n++] = '\r'; break;
            case 't': out[n++] = '\t'; break;
            case 'u': {
                int cp = hex4(ps->p + 1);
                if (cp < 0) { free(out); return NULL; }
                ps->p += 4;
                if (cp >= 0xD800 && cp < 0xDC00 && ps->p[1] == '\\' && ps->p[2] == 'u') {
                    int lo = hex4(ps->p + 3);
                    if (lo >= 0xDC00 && lo < 0xE000) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        ps->p += 6;
                    }
                }
                n += utf8_out((unsigned)cp, out + n);
                break;
            }
            default: free(out); return NULL;
            }
            ps->p++;
        } else {
            out[n++] = c;
            ps->p++;
        }
    }
    if (*ps->p != '"') { free(out); return NULL; }
    ps->p++;
    out[n] = 0;
    return out;
}

static bool push_item(jval *v, char *key, jval *item) {
    if (!item) { free(key); return false; }
    v->items = realloc(v->items, (v->n + 1) * sizeof(jval *));
    if (key || v->keys) {
        v->keys = realloc(v->keys, (v->n + 1) * sizeof(char *));
        v->keys[v->n] = key;
    }
    v->items[v->n++] = item;
    return true;
}

static jval *parse_value(parser *ps) {
    if (++ps->depth > 64) { ps->depth--; return NULL; }
    skip_ws(ps);
    jval *v = NULL;
    if (*ps->p == '{') {
        ps->p++;
        v = jnew(J_OBJ);
        skip_ws(ps);
        if (*ps->p == '}') { ps->p++; goto done; }
        for (;;) {
            skip_ws(ps);
            char *key = parse_string_raw(ps);
            skip_ws(ps);
            if (!key || *ps->p != ':') { free(key); goto fail; }
            ps->p++;
            if (!push_item(v, key, parse_value(ps))) goto fail;
            skip_ws(ps);
            if (*ps->p == ',') { ps->p++; continue; }
            if (*ps->p == '}') { ps->p++; goto done; }
            goto fail;
        }
    } else if (*ps->p == '[') {
        ps->p++;
        v = jnew(J_ARR);
        skip_ws(ps);
        if (*ps->p == ']') { ps->p++; goto done; }
        for (;;) {
            if (!push_item(v, NULL, parse_value(ps))) goto fail;
            skip_ws(ps);
            if (*ps->p == ',') { ps->p++; continue; }
            if (*ps->p == ']') { ps->p++; goto done; }
            goto fail;
        }
    } else if (*ps->p == '"') {
        char *s = parse_string_raw(ps);
        if (!s) goto fail;
        v = jnew(J_STR);
        v->str = s;
    } else if (strncmp(ps->p, "true", 4) == 0) {
        v = jnew(J_BOOL); v->b = true; ps->p += 4;
    } else if (strncmp(ps->p, "false", 5) == 0) {
        v = jnew(J_BOOL); ps->p += 5;
    } else if (strncmp(ps->p, "null", 4) == 0) {
        v = jnew(J_NULL); ps->p += 4;
    } else {
        char *end;
        double d = strtod(ps->p, &end);
        if (end == ps->p) goto fail;
        v = jnew(J_NUM);
        v->num = d;
        ps->p = end;
    }
done:
    ps->depth--;
    return v;
fail:
    ps->depth--;
    json_free(v);
    return NULL;
}

jval *json_parse(const char *s) {
    parser ps = { s, 0 };
    jval *v = parse_value(&ps);
    if (!v) return NULL;
    skip_ws(&ps);
    if (*ps.p) { json_free(v); return NULL; }   /* trailing garbage */
    return v;
}

jval *json_get(const jval *obj, const char *key) {
    if (!obj || obj->t != J_OBJ) return NULL;
    for (int i = 0; i < obj->n; i++)
        if (strcmp(obj->keys[i], key) == 0) return obj->items[i];
    return NULL;
}

jval *json_at(const jval *arr, int i) {
    if (!arr || arr->t != J_ARR || i < 0 || i >= arr->n) return NULL;
    return arr->items[i];
}

const char *json_str(const jval *v, const char *def) {
    return v && v->t == J_STR ? v->str : def;
}
