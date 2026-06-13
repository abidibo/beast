/* server.c - OpenAI- and Anthropic-compatible HTTP API.
 *
 *   POST /v1/chat/completions   OpenAI chat completions (+ SSE streaming)
 *   POST /v1/messages           Anthropic messages (+ SSE streaming)
 *   GET  /v1/models             model listing (clients probe it)
 *
 * One request at a time, single-threaded: the model is one set of buffers
 * and one KV cache, so concurrency would buy nothing on this engine.
 * Each request restarts at position 0 and re-prefills its full prompt
 * (stateless), simply overwriting the previous request's KV cache rows.
 *
 * Streaming stop sequences are handled with a holdback buffer: any tail of
 * the generated text that could still grow into a stop sequence is kept
 * back, so clients never see a partial stop marker.
 *
 * No auth: the Authorization / x-api-key headers clients send are ignored.
 * Binds 127.0.0.1 by default; use --host to expose it.
 */
#include "beast.h"
#include "json.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#define MAX_HEADER (64 * 1024)
#define MAX_BODY   (32u << 20)
#define MAX_STOPS  8

/* ------------------------------------------------------------- utilities -- */

static void sb_putf(strbuf *b, const char *fmt, ...) {
    char tmp[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    sb_put(b, tmp);
}

/* append a JSON string literal, quotes included */
static void sb_put_jstr(strbuf *b, const char *s) {
    sb_put(b, "\"");
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        switch (c) {
        case '"':  sb_put(b, "\\\""); break;
        case '\\': sb_put(b, "\\\\"); break;
        case '\n': sb_put(b, "\\n"); break;
        case '\r': sb_put(b, "\\r"); break;
        case '\t': sb_put(b, "\\t"); break;
        default:
            if (c < 0x20) sb_putf(b, "\\u%04x", c);
            else { char t[2] = { (char)c, 0 }; sb_put(b, t); }
        }
    }
    sb_put(b, "\"");
}

static double jnum(const jval *v, double def) {
    return v && v->t == J_NUM ? v->num : def;
}

static bool jbool(const jval *v, bool def) {
    return v && v->t == J_BOOL ? v->b : def;
}

typedef struct { int fd; bool ok; } conn;

static bool send_all(conn *c, const void *buf, size_t n) {
    const char *p = buf;
    while (c->ok && n > 0) {
        ssize_t k = send(c->fd, p, n, MSG_NOSIGNAL);
        if (k <= 0) { c->ok = false; break; }
        p += k;
        n -= (size_t)k;
    }
    return c->ok;
}

static void send_sb(conn *c, strbuf *b) {
    send_all(c, b->p ? b->p : "", b->n);
    free(b->p);
    memset(b, 0, sizeof(*b));
}

/* ------------------------------------------------------------------ http -- */

static void http_resp(conn *c, int code, const char *status, const char *ctype,
                      const char *body) {
    strbuf h = {0};
    sb_putf(&h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n"
            "Connection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
            code, status, ctype, strlen(body));
    sb_put(&h, body);
    send_sb(c, &h);
}

/* api: 0 = OpenAI error shape, 1 = Anthropic error shape */
static void http_err(conn *c, int code, int api, const char *msg) {
    strbuf b = {0};
    if (api == 0) {
        sb_put(&b, "{\"error\":{\"message\":");
        sb_put_jstr(&b, msg);
        sb_put(&b, ",\"type\":\"invalid_request_error\"}}");
    } else {
        sb_put(&b, "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":");
        sb_put_jstr(&b, msg);
        sb_put(&b, "}}");
    }
    http_resp(c, code, code == 400 ? "Bad Request" : "Not Found",
              "application/json", b.p ? b.p : "{}");
    free(b.p);
}

static void sse_begin(conn *c) {
    const char *h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\nConnection: close\r\n"
                    "Access-Control-Allow-Origin: *\r\n\r\n";
    send_all(c, h, strlen(h));
}

/* one SSE frame; event name optional (OpenAI omits it, Anthropic uses it) */
static void sse_send(conn *c, const char *event, strbuf *json) {
    strbuf f = {0};
    if (event) sb_putf(&f, "event: %s\n", event);
    sb_put(&f, "data: ");
    sb_put(&f, json->p ? json->p : "");
    sb_put(&f, "\n\n");
    free(json->p);
    memset(json, 0, sizeof(*json));
    send_sb(c, &f);
}

/* read one request; returns malloc'd NUL-terminated body (possibly empty),
 * fills method/path. NULL on malformed input. */
static char *read_request(int fd, char *method, size_t msz, char *path, size_t psz) {
    strbuf h = {0};
    size_t body_start = 0;
    for (;;) {
        char tmp[4096];
        ssize_t k = recv(fd, tmp, sizeof(tmp), 0);
        if (k <= 0) { free(h.p); return NULL; }
        size_t old = h.n;
        h.n += (size_t)k;
        if (h.n + 1 > h.cap) {
            h.cap = h.n * 2 + 256;
            h.p = realloc(h.p, h.cap);
        }
        memcpy(h.p + old, tmp, (size_t)k);
        h.p[h.n] = 0;
        char *end = strstr(h.p, "\r\n\r\n");
        if (end) { body_start = (size_t)(end - h.p) + 4; break; }
        if (h.n > MAX_HEADER) { free(h.p); return NULL; }
    }

    if (sscanf(h.p, "%15s %255s", method, path) != 2) { free(h.p); return NULL; }
    (void)msz; (void)psz;

    size_t clen = 0;
    for (char *l = h.p; (l = strchr(l, '\n')) != NULL;) {
        l++;
        if (strncasecmp(l, "content-length:", 15) == 0) {
            clen = strtoul(l + 15, NULL, 10);
            break;
        }
    }
    if (clen > MAX_BODY) { free(h.p); return NULL; }

    char *body = malloc(clen + 1);
    size_t have = h.n - body_start;
    if (have > clen) have = clen;
    memcpy(body, h.p + body_start, have);
    while (have < clen) {
        ssize_t k = recv(fd, body + have, clen - have, 0);
        if (k <= 0) { free(h.p); free(body); return NULL; }
        have += (size_t)k;
    }
    body[clen] = 0;
    free(h.p);
    return body;
}

/* -------------------------------------------------------- request parsing -- */

/* message content: either a string or an array of {"type":"text","text":..}
 * blocks (both APIs); concatenates the text parts */
static void put_content(strbuf *out, const jval *content) {
    if (!content) return;
    if (content->t == J_STR) {
        sb_put(out, content->str);
        return;
    }
    if (content->t == J_ARR)
        for (int i = 0; i < content->n; i++) {
            const jval *part = json_at(content, i);
            const char *text = json_str(json_get(part, "text"), NULL);
            if (text) sb_put(out, text);
        }
}

/* build the full templated prompt from system + messages */
static char *build_prompt(model *m, const char *system, const jval *messages) {
    int kind = chat_detect_template(m);
    strbuf b = {0};
    if (system && system[0]) chat_fmt_msg(&b, kind, "system", system);
    for (int i = 0; i < (messages ? messages->n : 0); i++) {
        const jval *msg = json_at(messages, i);
        const char *role = json_str(json_get(msg, "role"), "user");
        if (strcmp(role, "user") && strcmp(role, "assistant") && strcmp(role, "system"))
            role = "user";      /* tool/other roles degrade to user */
        strbuf content = {0};
        put_content(&content, json_get(msg, "content"));
        chat_fmt_msg(&b, kind, role, content.p ? content.p : "");
        free(content.p);
    }
    chat_fmt_open(&b, kind);
    return b.p;
}

static int parse_stops(const jval *v, char **stops) {
    int n = 0;
    if (!v) return 0;
    if (v->t == J_STR) stops[n++] = v->str;
    else if (v->t == J_ARR)
        for (int i = 0; i < v->n && n < MAX_STOPS; i++) {
            const char *s = json_str(json_at(v, i), NULL);
            if (s) stops[n++] = (char *)s;
        }
    return n;
}

/* ------------------------------------------------------------- generation -- */

enum { FIN_EOG, FIN_STOP, FIN_LENGTH, FIN_TOOLONG };

/* unique enough per process lifetime */
static void make_id(char *out, size_t sz, const char *prefix) {
    static unsigned long long counter;
    snprintf(out, sz, "%s%llx-%llx", prefix,
             (unsigned long long)time(NULL), ++counter);
}

typedef bool (*piece_fn)(void *ud, const char *piece);    /* false = abort */

/* longest suffix of text that is a proper prefix of some stop sequence
 * (text it would be premature to stream out) */
static size_t stop_holdback(const char *text, size_t n, char **stops, int n_stops) {
    size_t hold = 0;
    for (int s = 0; s < n_stops; s++) {
        size_t slen = strlen(stops[s]);
        for (size_t k = slen > n ? n : slen - 1; k > hold; k--)
            if (memcmp(text + n - k, stops[s], k) == 0) { hold = k; break; }
    }
    return hold;
}

/* checks whether any stop sequence ends the text; returns its offset or -1 */
static ssize_t stop_hit(const char *text, size_t n, char **stops, int n_stops) {
    for (int s = 0; s < n_stops; s++) {
        size_t slen = strlen(stops[s]);
        if (slen && slen <= n && memcmp(text + n - slen, stops[s], slen) == 0)
            return (ssize_t)(n - slen);
    }
    return -1;
}

/* prefill the prompt and decode up to max_new tokens; emits stream pieces
 * through cb (holdback applied), returns the malloc'd complete text
 * (truncated at a stop sequence) or NULL when the prompt doesn't fit. */
static char *generate(model *m, sampler *smp, const char *prompt, int max_new,
                      char **stops, int n_stops, piece_fn cb, void *ud,
                      int *n_prompt, int *n_gen, int *finish) {
    int np;
    int *toks = tokenizer_encode(&m->tok, prompt, m->tok.add_bos, &np);
    *n_prompt = np;
    *n_gen = 0;
    if (np == 0 || np + 1 >= m->cfg.seq_len) {
        free(toks);
        *finish = FIN_TOOLONG;
        return NULL;
    }
    int pos = 0;
    float *logits = prefill(m, toks, np, &pos);
    free(toks);

    strbuf text = {0};
    size_t emitted = 0;
    *finish = FIN_LENGTH;
    for (int i = 0; (max_new <= 0 || i < max_new) && pos < m->cfg.seq_len; i++) {
        int next = sample(smp, logits, m->cfg.vocab_size);
        if (tokenizer_is_eog(&m->tok, next)) { *finish = FIN_EOG; break; }
        sb_put(&text, tokenizer_decode(&m->tok, -1, next));
        (*n_gen)++;

        ssize_t cut = stop_hit(text.p, text.n, stops, n_stops);
        if (cut >= 0) {
            text.n = (size_t)cut;
            text.p[text.n] = 0;
            *finish = FIN_STOP;
            break;
        }
        if (cb) {
            size_t hold = stop_holdback(text.p, text.n, stops, n_stops);
            if (text.n - hold > emitted) {
                char saved = text.p[text.n - hold];
                text.p[text.n - hold] = 0;
                bool go = cb(ud, text.p + emitted);
                text.p[text.n - hold] = saved;
                emitted = text.n - hold;
                if (!go) break;     /* client went away */
            }
        }
        logits = model_forward(m, &next, 1, pos);
        pos++;
    }
    if (cb && text.n > emitted)
        cb(ud, text.p + emitted);
    return text.p ? text.p : calloc(1, 1);
}

/* ------------------------------------------------------- OpenAI endpoint -- */

typedef struct {
    conn *c;
    const char *id, *model_name;
    bool first;
} oa_stream;

static bool oa_piece(void *ud, const char *piece) {
    oa_stream *st = ud;
    strbuf j = {0};
    sb_putf(&j, "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"model\":", st->id);
    sb_put_jstr(&j, st->model_name);
    sb_put(&j, ",\"choices\":[{\"index\":0,\"delta\":{");
    if (st->first) {
        sb_put(&j, "\"role\":\"assistant\",");
        st->first = false;
    }
    sb_put(&j, "\"content\":");
    sb_put_jstr(&j, piece);
    sb_put(&j, "},\"finish_reason\":null}]}");
    sse_send(st->c, NULL, &j);
    return st->c->ok;
}

static void handle_openai(conn *c, model *m, sampler *smp, const jval *req,
                          const char *model_name) {
    const jval *messages = json_get(req, "messages");
    if (!messages || messages->t != J_ARR || messages->n == 0) {
        http_err(c, 400, 0, "'messages' must be a non-empty array");
        return;
    }
    sampler s = *smp;
    s.temp = (float)jnum(json_get(req, "temperature"), s.temp);
    s.top_p = (float)jnum(json_get(req, "top_p"), s.top_p);
    int max_new = (int)jnum(json_get(req, "max_completion_tokens"),
                            jnum(json_get(req, "max_tokens"), 0));
    bool stream = jbool(json_get(req, "stream"), false);
    char *stops[MAX_STOPS];
    int n_stops = parse_stops(json_get(req, "stop"), stops);

    char *prompt = build_prompt(m, NULL, messages);
    char id[48];
    make_id(id, sizeof(id), "chatcmpl-");

    oa_stream st = { c, id, model_name, true };
    if (stream) sse_begin(c);

    int np, ng, fin;
    char *text = generate(m, &s, prompt, max_new, stops, n_stops,
                          stream ? oa_piece : NULL, &st, &np, &ng, &fin);
    smp->rng = s.rng;
    free(prompt);
    if (!text) {
        if (!stream) http_err(c, 400, 0, "prompt does not fit in the context window");
        else { c->ok = false; }
        return;
    }
    const char *reason = fin == FIN_LENGTH ? "length" : "stop";

    if (stream) {
        strbuf j = {0};
        sb_putf(&j, "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"model\":", id);
        sb_put_jstr(&j, model_name);
        sb_putf(&j, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}",
                reason);
        sse_send(c, NULL, &j);
        send_all(c, "data: [DONE]\n\n", 15);
    } else {
        strbuf j = {0};
        sb_putf(&j, "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%lld,\"model\":",
                id, (long long)time(NULL));
        sb_put_jstr(&j, model_name);
        sb_put(&j, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        sb_put_jstr(&j, text);
        sb_putf(&j, "},\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                reason, np, ng, np + ng);
        http_resp(c, 200, "OK", "application/json", j.p);
        free(j.p);
    }
    free(text);
}

/* ---------------------------------------------------- Anthropic endpoint -- */

typedef struct { conn *c; } an_stream;

static bool an_piece(void *ud, const char *piece) {
    an_stream *st = ud;
    strbuf j = {0};
    sb_put(&j, "{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":");
    sb_put_jstr(&j, piece);
    sb_put(&j, "}}");
    sse_send(st->c, "content_block_delta", &j);
    return st->c->ok;
}

static void handle_anthropic(conn *c, model *m, sampler *smp, const jval *req,
                             const char *model_name) {
    const jval *messages = json_get(req, "messages");
    if (!messages || messages->t != J_ARR || messages->n == 0) {
        http_err(c, 400, 1, "'messages' must be a non-empty array");
        return;
    }
    const jval *maxtok = json_get(req, "max_tokens");
    if (!maxtok || maxtok->t != J_NUM) {
        http_err(c, 400, 1, "'max_tokens' is required");
        return;
    }
    sampler s = *smp;
    s.temp = (float)jnum(json_get(req, "temperature"), s.temp);
    s.top_p = (float)jnum(json_get(req, "top_p"), s.top_p);
    s.top_k = (int)jnum(json_get(req, "top_k"), s.top_k);
    bool stream = jbool(json_get(req, "stream"), false);
    char *stops[MAX_STOPS];
    int n_stops = parse_stops(json_get(req, "stop_sequences"), stops);

    strbuf sys = {0};
    put_content(&sys, json_get(req, "system"));    /* string or content blocks */
    char *prompt = build_prompt(m, sys.p, messages);
    free(sys.p);

    char id[48];
    make_id(id, sizeof(id), "msg_");

    int np, ng, fin;
    an_stream st = { c };
    if (stream) {
        /* usage.input_tokens in message_start is only known after encoding;
         * send 0 there and the real numbers in message_delta (clients use
         * the final values) */
        sse_begin(c);
        strbuf j = {0};
        sb_putf(&j, "{\"type\":\"message_start\",\"message\":{\"id\":\"%s\","
                "\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":", id);
        sb_put_jstr(&j, model_name);
        sb_put(&j, ",\"stop_reason\":null,\"usage\":{\"input_tokens\":0,\"output_tokens\":0}}}");
        sse_send(c, "message_start", &j);
        sb_put(&j, "{\"type\":\"content_block_start\",\"index\":0,"
                "\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");
        sse_send(c, "content_block_start", &j);
    }

    char *text = generate(m, &s, prompt, (int)maxtok->num, stops, n_stops,
                          stream ? an_piece : NULL, &st, &np, &ng, &fin);
    smp->rng = s.rng;
    free(prompt);
    if (!text) {
        if (!stream) http_err(c, 400, 1, "prompt does not fit in the context window");
        else c->ok = false;
        return;
    }
    const char *reason = fin == FIN_STOP ? "stop_sequence"
                       : fin == FIN_LENGTH ? "max_tokens" : "end_turn";

    if (stream) {
        strbuf j = {0};
        sb_put(&j, "{\"type\":\"content_block_stop\",\"index\":0}");
        sse_send(c, "content_block_stop", &j);
        sb_putf(&j, "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"%s\","
                "\"stop_sequence\":null},\"usage\":{\"input_tokens\":%d,\"output_tokens\":%d}}",
                reason, np, ng);
        sse_send(c, "message_delta", &j);
        sb_put(&j, "{\"type\":\"message_stop\"}");
        sse_send(c, "message_stop", &j);
    } else {
        strbuf j = {0};
        sb_putf(&j, "{\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\",\"model\":", id);
        sb_put_jstr(&j, model_name);
        sb_put(&j, ",\"content\":[{\"type\":\"text\",\"text\":");
        sb_put_jstr(&j, text);
        sb_putf(&j, "}],\"stop_reason\":\"%s\",\"stop_sequence\":null,"
                "\"usage\":{\"input_tokens\":%d,\"output_tokens\":%d}}",
                reason, np, ng);
        http_resp(c, 200, "OK", "application/json", j.p);
        free(j.p);
    }
    free(text);
}

/* ------------------------------------------------------------- main loop -- */

static void handle_conn(conn *c, model *m, sampler *smp, const char *model_name) {
    char method[16] = {0}, path[256] = {0};
    char *body = read_request(c->fd, method, sizeof(method), path, sizeof(path));
    if (!body) return;

    if (!strcmp(method, "OPTIONS")) {
        const char *h = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\n"
            "Connection: close\r\n\r\n";
        send_all(c, h, strlen(h));
    } else if (!strcmp(method, "GET") && !strcmp(path, "/v1/models")) {
        strbuf j = {0};
        sb_put(&j, "{\"object\":\"list\",\"data\":[{\"id\":");
        sb_put_jstr(&j, model_name);
        sb_putf(&j, ",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"beast\"}]}",
                (long long)time(NULL));
        http_resp(c, 200, "OK", "application/json", j.p);
        free(j.p);
    } else if (!strcmp(method, "POST") &&
               (!strcmp(path, "/v1/chat/completions") || !strcmp(path, "/v1/messages"))) {
        bool anthropic = path[4] == 'm';
        jval *req = json_parse(body);
        if (!req) {
            http_err(c, 400, anthropic, "request body is not valid JSON");
        } else {
            if (anthropic) handle_anthropic(c, m, smp, req, model_name);
            else handle_openai(c, m, smp, req, model_name);
            json_free(req);
        }
    } else {
        http_err(c, 404, 0, "unknown endpoint (try /v1/chat/completions or /v1/messages)");
    }
    free(body);
}

int server_main(model *m, sampler *smp, const char *host, int port) {
    signal(SIGPIPE, SIG_IGN);
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) { perror("socket"); return 1; }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        fprintf(stderr, "bad --host address '%s'\n", host);
        return 1;
    }
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) { perror("bind"); return 1; }
    if (listen(fd, 16) < 0) { perror("listen"); return 1; }

    const char *name = gguf_get_str(m->g, "general.name", "beast");
    fprintf(stderr, "serving %s on http://%s:%d\n"
            "  OpenAI:    POST /v1/chat/completions\n"
            "  Anthropic: POST /v1/messages\n", name, host, port);

    for (;;) {
        conn c = { accept(fd, NULL, NULL), true };
        if (c.fd < 0) {
            if (errno == EINTR) continue;
            perror("accept");
            break;
        }
        setsockopt(c.fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        handle_conn(&c, m, smp, name);
        close(c.fd);
    }
    close(fd);
    return 0;
}
