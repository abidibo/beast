/* chat.c - interactive multi-turn chat with Hermes-style tool calling.
 *
 * Conversation history lives in the KV cache: each turn only prefills the
 * newly appended template text, never the whole transcript. When the model
 * emits <tool_call>{"name":"web_search",...}</tool_call> we run the query
 * against SearXNG, append the result as a tool response and let the model
 * continue. */
#include "beast.h"
#include "json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <signal.h>
#include <termios.h>
#include <unistd.h>

#define DIM "\x1b[2m"
#define BOLD "\x1b[1m"
#define CYAN "\x1b[36m"
#define RESET "\x1b[0m"

void sb_put(strbuf *s, const char *t) {
    size_t len = strlen(t);
    if (s->n + len + 1 > s->cap) {
        s->cap = (s->n + len + 1) * 2 + 256;
        s->p = realloc(s->p, s->cap);
    }
    memcpy(s->p + s->n, t, len);
    s->n += len;
    s->p[s->n] = 0;
}

static void sb_put_c(strbuf *s, char c) {
    char t[2] = { c, 0 };
    sb_put(s, t);
}

static const char *TOOLS_BLOCK =
    "\n\n# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
    "{\"type\": \"function\", \"function\": {\"name\": \"web_search\", "
    "\"description\": \"Search the web for current information. Use this for "
    "questions about recent events or facts you are unsure about.\", "
    "\"parameters\": {\"type\": \"object\", \"properties\": {\"query\": "
    "{\"type\": \"string\", \"description\": \"the search query\"}}, "
    "\"required\": [\"query\"]}}}\n"
    "{\"type\": \"function\", \"function\": {\"name\": \"fetch_url\", "
    "\"description\": \"Fetch a web page and read its article text. Use this "
    "when the user gives you a URL and asks about its content. Always emit the "
    "exact same URL you were given, character for character, in the tool call.\", "
    "\"parameters\": {\"type\": \"object\", \"properties\": {\"url\": "
    "{\"type\": \"string\", \"description\": \"the page URL to fetch\"}}, "
    "\"required\": [\"url\"]}}}\n"
    "</tools>\n\n"
    "For each function call, return a json object with function name and "
    "arguments within <tool_call></tool_call> XML tags:\n"
    "<tool_call>\n"
    "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
    "</tool_call>";

int chat_detect_template(model *m) {
    const char *tmpl = gguf_get_str(m->g, "tokenizer.chat_template", "");
    if (strstr(tmpl, "<|im_start|>")) return TMPL_CHATML;
    if (strstr(tmpl, "<|start_header_id|>")) return TMPL_LLAMA3;
    fprintf(stderr, "warning: no known chat template in gguf, assuming ChatML\n");
    return TMPL_CHATML;
}

void chat_fmt_msg(strbuf *b, int kind, const char *role, const char *content) {
    if (kind == TMPL_CHATML) {
        sb_put(b, "<|im_start|>");
        sb_put(b, role);
        sb_put(b, "\n");
        sb_put(b, content);
        sb_put(b, "<|im_end|>\n");
    } else {
        sb_put(b, "<|start_header_id|>");
        sb_put(b, role);
        sb_put(b, "<|end_header_id|>\n\n");
        sb_put(b, content);
        sb_put(b, "<|eot_id|>");
    }
}

void chat_fmt_open(strbuf *b, int kind) {
    sb_put(b, kind == TMPL_CHATML ? "<|im_start|>assistant\n"
                                  : "<|start_header_id|>assistant<|end_header_id|>\n\n");
}

static void fmt_system(strbuf *b, int kind, const char *sys) {
    if (kind == TMPL_CHATML) {
        sb_put(b, "<|im_start|>system\n");
        sb_put(b, sys);
        sb_put(b, TOOLS_BLOCK);
        sb_put(b, "<|im_end|>\n");
    } else {
        sb_put(b, "<|start_header_id|>system<|end_header_id|>\n\n");
        sb_put(b, sys);
        sb_put(b, TOOLS_BLOCK);
        sb_put(b, "<|eot_id|>");
    }
}

static void fmt_user(strbuf *b, int kind, const char *text) {
    if (kind == TMPL_CHATML) {
        sb_put(b, "<|im_start|>user\n");
        sb_put(b, text);
        sb_put(b, "<|im_end|>\n<|im_start|>assistant\n");
    } else {
        sb_put(b, "<|start_header_id|>user<|end_header_id|>\n\n");
        sb_put(b, text);
        sb_put(b, "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
    }
}

static void fmt_tool_response(strbuf *b, int kind, const char *result) {
    if (kind == TMPL_CHATML) {
        sb_put(b, "<|im_start|>user\n<tool_response>\n");
        sb_put(b, result);
        sb_put(b, "\n</tool_response><|im_end|>\n<|im_start|>assistant\n");
    } else {
        sb_put(b, "<|start_header_id|>ipython<|end_header_id|>\n\n");
        sb_put(b, result);
        sb_put(b, "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
    }
}

/* Reading user input. On a terminal we switch stdin to non-canonical mode
 * and do our own echo: the kernel's canonical line buffer tops out at 4095
 * bytes, which silently wedges the tty on any larger paste. Bracketed
 * paste (ESC[200~ / ESC[201~) tells us which newlines were pasted (kept in
 * the message) versus typed (submits it). */
#define PASTE_BEGIN_ENABLE  "\x1b[?2004h"
#define PASTE_BEGIN_DISABLE "\x1b[?2004l"

static struct termios orig_tio;
static bool tio_saved;

static void restore_terminal(void) {
    if (tio_saved) tcsetattr(0, TCSANOW, &orig_tio);
    fputs(PASTE_BEGIN_DISABLE, stdout);
    fflush(stdout);
}

static void on_sigint(int sig) {
    (void)sig;
    restore_terminal();
    _exit(130);
}

static char *finish_message(strbuf *msg) {
    while (msg->n > 0 && (msg->p[msg->n - 1] == '\n' || msg->p[msg->n - 1] == '\r' ||
                          msg->p[msg->n - 1] == ' '))
        msg->p[--msg->n] = 0;
    return msg->p ? msg->p : calloc(1, 1);
}

static char *read_message_tty(void) {
    struct termios raw = orig_tio;
    raw.c_lflag &= ~(ICANON | ECHO);
    raw.c_cc[VMIN] = 1;
    raw.c_cc[VTIME] = 0;
    tcsetattr(0, TCSANOW, &raw);

    strbuf msg = {0};
    bool in_paste = false, eof = false, done = false;
    while (!done) {
        unsigned char c;
        if (read(0, &c, 1) != 1) { eof = msg.n == 0; break; }
        if (c == 0x1b) {                        /* escape sequence */
            unsigned char b;
            if (read(0, &b, 1) != 1 || b != '[') continue;
            char seq[8] = {0};
            int n = 0;
            while (n < 7 && read(0, &b, 1) == 1) {
                seq[n++] = (char)b;
                if (b >= 0x40 && b <= 0x7E) break;  /* CSI final byte */
            }
            if (strcmp(seq, "200~") == 0) in_paste = true;
            else if (strcmp(seq, "201~") == 0) in_paste = false;
            /* anything else (arrow keys, ...) is ignored */
        } else if (c == '\r' || c == '\n') {
            fputs("\r\n", stdout);
            if (in_paste) sb_put_c(&msg, '\n');
            else done = true;                   /* typed Enter submits */
        } else if (c == 0x7F || c == 0x08) {    /* backspace */
            if (msg.n) {
                while (msg.n && (msg.p[msg.n - 1] & 0xC0) == 0x80) msg.p[--msg.n] = 0;
                if (msg.n) msg.p[--msg.n] = 0;
                fputs("\b \b", stdout);
            }
        } else if (c == 0x04 && msg.n == 0) {   /* Ctrl-D on empty line */
            eof = true;
            break;
        } else if (c == '\t' || c >= 0x20) {
            sb_put_c(&msg, (char)c);
            fputc(c, stdout);
        }
        fflush(stdout);
    }
    tcsetattr(0, TCSANOW, &orig_tio);
    if (eof) { free(msg.p); return NULL; }
    return finish_message(&msg);
}

/* piped input: one line = one message (markers stripped if present) */
static char *read_message_pipe(void) {
    static char *line;
    static size_t cap;
    strbuf msg = {0};
    bool in_paste = false;
    for (;;) {
        ssize_t len = getline(&line, &cap, stdin);
        if (len < 0) { free(msg.p); return NULL; }
        for (const char *p = line; *p;) {
            if (strncmp(p, "\x1b[200~", 6) == 0) { in_paste = true; p += 6; }
            else if (strncmp(p, "\x1b[201~", 6) == 0) { in_paste = false; p += 6; }
            else { sb_put_c(&msg, *p); p++; }
        }
        if (!in_paste) break;
    }
    return finish_message(&msg);
}

static char *read_message(bool tty) {
    return tty ? read_message_tty() : read_message_pipe();
}

/* feed template text to the model; returns false on context overflow */
static bool feed(model *m, const char *text, bool add_bos, int *pos) {
    int n;
    int *toks = tokenizer_encode(&m->tok, text, add_bos, &n);
    bool ok = *pos + n + 16 < m->cfg.seq_len;
    if (ok) prefill(m, toks, n, pos);
    free(toks);
    return ok;
}

/* extract "..." between <tool_call> and </tool_call>; NULL if absent */
static char *find_tool_call(const char *s) {
    const char *a = strstr(s, "<tool_call>");
    if (!a) return NULL;
    a += strlen("<tool_call>");
    const char *b = strstr(a, "</tool_call>");
    if (!b) return NULL;
    char *out = malloc(b - a + 1);
    memcpy(out, a, b - a);
    out[b - a] = 0;
    return out;
}

/* generate one assistant turn; returns malloc'd tool-call json or NULL when
 * the turn ended normally */
static char *generate_turn(model *m, sampler *smp, int *pos, float *logits_in) {
    strbuf text = {0};
    float *logits = logits_in;
    char *call = NULL;

    while (*pos < m->cfg.seq_len) {
        int next = sample(smp, logits, m->cfg.vocab_size);
        if (tokenizer_is_eog(&m->tok, next)) break;
        const char *piece = tokenizer_decode(&m->tok, -1, next);
        sb_put(&text, piece);

        /* hide raw tool-call json from the transcript */
        if (!strstr(text.p, "<tool_call>")) {
            fputs(piece, stdout);
            fflush(stdout);
        }
        if ((call = find_tool_call(text.p))) break;

        logits = model_forward(m, &next, 1, *pos);
        (*pos)++;
    }
    free(text.p);
    return call;
}

int chat_main(model *m, const char *searxng_url, const char *system_prompt,
              sampler *smp) {
    int kind = chat_detect_template(m);

    static char default_sys[2048];
    if (!system_prompt) {
        time_t now = time(NULL);
        struct tm tm;
        localtime_r(&now, &tm);
        snprintf(default_sys, sizeof(default_sys),
                 "You are a helpful assistant. Current date: %04d-%02d-%02d. "
                 "Your training data is outdated, so for questions about "
                 "events, news, weather, prices or anything recent you must "
                 "call the web_search function yourself instead of answering "
                 "from memory, refusing, or asking the user to search. "
                 "Never say you lack real-time access: call web_search.\n\n"
                 "Tool selection rules:\n"
                 "- If the user's message contains a URL (it starts with "
                 "http:// or https://), you MUST call fetch_url with that exact "
                 "URL. Do NOT use web_search for a URL the user gave you, and "
                 "do NOT answer from memory.\n"
                 "- Use web_search only when there is no URL and you need to "
                 "find pages.\n"
                 "- Never claim that a tool failed, timed out, or had a "
                 "connection issue unless a tool you actually called returned "
                 "an error. Call the tool first; do not imagine its result.\n\n"
                 "Examples:\n"
                 "user: What's the weather in Paris?\n"
                 "assistant: <tool_call>\n"
                 "{\"name\": \"web_search\", \"arguments\": {\"query\": "
                 "\"weather Paris today\"}}\n"
                 "</tool_call>\n"
                 "user: Who won the 2025 Tour de France?\n"
                 "assistant: <tool_call>\n"
                 "{\"name\": \"web_search\", \"arguments\": {\"query\": "
                 "\"2025 Tour de France winner\"}}\n"
                 "</tool_call>\n"
                 "user: Summarize https://example.com/article\n"
                 "assistant: <tool_call>\n"
                 "{\"name\": \"fetch_url\", \"arguments\": {\"url\": "
                 "\"https://example.com/article\"}}\n"
                 "</tool_call>\n"
                 "user: What happened in this article, and when? "
                 "https://example.com/news/story\n"
                 "assistant: <tool_call>\n"
                 "{\"name\": \"fetch_url\", \"arguments\": {\"url\": "
                 "\"https://example.com/news/story\"}}\n"
                 "</tool_call>",
                 tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday);
        system_prompt = default_sys;
    }

    int pos = 0;
    strbuf b = {0};
    fmt_system(&b, kind, system_prompt);
    if (!feed(m, b.p, m->tok.add_bos, &pos)) return 1;

    printf(DIM "chat mode | tools: web_search via %s, fetch_url | /exit to "
           "quit | multi-line paste ok" RESET "\n", searxng_url);

    bool tty = isatty(0);
    if (tty) {
        tcgetattr(0, &orig_tio);
        tio_saved = true;
        atexit(restore_terminal);
        signal(SIGINT, on_sigint);
        fputs(PASTE_BEGIN_ENABLE, stdout);
    }

    char *line = NULL;
    for (;;) {
        printf(BOLD CYAN "\nyou> " RESET);
        fflush(stdout);
        free(line);
        line = read_message(tty);
        if (!line) break;
        if (!line[0]) continue;
        if (!strcmp(line, "/exit") || !strcmp(line, "/quit")) break;

        b.n = 0; b.p[0] = 0;
        fmt_user(&b, kind, line);
        if (!feed(m, b.p, false, &pos)) goto full;

        /* m->logits still holds the logits of the last prefilled token */
        for (int round = 0; ; round++) {
            char *call = generate_turn(m, smp, &pos, m->logits);
            if (!call) break;

            jval *j = json_parse(call);
            const char *name = json_str(json_get(j, "name"), "?");
            jval *args = json_get(j, "arguments");
            const char *query = json_str(json_get(args, "query"), NULL);
            const char *url = json_str(json_get(args, "url"), NULL);
            char *result;
            if (strcmp(name, "web_search") == 0 && query && round < 3) {
                printf(DIM "\n[web_search: %s]" RESET "\n", query);
                fflush(stdout);
                result = tool_web_search(searxng_url, query, 5);
            } else if (strcmp(name, "fetch_url") == 0 && url && round < 3) {
                printf(DIM "\n[fetch_url: %s]" RESET "\n", url);
                fflush(stdout);
                result = tool_fetch_url(url);
            } else {
                result = strdup(round >= 3 ? "error: tool call limit reached, "
                                             "answer with what you have"
                                           : "error: unknown tool or missing query");
            }
            json_free(j);
            free(call);

            b.n = 0; b.p[0] = 0;
            fmt_tool_response(&b, kind, result);
            free(result);
            if (!feed(m, b.p, false, &pos)) goto full;
        }
        printf("\n");
        continue;
full:
        printf("\n[context window is full (%d tokens) — restart with a larger -c]\n",
               m->cfg.seq_len);
        break;
    }
    if (tty) restore_terminal();
    free(line);
    free(b.p);
    return 0;
}
