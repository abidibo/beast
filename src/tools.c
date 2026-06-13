/* tools.c - web_search tool backed by a SearXNG instance's JSON API. */
#include "beast.h"
#include "json.h"

#include <curl/curl.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

typedef struct { char *p; size_t n; } membuf;

static size_t write_cb(const char *data, size_t sz, size_t nm, void *ud) {
    membuf *b = ud;
    size_t add = sz * nm;
    if (b->n + add > 8u << 20) return 0;    /* cap response at 8 MB */
    b->p = realloc(b->p, b->n + add + 1);
    memcpy(b->p + b->n, data, add);
    b->n += add;
    b->p[b->n] = 0;
    return add;
}

/* strbuf + sb_put come from beast.h (chat.c) */

/* append at most `limit` chars, collapsing newlines so one result stays on
 * a few predictable lines in the prompt */
static void sb_put_clipped(strbuf *s, const char *t, size_t limit) {
    size_t len = strlen(t);
    bool clip = len > limit;
    if (clip) {
        while (limit > 0 && (t[limit] & 0xC0) == 0x80) limit--;  /* utf8 edge */
        len = limit;
    }
    char *tmp = malloc(len + 1);
    for (size_t i = 0; i < len; i++) tmp[i] = t[i] == '\n' || t[i] == '\r' ? ' ' : t[i];
    tmp[len] = 0;
    sb_put(s, tmp);
    if (clip) sb_put(s, "…");
    free(tmp);
}

char *tool_web_search(const char *base_url, const char *query, int max_results) {
    static bool curl_ready;
    if (!curl_ready) {
        curl_global_init(CURL_GLOBAL_DEFAULT);
        curl_ready = true;
    }

    CURL *h = curl_easy_init();
    if (!h) return strdup("error: could not initialize http client");

    char *q = curl_easy_escape(h, query, 0);
    size_t ulen = strlen(base_url) + strlen(q) + 64;
    char *url = malloc(ulen);
    snprintf(url, ulen, "%s%ssearch?q=%s&format=json",
             base_url, base_url[strlen(base_url) - 1] == '/' ? "" : "/", q);
    curl_free(q);

    membuf resp = {0};
    char errbuf[CURL_ERROR_SIZE] = "";
    curl_easy_setopt(h, CURLOPT_URL, url);
    curl_easy_setopt(h, CURLOPT_WRITEFUNCTION, write_cb);
    curl_easy_setopt(h, CURLOPT_WRITEDATA, &resp);
    curl_easy_setopt(h, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(h, CURLOPT_TIMEOUT, 20L);
    curl_easy_setopt(h, CURLOPT_ERRORBUFFER, errbuf);
    curl_easy_setopt(h, CURLOPT_USERAGENT, "beast/0.1 (+https://localhost)");
    CURLcode rc = curl_easy_perform(h);
    long http_code = 0;
    curl_easy_getinfo(h, CURLINFO_RESPONSE_CODE, &http_code);
    curl_easy_cleanup(h);
    free(url);

    strbuf out = {0};
    if (rc != CURLE_OK) {
        sb_put(&out, "error: search request failed: ");
        sb_put(&out, errbuf[0] ? errbuf : curl_easy_strerror(rc));
        free(resp.p);
        return out.p;
    }
    if (http_code != 200 || !resp.p) {
        char msg[128];
        snprintf(msg, sizeof(msg),
                 "error: search returned HTTP %ld (is format=json enabled on the "
                 "SearXNG instance?)", http_code);
        free(resp.p);
        return strdup(msg);
    }

    jval *root = json_parse(resp.p);
    free(resp.p);
    if (!root) return strdup("error: could not parse search response");

    /* direct answers, when the instance provides them */
    jval *answers = json_get(root, "answers");
    if (answers && answers->t == J_ARR && answers->n > 0) {
        sb_put(&out, "Answer: ");
        for (int i = 0; i < answers->n && i < 2; i++) {
            jval *a = answers->items[i];
            const char *txt = a->t == J_STR ? a->str : json_str(json_get(a, "answer"), NULL);
            if (txt) { sb_put_clipped(&out, txt, 400); sb_put(&out, "\n"); }
        }
        sb_put(&out, "\n");
    }

    jval *results = json_get(root, "results");
    int n = 0;
    for (int i = 0; results && i < results->n && n < max_results; i++) {
        jval *r = json_at(results, i);
        const char *title = json_str(json_get(r, "title"), NULL);
        const char *rurl = json_str(json_get(r, "url"), "");
        const char *content = json_str(json_get(r, "content"), "");
        if (!title) continue;
        char numbuf[16];
        snprintf(numbuf, sizeof(numbuf), "%d. ", ++n);
        sb_put(&out, numbuf);
        sb_put_clipped(&out, title, 150);
        sb_put(&out, "\n   ");
        sb_put_clipped(&out, rurl, 200);
        if (content[0]) {
            sb_put(&out, "\n   ");
            sb_put_clipped(&out, content, 350);
        }
        sb_put(&out, "\n");
    }
    json_free(root);

    if (!out.p) return strdup("No results found.");
    return out.p;
}

/* ============================================================== fetch_url ==
 * Download a page and extract the main article text. We do not build a DOM:
 * a single tag-aware pass tracks an element stack so whole boilerplate
 * subtrees (nav/footer/aside/script, plus class/id blacklists) are dropped,
 * then per-block link-density filtering removes menus and link lists. If the
 * smart pass yields too little (JS-rendered page, odd markup) we fall back to
 * a plain tag-strip so we degrade to "all text" instead of an empty result. */

#define CONTENT_CAP   8000   /* max chars of extracted text returned */
#define MIN_BLOCK     80     /* keep a text block only if it has >= this many */
#define MAX_LINK_DENS 0.35   /* ...and a link-char ratio at or below this */
#define FALLBACK_MIN  200    /* below this, retry with the dumb stripper */

typedef struct { char *p; size_t n, cap; } buf;

static void bgrow(buf *b, size_t add) {
    if (b->n + add + 1 <= b->cap) return;
    size_t nc = b->cap ? b->cap : 4096;
    while (nc < b->n + add + 1) nc *= 2;
    b->p = realloc(b->p, nc);
    b->cap = nc;
}
static void bputn(buf *b, const char *s, size_t n) {
    bgrow(b, n);
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}
static void bputc(buf *b, char c) { bgrow(b, 1); b->p[b->n++] = c; b->p[b->n] = 0; }

static int cp_to_utf8(unsigned cp, char *o) {
    if (cp == 0 || cp > 0x10FFFF) cp = 0xFFFD;
    if (cp < 0x80) { o[0] = (char)cp; return 1; }
    if (cp < 0x800) { o[0] = 0xC0 | cp >> 6; o[1] = 0x80 | (cp & 0x3F); return 2; }
    if (cp < 0x10000) {
        o[0] = 0xE0 | cp >> 12; o[1] = 0x80 | (cp >> 6 & 0x3F); o[2] = 0x80 | (cp & 0x3F);
        return 3;
    }
    o[0] = 0xF0 | cp >> 18; o[1] = 0x80 | (cp >> 12 & 0x3F);
    o[2] = 0x80 | (cp >> 6 & 0x3F); o[3] = 0x80 | (cp & 0x3F);
    return 4;
}

/* append text node `s`(len n) into `b`, decoding HTML entities; returns the
 * number of non-whitespace bytes appended (used for density stats) */
static size_t put_decoded(buf *b, const char *s, size_t n) {
    static const struct { const char *name; unsigned cp; } named[] = {
        {"amp", '&'}, {"lt", '<'}, {"gt", '>'}, {"quot", '"'}, {"apos", '\''},
        {"nbsp", ' '}, {"mdash", 0x2014}, {"ndash", 0x2013}, {"hellip", 0x2026},
        {"rsquo", 0x2019}, {"lsquo", 0x2018}, {"rdquo", 0x201D}, {"ldquo", 0x201C},
        {"middot", 0x00B7}, {"deg", 0x00B0}, {"euro", 0x20AC}, {"copy", 0x00A9},
        {"reg", 0x00AE}, {"trade", 0x2122}, {"laquo", 0x00AB}, {"raquo", 0x00BB},
        {"bull", 0x2022}, {"sect", 0x00A7}, {"pound", 0x00A3}, {"times", 0x00D7},
        /* Latin-1 accented letters (named-entity codepoint == Latin-1 byte) */
        {"agrave", 0xE0}, {"aacute", 0xE1}, {"acirc", 0xE2}, {"atilde", 0xE3},
        {"auml", 0xE4}, {"aring", 0xE5}, {"aelig", 0xE6}, {"ccedil", 0xE7},
        {"egrave", 0xE8}, {"eacute", 0xE9}, {"ecirc", 0xEA}, {"euml", 0xEB},
        {"igrave", 0xEC}, {"iacute", 0xED}, {"icirc", 0xEE}, {"iuml", 0xEF},
        {"ntilde", 0xF1}, {"ograve", 0xF2}, {"oacute", 0xF3}, {"ocirc", 0xF4},
        {"otilde", 0xF5}, {"ouml", 0xF6}, {"oslash", 0xF8}, {"ugrave", 0xF9},
        {"uacute", 0xFA}, {"ucirc", 0xFB}, {"uuml", 0xFC}, {"yacute", 0xFD},
        {"yuml", 0xFF}, {"szlig", 0xDF},
        {"Agrave", 0xC0}, {"Aacute", 0xC1}, {"Acirc", 0xC2}, {"Auml", 0xC4},
        {"Ccedil", 0xC7}, {"Egrave", 0xC8}, {"Eacute", 0xC9}, {"Ecirc", 0xCA},
        {"Igrave", 0xCC}, {"Iacute", 0xCD}, {"Ntilde", 0xD1}, {"Ograve", 0xD2},
        {"Oacute", 0xD3}, {"Ouml", 0xD6}, {"Ugrave", 0xD9}, {"Uacute", 0xDA},
        {"Uuml", 0xDC},
    };
    size_t nonspace = 0;
    for (size_t i = 0; i < n; ) {
        if (s[i] == '&') {
            size_t j = i + 1, lim = i + 12 < n ? i + 12 : n;
            while (j < lim && s[j] != ';') j++;
            if (j < n && s[j] == ';') {
                char ch[8]; int chl = 0; unsigned cp = 0; bool ok = false;
                if (s[i + 1] == '#') {
                    size_t k = i + 2; int base = 10;
                    if (k < j && (s[k] == 'x' || s[k] == 'X')) { base = 16; k++; }
                    if (k < j) { cp = (unsigned)strtoul(s + k, NULL, base); ok = cp != 0; }
                } else {
                    size_t len = j - i - 1;
                    for (size_t e = 0; e < sizeof(named) / sizeof(*named); e++)
                        if (strlen(named[e].name) == len &&
                            !strncmp(named[e].name, s + i + 1, len)) {
                            cp = named[e].cp; ok = true; break;
                        }
                }
                if (ok) {
                    chl = cp_to_utf8(cp, ch);
                    bputn(b, ch, (size_t)chl);
                    if (!(chl == 1 && (ch[0] == ' '))) nonspace++;
                    i = j + 1;
                    continue;
                }
            }
        }
        bputc(b, s[i]);
        if (!isspace((unsigned char)s[i])) nonspace++;
        i++;
    }
    return nonspace;
}

/* read tag name (lowercased) starting just after '<' (or "</"); advances *pp
 * past the name; returns name length */
static int tag_name(const char **pp, const char *end, char *out, int cap) {
    const char *p = *pp;
    int n = 0;
    while (p < end && (isalnum((unsigned char)*p)) && n < cap - 1)
        out[n++] = (char)tolower((unsigned char)*p), p++;
    out[n] = 0;
    *pp = p;
    return n;
}

static bool name_in(const char *name, const char *const *list) {
    for (int i = 0; list[i]; i++) if (!strcmp(name, list[i])) return true;
    return false;
}

/* case-insensitive substring search */
static const char *ci_str(const char *hay, const char *needle) {
    size_t nl = strlen(needle);
    for (; *hay; hay++)
        if (strncasecmp(hay, needle, nl) == 0) return hay;
    return NULL;
}

/* does the attribute text of one tag (everything after the name up to '>')
 * carry a class/id value matching a boilerplate keyword? */
static bool attrs_boilerplate(const char *attrs, const char *attrs_end) {
    static const char *kw[] = {
        "nav", "menu", "sidebar", "footer", "masthead", "comment", "share",
        "social", "promo", "banner", "cookie", "consent", "popup", "modal",
        "newsletter", "subscribe", "related", "recommend", "breadcrumb",
        "pagination", "advert", "widget", "toolbar", "skip-link", "skiplink", 0
    };
    char tmp[512];
    size_t len = (size_t)(attrs_end - attrs);
    if (len >= sizeof(tmp)) len = sizeof(tmp) - 1;
    for (size_t i = 0; i < len; i++) tmp[i] = (char)tolower((unsigned char)attrs[i]);
    tmp[len] = 0;
    /* only trust class= / id= values, not arbitrary attributes */
    const char *spots[2] = { strstr(tmp, "class="), strstr(tmp, "id=") };
    for (int s = 0; s < 2; s++) {
        const char *v = spots[s];
        if (!v) continue;
        v += s == 0 ? 6 : 3;
        while (*v == '"' || *v == '\'' || *v == ' ') v++;
        const char *ve = v;
        while (*ve && *ve != '"' && *ve != '\'' && *ve != '>') ve++;
        for (int k = 0; kw[k]; k++) {
            const char *m = strstr(v, kw[k]);
            if (m && m < ve) return true;
        }
    }
    return false;
}

static void normalize_ws(const char *in, size_t n, buf *out) {
    bool sp = false, started = false;
    for (size_t i = 0; i < n; i++) {
        if (isspace((unsigned char)in[i])) { sp = true; continue; }
        if (sp && started) bputc(out, ' ');
        sp = false; started = true;
        bputc(out, in[i]);
    }
}

/* running extraction state: the accumulated output plus the block in progress
 * along with its density counters */
typedef struct {
    buf out, block;
    size_t block_chars, block_link;
    bool block_head;
} extr;

/* commit the current block to the output if it looks like real content */
static void flush_block(extr *e) {
    if (e->block.n) {
        buf norm = {0};
        normalize_ws(e->block.p, e->block.n, &norm);
        if (norm.n) {
            double ld = e->block_chars
                      ? (double)e->block_link / (double)e->block_chars : 1.0;
            bool keep = (e->block_chars >= MIN_BLOCK && ld <= MAX_LINK_DENS) ||
                        (e->block_head && e->block_chars >= 3 && ld <= 0.6);
            if (keep && e->out.n < CONTENT_CAP) {
                bputn(&e->out, norm.p, norm.n);
                bputc(&e->out, '\n');
            }
        }
        free(norm.p);
    }
    e->block.n = 0; if (e->block.p) e->block.p[0] = 0;
    e->block_chars = e->block_link = 0;
    e->block_head = false;
}

/* the smart pass; returns malloc'd text (caller frees), may be empty */
static char *html_extract(const char *html) {
    const char *p = html, *end = html + strlen(html);
    bool has_landmark = ci_str(html, "<article") || ci_str(html, "<main");

    static const char *void_tags[] = { "br", "hr", "img", "input", "meta",
        "link", "area", "base", "col", "embed", "source", "track", "wbr", 0 };
    static const char *boiler_tags[] = { "head", "nav", "footer", "aside",
        "form", "noscript", "svg", "button", "select", "iframe", "template",
        "dialog", "menu", "label", "fieldset", 0 };
    static const char *block_tags[] = { "p", "div", "section", "article",
        "main", "ul", "ol", "li", "table", "tr", "td", "blockquote", "pre",
        "figure", "figcaption", "h1", "h2", "h3", "h4", "h5", "h6", "br",
        "hr", "header", 0 };
    static const char *head_tags[] = { "h1", "h2", "h3", "h4", "h5", "h6", 0 };

    struct { char name[16]; bool boiler, content; } stk[128];
    int sp = 0;
    int a_depth = 0;

    extr e = {0};

    #define SKIP_NOW   (sp > 0 && stk[sp - 1].boiler)
    #define IN_CONTENT (!has_landmark || (sp > 0 && stk[sp - 1].content))

    while (p < end) {
        if (*p != '<') {
            const char *t = p;
            while (p < end && *p != '<') p++;
            if (!SKIP_NOW && IN_CONTENT) {
                size_t ns = put_decoded(&e.block, t, (size_t)(p - t));
                e.block_chars += ns;
                if (a_depth > 0) e.block_link += ns;
            }
            continue;
        }
        /* comment / doctype / processing instruction */
        if (!strncmp(p, "<!--", 4)) {
            const char *e = strstr(p + 4, "-->");
            p = e ? e + 3 : end;
            continue;
        }
        if (p + 1 < end && (p[1] == '!' || p[1] == '?')) {
            while (p < end && *p != '>') p++;
            if (p < end) p++;
            continue;
        }
        bool closing = p + 1 < end && p[1] == '/';
        const char *q = p + (closing ? 2 : 1);
        char name[16];
        int nl = tag_name(&q, end, name, sizeof(name));
        if (!nl) { p++; continue; }       /* stray '<' */
        const char *attrs = q;
        while (q < end && *q != '>') q++; /* end of tag */
        bool self_close = q > attrs && q[-1] == '/';
        const char *next = q < end ? q + 1 : end;

        /* script/style: skip raw content up to the matching close */
        if (!closing && (!strcmp(name, "script") || !strcmp(name, "style"))) {
            char close[20];
            snprintf(close, sizeof(close), "</%s", name);
            const char *e = ci_str(next, close);
            p = e ? e : end;
            if (p < end) { while (p < end && *p != '>') p++; if (p < end) p++; }
            continue;
        }

        bool is_block = name_in(name, block_tags);
        bool is_void  = name_in(name, void_tags);

        if (!strcmp(name, "a")) { if (closing) { if (a_depth) a_depth--; } else if (!self_close) a_depth++; }

        if (is_block) flush_block(&e);

        if (closing) {
            /* pop the stack to the matching open (tolerate unclosed tags) */
            for (int i = sp - 1; i >= 0; i--)
                if (!strcmp(stk[i].name, name)) { sp = i; break; }
        } else if (!is_void && !self_close) {
            bool par_b = sp > 0 && stk[sp - 1].boiler;
            bool par_c = sp > 0 && stk[sp - 1].content;
            bool self_b = name_in(name, boiler_tags) || attrs_boilerplate(attrs, q);
            bool self_c = !strcmp(name, "article") || !strcmp(name, "main");
            if (sp < (int)(sizeof(stk) / sizeof(*stk))) {
                snprintf(stk[sp].name, sizeof(stk[sp].name), "%s", name);
                /* a content landmark wins over a boilerplate-looking wrapper:
                 * page shells often carry nav/menu classes that would
                 * otherwise poison the whole article subtree */
                stk[sp].boiler = self_c ? false : (par_b || self_b);
                stk[sp].content = par_c || self_c;
                sp++;
            }
            if (name_in(name, head_tags)) e.block_head = true;
        }
        p = next;
    }
    flush_block(&e);

    free(e.block.p);
    if (!e.out.p) return strdup("");
    return e.out.p;

    #undef SKIP_NOW
    #undef IN_CONTENT
}

/* dumb fallback: strip every tag (and script/style/comment bodies), decode
 * entities, collapse whitespace */
static char *html_strip(const char *html) {
    const char *p = html, *end = html + strlen(html);
    buf raw = {0};
    while (p < end) {
        if (*p != '<') {
            const char *t = p;
            while (p < end && *p != '<') p++;
            put_decoded(&raw, t, (size_t)(p - t));
            continue;
        }
        if (!strncmp(p, "<!--", 4)) {
            const char *e = strstr(p + 4, "-->"); p = e ? e + 3 : end; continue;
        }
        char name[16]; const char *q = p + (p[1] == '/' ? 2 : 1);
        tag_name(&q, end, name, sizeof(name));
        if (!strcmp(name, "script") || !strcmp(name, "style")) {
            char close[20]; snprintf(close, sizeof(close), "</%s", name);
            const char *e = ci_str(q, close); p = e ? e : end;
        } else {
            bputc(&raw, ' ');
        }
        while (p < end && *p != '>') p++;
        if (p < end) p++;
    }
    buf out = {0};
    normalize_ws(raw.p ? raw.p : "", raw.n, &out);
    free(raw.p);
    if (!out.p) return strdup("");
    return out.p;
}

/* grab <title>…</title> text, decoded; NULL if absent */
static char *page_title(const char *html) {
    const char *a = ci_str(html, "<title");
    if (!a) return NULL;
    a = strchr(a, '>');
    if (!a) return NULL;
    a++;
    const char *b = ci_str(a, "</title>");
    if (!b) return NULL;
    buf t = {0};
    put_decoded(&t, a, (size_t)(b - a));
    buf n = {0};
    normalize_ws(t.p ? t.p : "", t.n, &n);
    free(t.p);
    return n.p;
}

char *tool_fetch_url(const char *url) {
    if (!url || !url[0]) return strdup("error: missing url");

    static bool curl_ready;
    if (!curl_ready) { curl_global_init(CURL_GLOBAL_DEFAULT); curl_ready = true; }

    /* small models often emit URLs with stray spaces ("anthropic. com/ news");
     * real URLs never contain literal whitespace, so strip it all */
    char clean[2048];
    size_t cn = 0;
    for (const char *s = url; *s && cn < sizeof(clean) - 1; s++)
        if (!isspace((unsigned char)*s)) clean[cn++] = *s;
    clean[cn] = 0;
    if (!clean[0]) return strdup("error: missing url");

    char full[2064];
    if (strncmp(clean, "http://", 7) && strncmp(clean, "https://", 8))
        snprintf(full, sizeof(full), "https://%s", clean);
    else
        snprintf(full, sizeof(full), "%s", clean);

    CURL *h = curl_easy_init();
    if (!h) return strdup("error: could not initialize http client");

    membuf resp = {0};
    char errbuf[CURL_ERROR_SIZE] = "";
    curl_easy_setopt(h, CURLOPT_URL, full);
    curl_easy_setopt(h, CURLOPT_WRITEFUNCTION, write_cb);
    curl_easy_setopt(h, CURLOPT_WRITEDATA, &resp);
    curl_easy_setopt(h, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(h, CURLOPT_MAXREDIRS, 5L);
    curl_easy_setopt(h, CURLOPT_TIMEOUT, 25L);
    curl_easy_setopt(h, CURLOPT_ERRORBUFFER, errbuf);
    curl_easy_setopt(h, CURLOPT_USERAGENT,
                     "Mozilla/5.0 (compatible; beast/0.1; +https://localhost)");
    curl_easy_setopt(h, CURLOPT_ACCEPT_ENCODING, "");  /* enable gzip/deflate */
    CURLcode rc = curl_easy_perform(h);
    long code = 0;
    curl_easy_getinfo(h, CURLINFO_RESPONSE_CODE, &code);
    curl_easy_cleanup(h);

    if (rc != CURLE_OK) {
        strbuf e = {0};
        sb_put(&e, "error: fetch failed: ");
        sb_put(&e, errbuf[0] ? errbuf : curl_easy_strerror(rc));
        free(resp.p);
        return e.p;
    }
    if (code != 200 || !resp.p) {
        char msg[128];
        snprintf(msg, sizeof(msg), "error: fetch returned HTTP %ld", code);
        free(resp.p);
        return strdup(msg);
    }

    char *text = html_extract(resp.p);
    if (!text || strlen(text) < FALLBACK_MIN) {
        free(text);
        text = html_strip(resp.p);
    }
    char *title = page_title(resp.p);
    free(resp.p);

    strbuf out = {0};
    sb_put(&out, "URL: ");
    sb_put(&out, full);
    sb_put(&out, "\n");
    if (title && title[0]) { sb_put(&out, "Title: "); sb_put(&out, title); sb_put(&out, "\n"); }
    sb_put(&out, "\n");
    free(title);

    bool truncated = strlen(text) > CONTENT_CAP;
    sb_put_clipped(&out, text, CONTENT_CAP);
    if (truncated) sb_put(&out, "\n[content truncated]");
    free(text);

    if (out.n <= strlen(full) + 16) {   /* nothing useful extracted */
        free(out.p);
        return strdup("error: no readable text found (the page may be empty or "
                      "rendered with JavaScript, which is not supported)");
    }
    return out.p;
}
