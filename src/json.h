/* json.h - minimal JSON DOM parser (json.c) */
#ifndef BEAST_JSON_H
#define BEAST_JSON_H

#include <stdbool.h>

typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } jtype;

typedef struct jval {
    jtype t;
    bool b;
    double num;
    char *str;            /* J_STR */
    int n;                /* J_ARR/J_OBJ element count */
    struct jval **items;  /* J_ARR/J_OBJ values */
    char **keys;          /* J_OBJ keys */
} jval;

jval *json_parse(const char *s);      /* NULL on malformed input */
void  json_free(jval *v);

/* lookups; all tolerate NULL inputs */
jval       *json_get(const jval *obj, const char *key);
jval       *json_at(const jval *arr, int i);
const char *json_str(const jval *v, const char *def);

#endif
