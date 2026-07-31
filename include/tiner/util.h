/* util.h — RNG, alocação e IO binário */
#ifndef TINER_UTIL_H
#define TINER_UTIL_H

#include <stdint.h>
#include <stdio.h>
#include <stddef.h>

/* PRNG xorshift128+ determinístico (sem depender de rand()) */
typedef struct { uint64_t s[2]; } TnRng;

void     tn_rng_seed(TnRng *r, uint64_t seed);
uint64_t tn_rng_u64 (TnRng *r);
float    tn_rng_f01 (TnRng *r);          /* uniforme [0,1) */
float    tn_rng_normal(TnRng *r);        /* normal(0,1) Box-Muller */

void *tn_xmalloc(size_t bytes);          /* malloc com checagem      */
void *tn_xcalloc(size_t n, size_t sz);   /* calloc com checagem      */

/* Lê arquivo inteiro para um buffer terminado em '\0'. Retorna NULL em erro. */
char *tn_read_file(const char *path, size_t *out_len);

/* IO binário pequeno e portável (little-endian assumido). */
int tn_write_i32(FILE *f, int32_t v);
int tn_read_i32 (FILE *f, int32_t *v);
int tn_write_f32_arr(FILE *f, const float *a, int n);
int tn_read_f32_arr (FILE *f, float *a, int n);

#endif /* TINER_UTIL_H */
