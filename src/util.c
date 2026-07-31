#include "tiner/util.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void tn_rng_seed(TnRng *r, uint64_t seed) {
    uint64_t s = seed ? seed : 0xDEADBEEFCAFEBABEULL;
    r->s[0] = splitmix64(&s);
    r->s[1] = splitmix64(&s);
}

uint64_t tn_rng_u64(TnRng *r) {
    uint64_t s1 = r->s[0], s0 = r->s[1];
    r->s[0] = s0;
    s1 ^= s1 << 23;
    r->s[1] = s1 ^ s0 ^ (s1 >> 18) ^ (s0 >> 5);
    return r->s[1] + s0;
}

float tn_rng_f01(TnRng *r) {
    /* 24 bits de mantissa */
    return (float)(tn_rng_u64(r) >> 40) / (float)(1u << 24);
}

float tn_rng_normal(TnRng *r) {
    float u1 = tn_rng_f01(r), u2 = tn_rng_f01(r);
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

void *tn_xmalloc(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) { fprintf(stderr, "tiner: malloc(%zu) falhou\n", bytes); exit(1); }
    return p;
}

void *tn_xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz ? sz : 1);
    if (!p) { fprintf(stderr, "tiner: calloc falhou\n"); exit(1); }
    return p;
}

char *tn_read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)tn_xmalloc((size_t)sz + 1);
    size_t rd = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[rd] = '\0';
    if (out_len) *out_len = rd;
    return buf;
}

int tn_write_i32(FILE *f, int32_t v) { return fwrite(&v, sizeof v, 1, f) == 1; }
int tn_read_i32 (FILE *f, int32_t *v) { return fread(v, sizeof *v, 1, f) == 1; }
int tn_write_f32_arr(FILE *f, const float *a, int n) {
    return (int)fwrite(a, sizeof(float), (size_t)n, f) == n;
}
int tn_read_f32_arr(FILE *f, float *a, int n) {
    return (int)fread(a, sizeof(float), (size_t)n, f) == n;
}
