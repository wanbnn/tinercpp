#include "tiner/tokenizer.h"
#include "tiner/util.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* ---- mapa aberto u64 -> int (contagem de pares / rank de merge) ---- */
typedef struct { uint64_t *keys; int *vals; int cap, used; } U64Map;
#define U64_EMPTY 0xFFFFFFFFFFFFFFFFULL

static void map_init(U64Map *m, int cap_pow2) {
    m->cap = cap_pow2; m->used = 0;
    m->keys = (uint64_t *)tn_xmalloc(sizeof(uint64_t) * cap_pow2);
    m->vals = (int *)tn_xmalloc(sizeof(int) * cap_pow2);
    for (int i = 0; i < cap_pow2; ++i) m->keys[i] = U64_EMPTY;
}
static void map_free(U64Map *m) { free(m->keys); free(m->vals); m->keys = NULL; m->vals = NULL; }

static void map_grow(U64Map *m);
/* addcount: soma delta à chave (cria se necessário) */
static void map_add(U64Map *m, uint64_t key, int delta) {
    if ((m->used + 1) * 4 >= m->cap * 3) map_grow(m);
    uint64_t h = key * 0x9E3779B97F4A7C15ULL;
    int mask = m->cap - 1, i = (int)(h >> 40) & mask;
    while (m->keys[i] != U64_EMPTY && m->keys[i] != key) i = (i + 1) & mask;
    if (m->keys[i] == U64_EMPTY) { m->keys[i] = key; m->vals[i] = 0; m->used++; }
    m->vals[i] += delta;
}
/* set: define o valor da chave (cria se necessário) */
static void map_set(U64Map *m, uint64_t key, int val) {
    if ((m->used + 1) * 4 >= m->cap * 3) map_grow(m);
    uint64_t h = key * 0x9E3779B97F4A7C15ULL;
    int mask = m->cap - 1, i = (int)(h >> 40) & mask;
    while (m->keys[i] != U64_EMPTY && m->keys[i] != key) i = (i + 1) & mask;
    if (m->keys[i] == U64_EMPTY) { m->keys[i] = key; m->used++; }
    m->vals[i] = val;
}
static int map_get(const U64Map *m, uint64_t key) {
    uint64_t h = key * 0x9E3779B97F4A7C15ULL;
    int mask = m->cap - 1, i = (int)(h >> 40) & mask;
    while (m->keys[i] != U64_EMPTY) {
        if (m->keys[i] == key) return m->vals[i];
        i = (i + 1) & mask;
    }
    return -1;
}
static void map_grow(U64Map *m) {
    U64Map n; map_init(&n, m->cap * 2);
    for (int i = 0; i < m->cap; ++i)
        if (m->keys[i] != U64_EMPTY) map_add(&n, m->keys[i], m->vals[i]);
    map_free(m); *m = n;
}

/* ------------------------------ tokenizer ------------------------------ */
struct TnTokenizer {
    int n_merges, cap;
    int *a, *b;                 /* regra de merge i: (a[i], b[i]) -> base+i  */
    U64Map rank;                /* (a<<32|b) -> i                            */
    unsigned char **piece;      /* expansão em bytes por id                  */
    int *piece_len;
    int vocab;
    int pieces_built;
    int n_special;              /* nº de ids especiais (4=antigo, 7=chat)    */
    int base;                   /* 256 + n_special: 1º id de merge           */
};

static void build_pieces(TnTokenizer *t) {
    int V = t->vocab;
    t->piece = (unsigned char **)tn_xcalloc(V, sizeof(unsigned char *));
    t->piece_len = (int *)tn_xcalloc(V, sizeof(int));
    for (int i = 0; i < 256; ++i) {
        t->piece[i] = (unsigned char *)tn_xmalloc(1);
        t->piece[i][0] = (unsigned char)i; t->piece_len[i] = 1;
    }
    for (int i = 256; i < t->base; ++i) { /* especiais: decodificam p/ vazio */
        t->piece[i] = (unsigned char *)tn_xmalloc(1); t->piece_len[i] = 0;
    }
    for (int i = 0; i < t->n_merges; ++i) {
        int id = t->base + i, ca = t->a[i], cb = t->b[i];
        int la = t->piece_len[ca], lb = t->piece_len[cb];
        t->piece[id] = (unsigned char *)tn_xmalloc(la + lb > 0 ? la + lb : 1);
        memcpy(t->piece[id], t->piece[ca], la);
        memcpy(t->piece[id] + la, t->piece[cb], lb);
        t->piece_len[id] = la + lb;
    }
    t->pieces_built = 1;
}

static void build_rank(TnTokenizer *t) {
    int cap = 1024; while (cap < t->n_merges * 2 + 16) cap <<= 1;
    map_init(&t->rank, cap);
    for (int i = 0; i < t->n_merges; ++i)
        map_add(&t->rank, ((uint64_t)t->a[i] << 32) | (uint32_t)t->b[i], i);
}

TnTokenizer *tn_tok_create(void) {
    TnTokenizer *t = (TnTokenizer *)tn_xcalloc(1, sizeof *t);
    t->n_special = TN_N_SPECIAL;          /* novos tokenizadores: 7 especiais  */
    t->base = 256 + t->n_special;         /* 263                               */
    t->vocab = t->base;
    map_init(&t->rank, 16);
    return t;
}

void tn_tok_free(TnTokenizer *t) {
    if (!t) return;
    free(t->a); free(t->b);
    map_free(&t->rank);
    if (t->piece) { for (int i = 0; i < t->vocab; ++i) free(t->piece[i]); free(t->piece); }
    free(t->piece_len);
    free(t);
}

int tn_tok_vocab_size(const TnTokenizer *t) { return t->vocab; }
int tn_tok_n_special(const TnTokenizer *t) { return t->n_special; }

#define TN_TOK_TRAIN_CAP_DEFAULT (4 * 1024 * 1024)  /* limita custo do treino do BPE */

#define PAIR(x,y) (((uint64_t)(uint32_t)(x) << 32) | (uint32_t)(y))

/* max-heap de (contagem, par) p/ o treino BPE incremental (invalidação preguiçosa) */
typedef struct { int cnt; uint64_t pair; } CEnt;
typedef struct { CEnt *a; int n, cap; } CHeap;
static void cheap_push(CHeap *h, int cnt, uint64_t pair) {
    if (h->n == h->cap) { h->cap = h->cap ? h->cap * 2 : 1024; h->a = (CEnt *)realloc(h->a, sizeof(CEnt) * h->cap); }
    int i = h->n++; h->a[i].cnt = cnt; h->a[i].pair = pair;
    while (i > 0) { int p = (i-1)/2; if (h->a[p].cnt >= h->a[i].cnt) break; CEnt x = h->a[p]; h->a[p] = h->a[i]; h->a[i] = x; i = p; }
}
static CEnt cheap_pop(CHeap *h) {
    CEnt top = h->a[0]; h->a[0] = h->a[--h->n];
    int i = 0; for (;;) { int l=2*i+1, r=2*i+2, m=i;
        if (l<h->n && h->a[l].cnt>h->a[m].cnt) m=l; if (r<h->n && h->a[r].cnt>h->a[m].cnt) m=r;
        if (m==i) break; CEnt x=h->a[m]; h->a[m]=h->a[i]; h->a[i]=x; i=m; }
    return top;
}
/* par -> lista de posições (índice esquerdo de cada ocorrência) */
typedef struct { int *p; int len, cap; } PList;
typedef struct { U64Map idx; PList *pl; int n, cap; } PMap;
static void pmap_init(PMap *pm) { map_init(&pm->idx, 1 << 16); pm->pl = NULL; pm->n = 0; pm->cap = 0; }
static void pmap_add(PMap *pm, uint64_t pair, int pos) {
    int i = map_get(&pm->idx, pair);
    if (i <= 0) {
        if (pm->n == pm->cap) { pm->cap = pm->cap ? pm->cap * 2 : 4096; pm->pl = (PList *)realloc(pm->pl, sizeof(PList) * pm->cap); }
        i = ++pm->n; pm->pl[i-1].p = NULL; pm->pl[i-1].len = 0; pm->pl[i-1].cap = 0;
        map_set(&pm->idx, pair, i);
    }
    PList *L = &pm->pl[i-1];
    if (L->len == L->cap) { L->cap = L->cap ? L->cap * 2 : 8; L->p = (int *)realloc(L->p, sizeof(int) * L->cap); }
    L->p[L->len++] = pos;
}
static PList *pmap_get(PMap *pm, uint64_t pair) { int i = map_get(&pm->idx, pair); return i > 0 ? &pm->pl[i-1] : NULL; }
static void pmap_free(PMap *pm) { for (int i = 0; i < pm->n; ++i) free(pm->pl[i].p); free(pm->pl); map_free(&pm->idx); }

void tn_tok_train(TnTokenizer *t, const char *text, size_t len, int target_vocab) {
    /* cap configurável: TN_TOK_CAP_MB (em MB) treina o BPE em mais texto ->
     * vocab mais representativo do corpus (melhor aproveitado). */
    size_t cap = TN_TOK_TRAIN_CAP_DEFAULT;
    const char *env = getenv("TN_TOK_CAP_MB");
    if (env) { long mb = atol(env); if (mb > 0) cap = (size_t)mb * 1024 * 1024; }
    if (len > cap) len = cap;
    int target_merges = target_vocab - t->base;
    if (target_merges < 0) target_merges = 0;

    t->cap = target_merges + 1;
    t->a = (int *)tn_xmalloc(sizeof(int) * t->cap);
    t->b = (int *)tn_xmalloc(sizeof(int) * t->cap);
    t->n_merges = 0;

    /* ----- BPE incremental: lista ligada + contagem + max-heap + listas de
     * posição por par. O(corpus), não O(merges×corpus). Funde sempre o par mais
     * frequente, atualizando só os vizinhos afetados a cada merge. ----- */
    int N = (int)len;
    if (N < 2) { t->vocab = t->base; map_free(&t->rank); build_rank(t); build_pieces(t); return; }
    int *sym = (int *)tn_xmalloc(sizeof(int) * N);
    int *prv = (int *)tn_xmalloc(sizeof(int) * N);
    int *nxt = (int *)tn_xmalloc(sizeof(int) * N);
    char *al = (char *)tn_xmalloc(N);
    for (int i = 0; i < N; ++i) { sym[i] = (unsigned char)text[i]; prv[i] = i - 1; nxt[i] = i + 1; al[i] = 1; }
    nxt[N - 1] = -1;

    U64Map cnt; map_init(&cnt, 1 << 16);    /* par -> contagem atual */
    PMap pm; pmap_init(&pm);                /* par -> lista de posições (índice esq.) */
    CHeap heap = {0, 0, 0};                 /* max-heap (contagem, par), invalidação preguiçosa */
    for (int i = 0; i + 1 < N; ++i) { uint64_t k = PAIR(sym[i], sym[i+1]); map_add(&cnt, k, 1); pmap_add(&pm, k, i); }
    for (int i = 0; i < cnt.cap; ++i) if (cnt.keys[i] != U64_EMPTY) cheap_push(&heap, cnt.vals[i], cnt.keys[i]);

    for (int step = 0; step < target_merges; ++step) {
        int bcnt = -1; uint64_t bpair = 0;          /* melhor par válido */
        while (heap.n) { CEnt e = cheap_pop(&heap); if (map_get(&cnt, e.pair) == e.cnt) { bcnt = e.cnt; bpair = e.pair; break; } }
        if (bcnt < 2) break;
        int ca = (int)(bpair >> 32), cb = (int)(bpair & 0xFFFFFFFFu);
        int new_id = t->base + t->n_merges;
        t->a[t->n_merges] = ca; t->b[t->n_merges] = cb; t->n_merges++;

        /* índice (não ponteiro!) da lista: pmap_add abaixo pode realloc pm.pl */
        int pli = map_get(&pm.idx, bpair);
        int Llen = (pli > 0) ? pm.pl[pli-1].len : 0;
        for (int q = 0; q < Llen; ++q) {
            int i = pm.pl[pli-1].p[q];   /* reacessa pm.pl (pode ter movido) */
            if (!al[i]) continue;
            int j = nxt[i];
            if (j == -1 || !al[j] || sym[i] != ca || sym[j] != cb) continue;   /* obsoleto */
            int lft = prv[i], rgt = nxt[j];
            if (lft != -1) { uint64_t k = PAIR(sym[lft], ca); map_add(&cnt, k, -1); cheap_push(&heap, map_get(&cnt, k), k); }
            if (rgt != -1) { uint64_t k = PAIR(cb, sym[rgt]); map_add(&cnt, k, -1); cheap_push(&heap, map_get(&cnt, k), k); }
            sym[i] = new_id; nxt[i] = rgt; if (rgt != -1) prv[rgt] = i; al[j] = 0;
            if (lft != -1) { uint64_t k = PAIR(sym[lft], new_id); map_add(&cnt, k, 1); pmap_add(&pm, k, lft); cheap_push(&heap, map_get(&cnt, k), k); }
            if (rgt != -1) { uint64_t k = PAIR(new_id, sym[rgt]); map_add(&cnt, k, 1); pmap_add(&pm, k, i);   cheap_push(&heap, map_get(&cnt, k), k); }
        }
        map_set(&cnt, bpair, 0);   /* par consumido */
    }
    free(heap.a); free(sym); free(prv); free(nxt); free(al);
    map_free(&cnt); pmap_free(&pm);

    t->vocab = t->base + t->n_merges;
    map_free(&t->rank);
    build_rank(t);
    build_pieces(t);
}

/* min-heap de uint64 (chave = (rank<<32)|pos): topo = menor rank, depois menor pos */
typedef struct { uint64_t *a; int n, cap; } Heap;
static void heap_push(Heap *h, uint64_t v) {
    if (h->n == h->cap) { h->cap = h->cap ? h->cap * 2 : 64; h->a = (uint64_t *)realloc(h->a, sizeof(uint64_t) * h->cap); }
    int i = h->n++; h->a[i] = v;
    while (i > 0) { int p = (i - 1) / 2; if (h->a[p] <= h->a[i]) break; uint64_t x = h->a[p]; h->a[p] = h->a[i]; h->a[i] = x; i = p; }
}
static uint64_t heap_pop(Heap *h) {
    uint64_t top = h->a[0]; h->a[0] = h->a[--h->n];
    int i = 0; for (;;) { int l = 2*i+1, r = 2*i+2, m = i;
        if (l < h->n && h->a[l] < h->a[m]) m = l;
        if (r < h->n && h->a[r] < h->a[m]) m = r;
        if (m == i) break; uint64_t x = h->a[m]; h->a[m] = h->a[i]; h->a[i] = x; i = m; }
    return top;
}

/* BPE de um segmento -> escreve ids em out. Lista ligada + heap de ranks:
 * funde sempre o par de menor rank (leftmost no empate), em O(len·log len).
 * Resultado idêntico ao greedy-por-rank ingênuo (mesma tokenização). */
static int encode_segment(const TnTokenizer *t, const unsigned char *s, int len,
                          int *out, int max_out, int *nout) {
    if (len == 0) return 1;
    if (len == 1) { if (*nout >= max_out) return 0; out[(*nout)++] = s[0]; return 1; }
    int *sym = (int *)tn_xmalloc(sizeof(int) * len);
    int *nxt = (int *)tn_xmalloc(sizeof(int) * len);
    int *prv = (int *)tn_xmalloc(sizeof(int) * len);
    char *alive = (char *)tn_xmalloc(len);
    for (int i = 0; i < len; ++i) { sym[i] = s[i]; prv[i] = i - 1; nxt[i] = i + 1; alive[i] = 1; }
    nxt[len - 1] = -1;
    Heap h = {0, 0, 0};
    for (int i = 0; i + 1 < len; ++i) { int r = map_get(&t->rank, PAIR(sym[i], sym[i+1])); if (r >= 0) heap_push(&h, PAIR(r, i)); }
    while (h.n) {
        uint64_t v = heap_pop(&h); int rank = (int)(v >> 32), i = (int)(v & 0xFFFFFFFFu);
        if (!alive[i] || nxt[i] == -1) continue;
        int j = nxt[i];
        if (map_get(&t->rank, PAIR(sym[i], sym[j])) != rank) continue;   /* entrada obsoleta */
        sym[i] = t->base + rank;
        int k = nxt[j]; nxt[i] = k; if (k != -1) prv[k] = i; alive[j] = 0;
        int p = prv[i];
        if (p != -1) { int rr = map_get(&t->rank, PAIR(sym[p], sym[i])); if (rr >= 0) heap_push(&h, PAIR(rr, p)); }
        if (k != -1) { int rr = map_get(&t->rank, PAIR(sym[i], sym[k])); if (rr >= 0) heap_push(&h, PAIR(rr, i)); }
    }
    int ret = 1;
    for (int i = 0; i != -1; i = nxt[i]) { if (*nout >= max_out) { ret = 0; break; } out[(*nout)++] = sym[i]; }
    free(h.a); free(sym); free(nxt); free(prv); free(alive);
    return ret;
}

/* marcadores literais reconhecidos como ids especiais atômicos (só em
 * tokenizadores v2, n_special>=7). Mantêm os turnos do chat fora do BPE. */
static const struct { const char *s; int id; } TN_SPECIALS[] = {
    { "<|system|>", TN_SYS }, { "<|user|>", TN_USR },
    { "<|assistant|>", TN_ASST }, { "<|eot|>", TN_EOT },
};
#define TN_N_MARKERS ((int)(sizeof(TN_SPECIALS) / sizeof(TN_SPECIALS[0])))

/* codifica texto puro (sem marcadores), segmentando por '\n' p/ o BPE ser rápido */
static int encode_plain(const TnTokenizer *t, const char *text, size_t len,
                        int *out, int max_out, int *n) {
    size_t start = 0;
    for (size_t i = 0; i <= len; ++i) {
        if (i == len || text[i] == '\n') {
            if (!encode_segment(t, (const unsigned char *)text + start, (int)(i - start),
                                out, max_out, n)) return 0;
            if (i < len) { if (*n < max_out) out[(*n)++] = '\n'; else return 0; }
            start = i + 1;
        }
    }
    return 1;
}

int tn_tok_encode(const TnTokenizer *t, const char *text, size_t len,
                  int *out, int max_out, int add_bos, int add_eos) {
    int n = 0;
    if (add_bos && n < max_out) out[n++] = TN_BOS;
    /* reconhece marcadores de chat se o tokenizador tem ids especiais além dos 4
     * legados; cada marcador só é emitido se seu id existe NESTE tokenizador
     * (id < base) — assim um tokenizador de 7 especiais ignora <|system|>. */
    int has_chat = (t->n_special > TN_N_SPECIAL_V1);
    size_t i = 0, seg = 0;
    while (i < len) {
        int id = -1; size_t mlen = 0;
        if (has_chat && text[i] == '<') {
            for (int k = 0; k < TN_N_MARKERS; ++k) {
                size_t sl = strlen(TN_SPECIALS[k].s);
                if (i + sl <= len && memcmp(text + i, TN_SPECIALS[k].s, sl) == 0) {
                    if (TN_SPECIALS[k].id < t->base) { id = TN_SPECIALS[k].id; mlen = sl; }
                    break;
                }
            }
        }
        if (id >= 0) {                          /* fecha o texto puro e emite o id */
            if (!encode_plain(t, text + seg, i - seg, out, max_out, &n)) return n;
            if (n < max_out) out[n++] = id; else return n;
            i += mlen; seg = i;
        } else i++;
    }
    if (!encode_plain(t, text + seg, len - seg, out, max_out, &n)) return n;
    if (add_eos && n < max_out) out[n++] = TN_EOS;
    return n;
}

int tn_tok_decode(const TnTokenizer *t, const int *ids, int n,
                  char *out, int max_out) {
    int w = 0;
    for (int i = 0; i < n; ++i) {
        int id = ids[i];
        if (id < 0 || id >= t->vocab) continue;
        for (int j = 0; j < t->piece_len[id]; ++j) {
            if (w >= max_out - 1) { out[w] = '\0'; return w; }
            out[w++] = (char)t->piece[id][j];
        }
    }
    out[w] = '\0';
    return w;
}

#define TOK_MAGIC   0x544B4E31 /* "TKN1" — 4 especiais, base 260 (legado)    */
#define TOK_MAGIC_V2 0x544B4E32 /* "TKN2" — n_special explícito (chat tokens) */

int tn_tok_save(const TnTokenizer *t, const char *path) {
    FILE *f = fopen(path, "wb"); if (!f) return 0;
    /* v2: grava o nº de especiais (auto-descritivo). Tokenizadores legados de
     * 4 especiais ainda são salvos em v2 — a base é reconstruída a partir dele. */
    int ok = tn_write_i32(f, TOK_MAGIC_V2) && tn_write_i32(f, t->n_special)
             && tn_write_i32(f, t->n_merges);
    for (int i = 0; ok && i < t->n_merges; ++i)
        ok = tn_write_i32(f, t->a[i]) && tn_write_i32(f, t->b[i]);
    fclose(f); return ok;
}

TnTokenizer *tn_tok_load(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    int32_t magic = 0, nm = 0, nspec = TN_N_SPECIAL_V1;
    if (!tn_read_i32(f, &magic)) { fclose(f); return NULL; }
    if (magic == TOK_MAGIC_V2) {              /* novo: n_special explícito      */
        if (!tn_read_i32(f, &nspec) || !tn_read_i32(f, &nm)) { fclose(f); return NULL; }
    } else if (magic == TOK_MAGIC) {          /* legado: 4 especiais, base 260  */
        nspec = TN_N_SPECIAL_V1;
        if (!tn_read_i32(f, &nm)) { fclose(f); return NULL; }
    } else { fclose(f); return NULL; }
    TnTokenizer *t = tn_tok_create();
    t->n_special = nspec; t->base = 256 + nspec;   /* sobrescreve o default      */
    t->n_merges = nm; t->cap = nm + 1;
    t->a = (int *)tn_xmalloc(sizeof(int) * t->cap);
    t->b = (int *)tn_xmalloc(sizeof(int) * t->cap);
    int ok = 1;
    for (int i = 0; i < nm && ok; ++i) {
        int32_t x, y; ok = tn_read_i32(f, &x) && tn_read_i32(f, &y);
        t->a[i] = x; t->b[i] = y;
    }
    fclose(f);
    if (!ok) { tn_tok_free(t); return NULL; }
    t->vocab = t->base + t->n_merges;
    map_free(&t->rank); build_rank(t); build_pieces(t);
    return t;
}
