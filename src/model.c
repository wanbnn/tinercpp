#include "tiner/model.h"
#include "tiner/backend.h"
#include "tiner/util.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define GELU_K 0.7978845608028654f   /* sqrt(2/pi) */

typedef struct {
    TnTensor *ln1_g, *ln1_b, *Wqkv, *bqkv, *Wo, *bo;
    TnTensor *ln2_g, *ln2_b, *W1, *b1, *W2, *b2, *W3;   /* W3 = gate do SwiGLU */
    /* caches do forward (dimensionados a max_seq) */
    float *xn1, *rstd1;     /* ln1: normalizado e 1/std            */
    float *qkv;             /* T*W  (q,k,v concatenados, GQA)       */
    float *lse;             /* nq*T (logsumexp; atenção flash O(T)) */
    float *attn;            /* T*C  (saída concatenada das cabeças)*/
    float *res1;            /* T*C  (entrada do ln2 = x + atenção) */
    float *xn2, *rstd2;
    float *fc1;             /* T*F  (gate pré-ativação)            */
    float *up;              /* T*F  (projeção 'up' do SwiGLU)      */
    float *gelu;            /* T*F  (h = swish(gate)*up)           */
} Layer;

struct TnModel {
    TnConfig cfg;
    TnTensor *T; int nT;
    TnTensor *tok_emb, *lnf_g, *lnf_b;   /* sem pos_emb: posição via RoPE */
    Layer *layers;

    float **stream;         /* (L+1) buffers T*C: fluxo residual   */
    float *xf, *xf_xn, *xf_rstd;   /* saída do ln final            */
    float *logits;          /* T*V                                 */

    /* scratch reutilizável (forward + backward) */
    float *nbuf, *ytmp, *fc2tmp;        /* T*C / T*C / T*C         */
    float *dxf, *d_stream, *d_res1, *dC, *dC2, *d_qkv, *d_attn;
    float *d_gelu, *d_fc1, *d_up;
    int curT;
};

/* ----------------------------- helpers ----------------------------- */
static TnTensor *mk(TnModel *m, int *idx, const char *name, int n,
                    TnRng *rng, float scale) {
    TnTensor *t = &m->T[(*idx)++];
    t->n = n;
    t->p = (float *)tn_xcalloc(n, sizeof(float));
    t->g = (float *)tn_xcalloc(n, sizeof(float));
    t->q8 = NULL; t->qscale = NULL; t->qN = 0; t->qK = 0;   /* não-quantizado */
    strncpy(t->name, name, TN_NAME_LEN - 1);
    if (rng && scale > 0)
        for (int i = 0; i < n; ++i) t->p[i] = tn_rng_normal(rng) * scale;
    return t;
}

/* RMSNorm: y = (x / sqrt(mean(x^2)+eps)) * g   (sem média subtraída, sem bias).
 * Mantém a assinatura da antiga layernorm; 'b' é ignorado. xn guarda x*rstd. */
static void layernorm_fwd(const float *x, const float *g, const float *b,
                          float *xn, float *rstd, float *out, int T, int C) {
    (void)b;
    for (int t = 0; t < T; ++t) {
        const float *xr = x + (size_t)t * C;
        float ss = 0; for (int c = 0; c < C; ++c) ss += xr[c] * xr[c];
        float rs = 1.0f / sqrtf(ss / C + TN_EPS);
        rstd[t] = rs;
        float *xnr = xn + (size_t)t * C, *or_ = out + (size_t)t * C;
        for (int c = 0; c < C; ++c) { float nv = xr[c] * rs; xnr[c] = nv; or_[c] = nv * g[c]; }
    }
}

/* RMSNorm backward. xn = x*rstd (cacheado). dx_j = rs*dxn_j - (rs/C)*xn_j*Σ(dxn_i*xn_i),
 * com dxn_i = dout_i*g_i. 'db' é ignorado. */
static void layernorm_bwd(const float *dout, const float *g, const float *xn,
                          const float *rstd, float *dg, float *db, float *dx,
                          int add, int T, int C) {
    (void)db;
    for (int t = 0; t < T; ++t) {
        const float *dor = dout + (size_t)t * C, *xnr = xn + (size_t)t * C;
        float *dxr = dx + (size_t)t * C;
        float D = 0;
        for (int c = 0; c < C; ++c) { float dxn = dor[c] * g[c]; D += dxn * xnr[c]; dg[c] += dor[c] * xnr[c]; }
        float rs = rstd[t];
        float coef = rs / C * D;
        for (int c = 0; c < C; ++c) {
            float dxn = dor[c] * g[c];
            float v = rs * dxn - coef * xnr[c];
            if (add) dxr[c] += v; else dxr[c] = v;
        }
    }
}

/* Layout de qkv com GQA: largura W = C + 2*kvdim, kvdim = nkv*hd, hd = C/nq.
 *   Q: [0, C)            (nq cabeças de hd)
 *   K: [C, C+kvdim)      (nkv cabeças de hd)
 *   V: [C+kvdim, W)      (nkv cabeças de hd)
 */
static void rotate_pair(float *v, int hd, int p, int inverse) {
    for (int i = 0; i < hd / 2; ++i) {
        float theta = powf(10000.0f, -2.0f * i / hd);
        float ang = p * theta; if (inverse) ang = -ang;
        float cs = cosf(ang), sn = sinf(ang);
        float a = v[2 * i], b = v[2 * i + 1];
        v[2 * i] = a * cs - b * sn; v[2 * i + 1] = a * sn + b * cs;
    }
}
/* RoPE em Q (nq cabeças) e K (nkv cabeças). pos0 = posição absoluta da linha 0. */
static void rope_apply(float *qkv, int T, int C, int nq, int nkv, int pos0, int inverse) {
    int hd = C / nq, kvdim = nkv * hd, W = C + 2 * kvdim;
    for (int t = 0; t < T; ++t) {
        int p = pos0 + t; float *row = qkv + (size_t)t * W;
        for (int h = 0; h < nq; ++h)  rotate_pair(row + h * hd, hd, p, inverse);
        for (int hk = 0; hk < nkv; ++hk) rotate_pair(row + C + hk * hd, hd, p, inverse);
    }
}

/* Flash-style: softmax ONLINE. Não materializa a matriz T×T; guarda só o
 * logsumexp por (cabeça, query) em lse[nq*T]. Memória O(T) em vez de O(T²),
 * o que destrava contexto longo. Mesma matemática (resultado idêntico). */
static void attention_fwd(const float *qkv, float *lse, float *attn,
                          int T, int C, int nq, int nkv) {
    int hd = C / nq, kvdim = nkv * hd, W = C + 2 * kvdim, G = nq / nkv;
    float scale = 1.0f / sqrtf((float)hd);
    for (int h = 0; h < nq; ++h) {
        int hk = h / G;
        for (int t = 0; t < T; ++t) {
            const float *qrow = qkv + (size_t)t * W + h * hd;
            float *orow = attn + (size_t)t * C + h * hd;
            for (int d = 0; d < hd; ++d) orow[d] = 0.0f;
            float m = -1e30f, l = 0.0f;
            for (int s = 0; s <= t; ++s) {
                const float *krow = qkv + (size_t)s * W + C + hk * hd;
                float dot = 0; for (int d = 0; d < hd; ++d) dot += qrow[d] * krow[d];
                float sc = dot * scale;
                float mnew = sc > m ? sc : m;
                float corr = expf(m - mnew);          /* re-escala o acumulado */
                float p = expf(sc - mnew);
                l = l * corr + p;
                const float *vrow = qkv + (size_t)s * W + C + kvdim + hk * hd;
                for (int d = 0; d < hd; ++d) orow[d] = orow[d] * corr + p * vrow[d];
                m = mnew;
            }
            float inv = 1.0f / l;
            for (int d = 0; d < hd; ++d) orow[d] *= inv;
            lse[(size_t)h * T + t] = m + logf(l);      /* logsumexp p/ o backward */
        }
    }
}

/* Flash backward: recomputa os scores (sem a matriz T×T). out = saída da
 * atenção; D_t = <dout_t, out_t>; p_ts = exp(score_ts - lse_t). */
static void attention_bwd(const float *qkv, const float *lse, const float *out,
                          const float *d_attn, float *d_qkv, int T, int C, int nq, int nkv) {
    int hd = C / nq, kvdim = nkv * hd, W = C + 2 * kvdim, G = nq / nkv;
    float scale = 1.0f / sqrtf((float)hd);
    memset(d_qkv, 0, sizeof(float) * (size_t)T * W);
    for (int h = 0; h < nq; ++h) {
        int hk = h / G;
        for (int t = 0; t < T; ++t) {
            const float *dorow = d_attn + (size_t)t * C + h * hd;
            const float *orow  = out    + (size_t)t * C + h * hd;
            float D = 0; for (int d = 0; d < hd; ++d) D += dorow[d] * orow[d];
            float L = lse[(size_t)h * T + t];
            const float *qrow = qkv + (size_t)t * W + h * hd;
            float *dqrow = d_qkv + (size_t)t * W + h * hd;
            for (int s = 0; s <= t; ++s) {
                const float *krow = qkv + (size_t)s * W + C + hk * hd;
                const float *vrow = qkv + (size_t)s * W + C + kvdim + hk * hd;
                float *dkrow = d_qkv + (size_t)s * W + C + hk * hd;
                float *dvrow = d_qkv + (size_t)s * W + C + kvdim + hk * hd;
                float dot = 0; for (int d = 0; d < hd; ++d) dot += qrow[d] * krow[d];
                float p = expf(dot * scale - L);       /* peso de atenção recomputado */
                float dp = 0; for (int d = 0; d < hd; ++d) dp += dorow[d] * vrow[d];
                float ds = p * (dp - D) * scale;
                for (int d = 0; d < hd; ++d) {
                    dvrow[d] += p * dorow[d];
                    dqrow[d] += ds * krow[d];
                    dkrow[d] += ds * qrow[d];
                }
            }
        }
    }
}

/* dW[K,N] += A[T,K]^T @ B[T,N] (via backend) ; db[N] += sum_t B (redução leve) */
static void linear_bwd_weights(const float *A, const float *B, float *dW, float *db,
                               int T, int K, int N) {
    tn_gemm_atb(K, N, T, A, B, dW);
    if (db)
        for (int t = 0; t < T; ++t) {
            const float *Br = B + (size_t)t * N;
            for (int j = 0; j < N; ++j) db[j] += Br[j];
        }
}
/* dA[T,K] (sobrescreve) = B[T,N] @ W[K,N]^T  (via backend, transB=1) */
static void linear_bwd_input(const float *B, const float *W, float *dA,
                             int T, int K, int N) {
    tn_gemm(T, K, N, B, W, dA, 1);
}

/* --------------------------- ciclo de vida --------------------------- */
TnModel *tn_model_create(TnConfig cfg, uint64_t seed) {
    TnModel *m = (TnModel *)tn_xcalloc(1, sizeof *m);
    m->cfg = cfg;
    int C = cfg.d_model, F = cfg.d_ff, V = cfg.vocab, L = cfg.n_layers, S = cfg.max_seq;
    int H = cfg.n_heads;
    int hd = C / H, kvdim = cfg.n_kv_heads * hd, W = C + 2 * kvdim;  /* GQA: largura do qkv */

    m->nT = 3 + 13 * L;   /* globais: tok_emb,lnf_g,lnf_b ; +13/camada (W3 do SwiGLU) */
    m->T = (TnTensor *)tn_xcalloc(m->nT, sizeof(TnTensor));
    m->layers = (Layer *)tn_xcalloc(L, sizeof(Layer));

    TnRng rng; tn_rng_seed(&rng, seed);
    int idx = 0;
    m->tok_emb = mk(m, &idx, "tok_emb", V * C, &rng, 0.02f);
    for (int l = 0; l < L; ++l) {
        Layer *ly = &m->layers[l];
        ly->ln1_g = mk(m, &idx, "ln1_g", C, NULL, 0);
        ly->ln1_b = mk(m, &idx, "ln1_b", C, NULL, 0);
        ly->Wqkv  = mk(m, &idx, "Wqkv", C * W, &rng, 0.02f);
        ly->bqkv  = mk(m, &idx, "bqkv", W, NULL, 0);
        ly->Wo    = mk(m, &idx, "Wo", C * C, &rng, 0.02f);
        ly->bo    = mk(m, &idx, "bo", C, NULL, 0);
        ly->ln2_g = mk(m, &idx, "ln2_g", C, NULL, 0);
        ly->ln2_b = mk(m, &idx, "ln2_b", C, NULL, 0);
        ly->W1    = mk(m, &idx, "W1", C * F, &rng, 0.02f);
        ly->b1    = mk(m, &idx, "b1", F, NULL, 0);
        ly->W2    = mk(m, &idx, "W2", F * C, &rng, 0.02f);
        ly->b2    = mk(m, &idx, "b2", C, NULL, 0);
        ly->W3    = mk(m, &idx, "W3", C * F, &rng, 0.02f);
        for (int i = 0; i < C; ++i) ly->ln1_g->p[i] = ly->ln2_g->p[i] = 1.0f;
        /* caches */
        ly->xn1  = (float *)tn_xmalloc(sizeof(float) * (size_t)S * C);
        ly->rstd1= (float *)tn_xmalloc(sizeof(float) * S);
        ly->qkv  = (float *)tn_xmalloc(sizeof(float) * (size_t)S * W);
        ly->lse  = (float *)tn_xmalloc(sizeof(float) * (size_t)H * S);   /* O(T): flash */
        ly->attn = (float *)tn_xmalloc(sizeof(float) * (size_t)S * C);
        ly->res1 = (float *)tn_xmalloc(sizeof(float) * (size_t)S * C);
        ly->xn2  = (float *)tn_xmalloc(sizeof(float) * (size_t)S * C);
        ly->rstd2= (float *)tn_xmalloc(sizeof(float) * S);
        ly->fc1  = (float *)tn_xmalloc(sizeof(float) * (size_t)S * F);
        ly->up   = (float *)tn_xmalloc(sizeof(float) * (size_t)S * F);
        ly->gelu = (float *)tn_xmalloc(sizeof(float) * (size_t)S * F);
    }
    m->lnf_g = mk(m, &idx, "lnf_g", C, NULL, 0);
    m->lnf_b = mk(m, &idx, "lnf_b", C, NULL, 0);
    for (int i = 0; i < C; ++i) m->lnf_g->p[i] = 1.0f;

    m->stream = (float **)tn_xcalloc(L + 1, sizeof(float *));
    for (int l = 0; l <= L; ++l) m->stream[l] = (float *)tn_xmalloc(sizeof(float) * (size_t)S * C);
    m->xf      = (float *)tn_xmalloc(sizeof(float) * (size_t)S * C);
    m->xf_xn   = (float *)tn_xmalloc(sizeof(float) * (size_t)S * C);
    m->xf_rstd = (float *)tn_xmalloc(sizeof(float) * S);
    m->logits  = (float *)tn_xmalloc(sizeof(float) * (size_t)S * V);

    m->nbuf   = (float *)tn_xmalloc(sizeof(float) * (size_t)S * C);
    m->ytmp   = (float *)tn_xmalloc(sizeof(float) * (size_t)S * C);
    m->fc2tmp = (float *)tn_xmalloc(sizeof(float) * (size_t)S * C);
    m->dxf      = (float *)tn_xmalloc(sizeof(float) * (size_t)S * C);
    m->d_stream = (float *)tn_xmalloc(sizeof(float) * (size_t)S * C);
    m->d_res1   = (float *)tn_xmalloc(sizeof(float) * (size_t)S * C);
    m->dC       = (float *)tn_xmalloc(sizeof(float) * (size_t)S * C);
    m->dC2      = (float *)tn_xmalloc(sizeof(float) * (size_t)S * C);
    m->d_qkv    = (float *)tn_xmalloc(sizeof(float) * (size_t)S * W);
    m->d_attn   = (float *)tn_xmalloc(sizeof(float) * (size_t)S * C);
    m->d_gelu   = (float *)tn_xmalloc(sizeof(float) * (size_t)S * F);
    m->d_fc1    = (float *)tn_xmalloc(sizeof(float) * (size_t)S * F);
    m->d_up     = (float *)tn_xmalloc(sizeof(float) * (size_t)S * F);
    return m;
}

/* libera SÓ o scratch de CPU + gradientes de host; idempotente (NULL-safe).
 * Mantém os pesos T[i].p e as estruturas (T, layers, m). */
void tn_model_free_scratch(TnModel *m) {
    if (!m) return;
    int L = m->cfg.n_layers;
    if (m->layers) for (int l = 0; l < L; ++l) {
        Layer *ly = &m->layers[l];
        free(ly->xn1);  ly->xn1  = NULL; free(ly->rstd1); ly->rstd1 = NULL;
        free(ly->qkv);  ly->qkv  = NULL; free(ly->lse);   ly->lse   = NULL;
        free(ly->attn); ly->attn = NULL; free(ly->res1);  ly->res1  = NULL;
        free(ly->xn2);  ly->xn2  = NULL; free(ly->rstd2); ly->rstd2 = NULL;
        free(ly->fc1);  ly->fc1  = NULL; free(ly->up);    ly->up    = NULL;
        free(ly->gelu); ly->gelu = NULL;
    }
    if (m->stream) { for (int l = 0; l <= L; ++l) free(m->stream[l]); free(m->stream); m->stream = NULL; }
    free(m->xf);       m->xf       = NULL; free(m->xf_xn);   m->xf_xn   = NULL;
    free(m->xf_rstd);  m->xf_rstd  = NULL; free(m->logits);  m->logits  = NULL;
    free(m->nbuf);     m->nbuf     = NULL; free(m->ytmp);    m->ytmp    = NULL;
    free(m->fc2tmp);   m->fc2tmp   = NULL;
    free(m->dxf);      m->dxf      = NULL; free(m->d_stream);m->d_stream= NULL;
    free(m->d_res1);   m->d_res1   = NULL; free(m->dC);      m->dC      = NULL;
    free(m->dC2);      m->dC2      = NULL; free(m->d_qkv);   m->d_qkv   = NULL;
    free(m->d_attn);   m->d_attn   = NULL; free(m->d_gelu);  m->d_gelu  = NULL;
    free(m->d_fc1);    m->d_fc1    = NULL; free(m->d_up);    m->d_up    = NULL;
    for (int i = 0; i < m->nT; ++i) { free(m->T[i].g); m->T[i].g = NULL; }  /* grads de host */
}

/* pesos de host: liberar (NULL-safe) / rematerializar (no-op se já existem).
 * Só a cópia fp32 de host; no treino on-device os pesos vivem na VRAM. */
void tn_model_free_weights(TnModel *m) {
    if (!m) return;
    for (int i = 0; i < m->nT; ++i) { free(m->T[i].p); m->T[i].p = NULL; }
}
void tn_model_alloc_weights(TnModel *m) {
    if (!m) return;
    for (int i = 0; i < m->nT; ++i)
        if (!m->T[i].p) m->T[i].p = (float *)tn_xcalloc(m->T[i].n, sizeof(float));
}

void tn_model_free(TnModel *m) {
    if (!m) return;
    tn_model_free_scratch(m);   /* scratch + grads de host (NULL-safe) */
    for (int i = 0; i < m->nT; ++i) { free(m->T[i].p); free(m->T[i].q8); free(m->T[i].qscale); }
    free(m->T);
    free(m->layers);
    free(m);
}

TnConfig tn_model_config(const TnModel *m) { return m->cfg; }
int  tn_model_tensors(TnModel *m, TnTensor **out) { *out = m->T; return m->nT; }
long tn_model_num_params(const TnModel *m) {
    long s = 0; for (int i = 0; i < m->nT; ++i) s += m->T[i].n; return s;
}
void tn_model_zero_grad(TnModel *m) {
    for (int i = 0; i < m->nT; ++i) memset(m->T[i].g, 0, sizeof(float) * m->T[i].n);
}

/* ------------------------------ forward ------------------------------ */
const float *tn_model_forward(TnModel *m, const int *tokens, int T) {
    TnConfig c = m->cfg;
    int C = c.d_model, F = c.d_ff, V = c.vocab, L = c.n_layers, H = c.n_heads;
    int KV = c.n_kv_heads, W = C + 2 * KV * (C / H);   /* GQA: largura do qkv */
    m->curT = T;

    float *x = m->stream[0];
    for (int t = 0; t < T; ++t) {
        const float *te = m->tok_emb->p + (size_t)tokens[t] * C;   /* sem pos_emb (RoPE) */
        for (int ci = 0; ci < C; ++ci) x[(size_t)t * C + ci] = te[ci];
    }

    for (int l = 0; l < L; ++l) {
        Layer *ly = &m->layers[l];
        float *in = m->stream[l];
        /* ln1 -> nbuf (normed) */
        layernorm_fwd(in, ly->ln1_g->p, ly->ln1_b->p, ly->xn1, ly->rstd1, m->nbuf, T, C);
        tn_gemm_bias(T, W, C, m->nbuf, ly->Wqkv->p, ly->bqkv->p, ly->qkv, 0);
        rope_apply(ly->qkv, T, C, H, KV, 0, 0);   /* RoPE em Q,K (posição absoluta = t) */
        attention_fwd(ly->qkv, ly->lse, ly->attn, T, C, H, KV);
        tn_gemm_bias(T, C, C, ly->attn, ly->Wo->p, ly->bo->p, m->ytmp, 0);
        for (int i = 0; i < T * C; ++i) ly->res1[i] = in[i] + m->ytmp[i];
        /* ln2 -> nbuf */
        layernorm_fwd(ly->res1, ly->ln2_g->p, ly->ln2_b->p, ly->xn2, ly->rstd2, m->nbuf, T, C);
        /* SwiGLU: h = swish(normed@W1+b1) * (normed@W3) ; out = h@W2+b2 */
        tn_gemm_bias(T, F, C, m->nbuf, ly->W1->p, ly->b1->p, ly->fc1, 0);  /* gate */
        tn_gemm_bias(T, F, C, m->nbuf, ly->W3->p, NULL,      ly->up,  0);  /* up   */
        for (int i = 0; i < T * F; ++i) {
            float gt = ly->fc1[i], s = 1.0f / (1.0f + expf(-gt));
            ly->gelu[i] = (gt * s) * ly->up[i];
        }
        tn_gemm_bias(T, C, F, ly->gelu, ly->W2->p, ly->b2->p, m->fc2tmp, 0);
        float *out = m->stream[l + 1];
        for (int i = 0; i < T * C; ++i) out[i] = ly->res1[i] + m->fc2tmp[i];
    }

    layernorm_fwd(m->stream[L], m->lnf_g->p, m->lnf_b->p, m->xf_xn, m->xf_rstd, m->xf, T, C);
    tn_gemm(T, V, C, m->xf, m->tok_emb->p, m->logits, 1);   /* pesos atados */
    return m->logits;
}

float tn_cross_entropy(const float *logits, const int *targets,
                       int T, int V, float *dlogits) {
    double loss = 0; int nval = 0;
    for (int t = 0; t < T; ++t) {
        float *dl = dlogits + (size_t)t * V;
        int tgt = targets[t];
        if (tgt < 0) { for (int v = 0; v < V; ++v) dl[v] = 0; continue; }
        const float *lr = logits + (size_t)t * V;
        float mx = lr[0]; for (int v = 1; v < V; ++v) if (lr[v] > mx) mx = lr[v];
        float sum = 0; for (int v = 0; v < V; ++v) sum += expf(lr[v] - mx);
        float lse = mx + logf(sum);
        loss += lse - lr[tgt];
        for (int v = 0; v < V; ++v) dl[v] = expf(lr[v] - mx) / sum;
        dl[tgt] -= 1.0f;
        nval++;
    }
    if (nval == 0) nval = 1;
    float inv = 1.0f / nval;
    for (int i = 0; i < T * V; ++i) dlogits[i] *= inv;
    return (float)(loss / nval);
}

/* ------------------------------ backward ----------------------------- */
void tn_model_backward(TnModel *m, const int *tokens, int T, const float *dlogits) {
    TnConfig c = m->cfg;
    int C = c.d_model, F = c.d_ff, V = c.vocab, L = c.n_layers, H = c.n_heads;
    int KV = c.n_kv_heads, W = C + 2 * KV * (C / H);

    /* logits = xf @ tok_emb^T  (pesos atados)
     *   dxf  = dlogits @ tok_emb        (T,C)  [sobrescreve]
     *   demb += dlogits^T @ xf          (V,C)  [acumula em tok_emb->g] */
    tn_gemm(T, C, V, dlogits, m->tok_emb->p, m->dxf, 0);
    tn_gemm_atb(V, C, T, dlogits, m->xf, m->tok_emb->g);
    /* ln final */
    layernorm_bwd(m->dxf, m->lnf_g->p, m->xf_xn, m->xf_rstd,
                  m->lnf_g->g, m->lnf_b->g, m->d_stream, 0, T, C);

    for (int l = L - 1; l >= 0; --l) {
        Layer *ly = &m->layers[l];
        float *in = m->stream[l];
        /* resid2: out = res1 + fc2  => d_res1 = d_stream ; d_fc2 = d_stream */
        memcpy(m->d_res1, m->d_stream, sizeof(float) * (size_t)T * C);
        /* SwiGLU backward. out = h @ W2 + b2 ; h = swish(gate)*up */
        linear_bwd_weights(ly->gelu, m->d_stream, ly->W2->g, ly->b2->g, T, F, C);
        linear_bwd_input(m->d_stream, ly->W2->p, m->d_gelu, T, F, C);   /* d_h */
        for (int i = 0; i < T * F; ++i) {
            float gt = ly->fc1[i], s = 1.0f / (1.0f + expf(-gt)), sw = gt * s;
            float dsw = s * (1.0f + gt * (1.0f - s));   /* swish'(gate) */
            float dh = m->d_gelu[i];
            m->d_fc1[i] = (dh * ly->up[i]) * dsw;        /* d_gate */
            m->d_up[i]  = dh * sw;                        /* d_up   */
        }
        /* recompõe normed2 = xn2*g2 (RMSNorm) em nbuf */
        for (int t = 0; t < T; ++t)
            for (int ci = 0; ci < C; ++ci)
                m->nbuf[(size_t)t * C + ci] = ly->xn2[(size_t)t * C + ci] * ly->ln2_g->p[ci];
        linear_bwd_weights(m->nbuf, m->d_fc1, ly->W1->g, ly->b1->g, T, C, F);  /* dW1, db1 */
        linear_bwd_weights(m->nbuf, m->d_up,  ly->W3->g, NULL,      T, C, F);  /* dW3      */
        /* d_normed = d_gate@W1^T + d_up@W3^T */
        linear_bwd_input(m->d_fc1, ly->W1->p, m->dC,  T, C, F);
        linear_bwd_input(m->d_up,  ly->W3->p, m->dC2, T, C, F);
        for (int i = 0; i < T * C; ++i) m->dC[i] += m->dC2[i];
        /* ln2: grad em res1, soma em d_res1 */
        layernorm_bwd(m->dC, ly->ln2_g->p, ly->xn2, ly->rstd2,
                      ly->ln2_g->g, ly->ln2_b->g, m->d_res1, 1, T, C);
        /* resid1: res1 = in + attnproj => d_in = d_res1 ; d_attnproj = d_res1 */
        /* attn proj: y = attn @ Wo + bo */
        linear_bwd_weights(ly->attn, m->d_res1, ly->Wo->g, ly->bo->g, T, C, C);
        linear_bwd_input(m->d_res1, ly->Wo->p, m->d_attn, T, C, C);
        /* atenção -> d_qkv (grad sobre Q,K rotacionados) */
        attention_bwd(ly->qkv, ly->lse, ly->attn, m->d_attn, m->d_qkv, T, C, H, KV);
        rope_apply(m->d_qkv, T, C, H, KV, 0, 1);   /* desfaz a rotação: grad sobre Q,K originais */
        /* qkv = normed1 @ Wqkv + bqkv ; recompõe normed1 em nbuf */
        for (int t = 0; t < T; ++t)
            for (int ci = 0; ci < C; ++ci)
                m->nbuf[(size_t)t * C + ci] = ly->xn1[(size_t)t * C + ci] * ly->ln1_g->p[ci];
        linear_bwd_weights(m->nbuf, m->d_qkv, ly->Wqkv->g, ly->bqkv->g, T, C, W);
        linear_bwd_input(m->d_qkv, ly->Wqkv->p, m->dC, T, C, W);
        /* ln1: grad na entrada da camada -> d_res1 já guarda o skip de resid1 */
        layernorm_bwd(m->dC, ly->ln1_g->p, ly->xn1, ly->rstd1,
                      ly->ln1_g->g, ly->ln1_b->g, m->d_res1, 1, T, C);
        /* d_stream (para a camada de baixo) = grad da entrada desta camada */
        memcpy(m->d_stream, m->d_res1, sizeof(float) * (size_t)T * C);
        (void)in;
    }

    /* embeddings: x[t] = tok_emb[tok[t]]  (sem pos_emb; posição via RoPE) */
    for (int t = 0; t < T; ++t) {
        const float *ds = m->d_stream + (size_t)t * C;
        float *gte = m->tok_emb->g + (size_t)tokens[t] * C;
        for (int ci = 0; ci < C; ++ci) gte[ci] += ds[ci];
    }
}

float tn_model_seq_logprob(TnModel *m, const int *tokens, int T) {
    int V = m->cfg.vocab;
    const float *logits = tn_model_forward(m, tokens, T);
    double lp = 0;
    for (int t = 0; t + 1 < T; ++t) {
        const float *lr = logits + (size_t)t * V;
        int tgt = tokens[t + 1];
        float mx = lr[0]; for (int v = 1; v < V; ++v) if (lr[v] > mx) mx = lr[v];
        float sum = 0; for (int v = 0; v < V; ++v) sum += expf(lr[v] - mx);
        lp += (lr[tgt] - mx) - logf(sum);
    }
    return (float)lp;
}

/* ------------------------------ IO / clone --------------------------- */
#define MODEL_MAGIC 0x544D4F31 /* "TMO1" */

int tn_model_save(const TnModel *m, const char *path) {
    FILE *f = fopen(path, "wb"); if (!f) return 0;
    TnConfig c = m->cfg;
    int ok = tn_write_i32(f, MODEL_MAGIC) &&
             tn_write_i32(f, c.vocab) && tn_write_i32(f, c.d_model) &&
             tn_write_i32(f, c.n_layers) && tn_write_i32(f, c.n_heads) &&
             tn_write_i32(f, c.n_kv_heads) &&
             tn_write_i32(f, c.d_ff) && tn_write_i32(f, c.max_seq);
    for (int i = 0; ok && i < m->nT; ++i) ok = tn_write_f32_arr(f, m->T[i].p, m->T[i].n);
    fclose(f); return ok;
}

TnModel *tn_model_load(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    int32_t magic; TnConfig c;
    if (!tn_read_i32(f, &magic) || magic != MODEL_MAGIC) { fclose(f); return NULL; }
    int32_t v;
    tn_read_i32(f, &v); c.vocab = v;   tn_read_i32(f, &v); c.d_model = v;
    tn_read_i32(f, &v); c.n_layers = v; tn_read_i32(f, &v); c.n_heads = v;
    tn_read_i32(f, &v); c.n_kv_heads = v;
    tn_read_i32(f, &v); c.d_ff = v;    tn_read_i32(f, &v); c.max_seq = v;
    TnModel *m = tn_model_create(c, 1);
    int ok = 1;
    for (int i = 0; ok && i < m->nT; ++i) ok = tn_read_f32_arr(f, m->T[i].p, m->T[i].n);
    fclose(f);
    if (!ok) { tn_model_free(m); return NULL; }
    return m;
}

TnModel *tn_model_clone(const TnModel *m) {
    TnModel *n = tn_model_create(m->cfg, 1);
    for (int i = 0; i < m->nT; ++i) memcpy(n->T[i].p, m->T[i].p, sizeof(float) * m->T[i].n);
    return n;
}

/* ------------------------ inferência com KV-cache ------------------------ */
struct TnKVCache {
    int L, C, F, V, H, KV, S, kvdim, W;
    float **K, **V_;        /* por camada: S*kvdim cada (GQA: K/V compartilhados) */
    /* scratch de uma linha */
    float *x, *normed, *qkv, *attn, *ytmp, *fc1, *up, *gelu, *fc2, *xf, *logits, *score;
};

TnKVCache *tn_kv_create(const TnModel *m) {
    TnConfig c = m->cfg;
    TnKVCache *kv = (TnKVCache *)tn_xcalloc(1, sizeof *kv);
    kv->L = c.n_layers; kv->C = c.d_model; kv->F = c.d_ff;
    kv->V = c.vocab; kv->H = c.n_heads; kv->KV = c.n_kv_heads; kv->S = c.max_seq;
    kv->kvdim = kv->KV * (kv->C / kv->H);
    kv->W = kv->C + 2 * kv->kvdim;
    kv->K  = (float **)tn_xcalloc(kv->L, sizeof(float *));
    kv->V_ = (float **)tn_xcalloc(kv->L, sizeof(float *));
    for (int l = 0; l < kv->L; ++l) {
        kv->K[l]  = (float *)tn_xmalloc(sizeof(float) * (size_t)kv->S * kv->kvdim);
        kv->V_[l] = (float *)tn_xmalloc(sizeof(float) * (size_t)kv->S * kv->kvdim);
    }
    kv->x      = (float *)tn_xmalloc(sizeof(float) * kv->C);
    kv->normed = (float *)tn_xmalloc(sizeof(float) * kv->C);
    kv->qkv    = (float *)tn_xmalloc(sizeof(float) * kv->W);
    kv->attn   = (float *)tn_xmalloc(sizeof(float) * kv->C);
    kv->ytmp   = (float *)tn_xmalloc(sizeof(float) * kv->C);
    kv->fc1    = (float *)tn_xmalloc(sizeof(float) * kv->F);
    kv->up     = (float *)tn_xmalloc(sizeof(float) * kv->F);
    kv->gelu   = (float *)tn_xmalloc(sizeof(float) * kv->F);
    kv->fc2    = (float *)tn_xmalloc(sizeof(float) * kv->C);
    kv->xf     = (float *)tn_xmalloc(sizeof(float) * kv->C);
    kv->logits = (float *)tn_xmalloc(sizeof(float) * kv->V);
    kv->score  = (float *)tn_xmalloc(sizeof(float) * kv->S);
    return kv;
}

void tn_kv_free(TnKVCache *kv) {
    if (!kv) return;
    for (int l = 0; l < kv->L; ++l) { free(kv->K[l]); free(kv->V_[l]); }
    free(kv->K); free(kv->V_);
    free(kv->x); free(kv->normed); free(kv->qkv); free(kv->attn); free(kv->ytmp);
    free(kv->fc1); free(kv->up); free(kv->gelu); free(kv->fc2); free(kv->xf); free(kv->logits);
    free(kv->score); free(kv);
}

void tn_kv_reset(TnKVCache *kv) { (void)kv; /* posições são reescritas por pos */ }

/* layernorm de uma única linha (sem cache) */
static void ln_row(const float *x, const float *g, const float *b, float *out, int C) {
    (void)b;  /* RMSNorm: sem média, sem bias */
    float ss = 0; for (int c = 0; c < C; ++c) ss += x[c] * x[c];
    float rs = 1.0f / sqrtf(ss / C + TN_EPS);
    for (int c = 0; c < C; ++c) out[c] = x[c] * rs * g[c];
}

/* ---------------- quantização INT8 dos pesos (inferência) ----------------
 * Quantiza um peso transB=0 [K,N] (p[k*N+n]) por canal de saída N (escala
 * absmax/127), guardando q8 em layout [N,K] (linha contígua) p/ matvec rápido.
 * Libera o fp32 -> 4x menos memória. Erro ~0,4% (ok p/ inferência). */
static void quantize_w(TnTensor *t, int N, int K) {
    t->qN = N; t->qK = K;
    t->qscale = (float *)tn_xmalloc(sizeof(float) * N);
    t->q8 = (signed char *)tn_xmalloc((size_t)N * K);
    for (int n = 0; n < N; ++n) {
        float mx = 0;
        for (int k = 0; k < K; ++k) { float a = fabsf(t->p[(size_t)k * N + n]); if (a > mx) mx = a; }
        float sc = mx > 0 ? mx / 127.0f : 1.0f; t->qscale[n] = sc;
        for (int k = 0; k < K; ++k)
            t->q8[(size_t)n * K + k] = (signed char)lroundf(t->p[(size_t)k * N + n] / sc);
    }
    free(t->p); t->p = NULL; free(t->g); t->g = NULL;
}
/* matvec int8 (M=1): Cv[n] = bias[n] + qscale[n] * sum_k A[k]*q8[n*K+k] */
static void qmatvec(int N, int K, const float *A, const TnTensor *t, const float *bias, float *Cv) {
    for (int n = 0; n < N; ++n) {
        const signed char *row = t->q8 + (size_t)n * K;
        float acc = 0; for (int k = 0; k < K; ++k) acc += A[k] * (float)row[k];
        Cv[n] = (bias ? bias[n] : 0.0f) + t->qscale[n] * acc;
    }
}
/* peso no decode: int8 se quantizado; senão o backend fp32 (CPU/GPU via dispatcher) */
static void wmatmul(int N, int K, const float *A, TnTensor *t, const float *bias, float *Cv) {
    if (t->q8) qmatvec(N, K, A, t, bias, Cv);
    else       tn_gemm_bias(1, N, K, A, t->p, bias, Cv, 0);
}

/* quantiza os pesos pesados de cada camada (94% dos params); tok_emb fica fp32
 * (dupla função embedding+logits). Após isto o modelo é só p/ inferência. */
void tn_model_quantize_int8(TnModel *m) {
    TnConfig c = m->cfg;
    int C = c.d_model, F = c.d_ff, H = c.n_heads, KV = c.n_kv_heads;
    int W = C + 2 * (KV * (C / H));
    for (int l = 0; l < c.n_layers; ++l) {
        Layer *ly = &m->layers[l];
        quantize_w(ly->Wqkv, W, C); quantize_w(ly->Wo, C, C);
        quantize_w(ly->W1, F, C);   quantize_w(ly->W3, F, C); quantize_w(ly->W2, C, F);
    }
}
/* bytes residentes dos parâmetros (int8 onde quantizado, fp32 no resto).
 * long long: 'long' é 32-bit no Windows e estoura em modelos de ~1B (4 GB). */
long long tn_model_param_bytes(const TnModel *m) {
    long long b = 0;
    for (int i = 0; i < m->nT; ++i) {
        const TnTensor *t = &m->T[i];
        if (t->q8) b += (long long)t->n + (long long)t->qN * 4;
        else if (t->p) b += (long long)t->n * 4;
    }
    return b;
}

const float *tn_model_decode_step(TnModel *m, TnKVCache *kv, int token, int pos) {
    int C = kv->C, F = kv->F, V = kv->V, L = kv->L, H = kv->H, hd = C / H;
    int KV = kv->KV, kvdim = kv->kvdim, W = kv->W, G = H / KV;
    float scale = 1.0f / sqrtf((float)hd);
    float *x = kv->x;

    const float *te = m->tok_emb->p + (size_t)token * C;   /* sem pos_emb (RoPE) */
    for (int c = 0; c < C; ++c) x[c] = te[c];

    for (int l = 0; l < L; ++l) {
        Layer *ly = &m->layers[l];
        ln_row(x, ly->ln1_g->p, ly->ln1_b->p, kv->normed, C);
        wmatmul(W, C, kv->normed, ly->Wqkv, ly->bqkv->p, kv->qkv);
        rope_apply(kv->qkv, 1, C, H, KV, pos, 0);   /* RoPE em Q,K na posição 'pos' */
        /* guarda k,v (kvdim) desta posição no cache (k já rotacionado) */
        memcpy(kv->K[l]  + (size_t)pos * kvdim, kv->qkv + C,         sizeof(float) * kvdim);
        memcpy(kv->V_[l] + (size_t)pos * kvdim, kv->qkv + C + kvdim, sizeof(float) * kvdim);
        /* atenção sobre 0..pos (cada cabeça de query usa sua cabeça KV) */
        for (int h = 0; h < H; ++h) {
            int hk = h / G;
            const float *qh = kv->qkv + h * hd;
            float maxv = -1e30f;
            for (int s = 0; s <= pos; ++s) {
                const float *kh = kv->K[l] + (size_t)s * kvdim + hk * hd;
                float dot = 0; for (int d = 0; d < hd; ++d) dot += qh[d] * kh[d];
                float sc = dot * scale; kv->score[s] = sc; if (sc > maxv) maxv = sc;
            }
            float sum = 0;
            for (int s = 0; s <= pos; ++s) { float e = expf(kv->score[s] - maxv); kv->score[s] = e; sum += e; }
            float inv = 1.0f / sum;
            float *oh = kv->attn + h * hd;
            for (int d = 0; d < hd; ++d) oh[d] = 0;
            for (int s = 0; s <= pos; ++s) {
                float a = kv->score[s] * inv;
                const float *vh = kv->V_[l] + (size_t)s * kvdim + hk * hd;
                for (int d = 0; d < hd; ++d) oh[d] += a * vh[d];
            }
        }
        wmatmul(C, C, kv->attn, ly->Wo, ly->bo->p, kv->ytmp);
        for (int c = 0; c < C; ++c) x[c] += kv->ytmp[c];
        ln_row(x, ly->ln2_g->p, ly->ln2_b->p, kv->normed, C);
        wmatmul(F, C, kv->normed, ly->W1, ly->b1->p, kv->fc1);  /* gate */
        wmatmul(F, C, kv->normed, ly->W3, NULL,      kv->up);   /* up   */
        for (int i = 0; i < F; ++i) {
            float gt = kv->fc1[i], s = 1.0f / (1.0f + expf(-gt));
            kv->gelu[i] = (gt * s) * kv->up[i];
        }
        wmatmul(C, F, kv->gelu, ly->W2, ly->b2->p, kv->fc2);
        for (int c = 0; c < C; ++c) x[c] += kv->fc2[c];
    }
    ln_row(x, m->lnf_g->p, m->lnf_b->p, kv->xf, C);
    tn_gemm(1, V, C, kv->xf, m->tok_emb->p, kv->logits, 1);
    return kv->logits;
}
