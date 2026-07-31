#include "tiner/optim.h"
#include "tiner/backend.h"
#include "tiner/util.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

struct TnAdam {
    float beta1, beta2, eps, wd;
    long total;
    float *m, *v;     /* momentos, layout igual à concatenação dos tensores */
    long  *off;       /* offset de cada tensor                              */
    int    nT;
    long   step;
    TnTensor *T;      /* tensores (para des-registrar os pesos na GPU)      */
};

TnAdam *tn_adam_create(TnModel *model, float beta1, float beta2,
                       float eps, float weight_decay) {
    TnTensor *T; int nT = tn_model_tensors(model, &T);
    TnAdam *o = (TnAdam *)tn_xcalloc(1, sizeof *o);
    o->beta1 = beta1; o->beta2 = beta2; o->eps = eps; o->wd = weight_decay;
    o->nT = nT; o->off = (long *)tn_xmalloc(sizeof(long) * nT); o->T = T;
    long tot = 0;
    for (int i = 0; i < nT; ++i) { o->off[i] = tot; tot += T[i].n; }
    o->total = tot;
    o->m = (float *)tn_xcalloc(tot, sizeof(float));
    o->v = (float *)tn_xcalloc(tot, sizeof(float));
    o->step = 0;
    /* registra os pesos como residentes na GPU (no-op em CPU) */
    for (int i = 0; i < nT; ++i) tn_backend_register_weight(T[i].p, T[i].n);
    return o;
}

void tn_adam_free(TnAdam *o) {
    if (!o) return;
    for (int i = 0; i < o->nT; ++i) tn_backend_unregister_weight(o->T[i].p);
    free(o->m); free(o->v); free(o->off); free(o);
}

float tn_adam_step(TnAdam *o, TnModel *model, float lr, float grad_clip) {
    TnTensor *T; int nT = tn_model_tensors(model, &T);

    /* norma global do gradiente */
    double sq = 0;
    for (int i = 0; i < nT; ++i)
        for (int j = 0; j < T[i].n; ++j) sq += (double)T[i].g[j] * T[i].g[j];
    float gnorm = (float)sqrt(sq);
    float scale = 1.0f;
    if (grad_clip > 0 && gnorm > grad_clip) scale = grad_clip / (gnorm + 1e-6f);

    o->step++;
    float b1 = o->beta1, b2 = o->beta2;
    float bc1 = 1.0f - powf(b1, (float)o->step);
    float bc2 = 1.0f - powf(b2, (float)o->step);

    for (int i = 0; i < nT; ++i) {
        long base = o->off[i];
        float *p = T[i].p, *g = T[i].g;
        for (int j = 0; j < T[i].n; ++j) {
            float gj = g[j] * scale;
            float mj = o->m[base + j] = b1 * o->m[base + j] + (1 - b1) * gj;
            float vj = o->v[base + j] = b2 * o->v[base + j] + (1 - b2) * gj * gj;
            float mh = mj / bc1, vh = vj / bc2;
            float upd = mh / (sqrtf(vh) + o->eps);
            if (o->wd > 0) upd += o->wd * p[j];   /* AdamW: decay desacoplado */
            p[j] -= lr * upd;
        }
    }
    tn_backend_weights_changed();   /* pesos mudaram: invalida o cache da GPU */
    return gnorm;
}
