#include "tiner/sample.h"
#include "tiner/util.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct { float v; int i; } Pair;

static int cmp_desc(const void *a, const void *b) {
    float x = ((const Pair *)a)->v, y = ((const Pair *)b)->v;
    return (x < y) - (x > y);
}

int tn_sample(const float *logits, int V, const TnSampleCfg *cfg,
              const int *recent, int n_recent, TnRng *rng) {
    float *l = (float *)tn_xmalloc(sizeof(float) * V);
    memcpy(l, logits, sizeof(float) * V);

    /* penalidade de repetição: divide (logit>0) ou multiplica (logit<0) */
    if (cfg->rep_penalty != 1.0f && recent) {
        for (int k = 0; k < n_recent; ++k) {
            int t = recent[k];
            if (t < 0 || t >= V) continue;
            l[t] = l[t] > 0 ? l[t] / cfg->rep_penalty : l[t] * cfg->rep_penalty;
        }
    }

    /* greedy */
    if (cfg->temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (l[i] > l[best]) best = i;
        free(l);
        return best;
    }

    float invT = 1.0f / cfg->temperature;
    for (int i = 0; i < V; ++i) l[i] *= invT;

    /* ordena por logit desc para top-k / top-p */
    Pair *pr = (Pair *)tn_xmalloc(sizeof(Pair) * V);
    for (int i = 0; i < V; ++i) { pr[i].v = l[i]; pr[i].i = i; }
    qsort(pr, V, sizeof(Pair), cmp_desc);

    int keep = V;
    if (cfg->top_k > 0 && cfg->top_k < keep) keep = cfg->top_k;

    /* softmax sobre os 'keep' mantidos (estável) */
    float mx = pr[0].v;
    float *prob = (float *)tn_xmalloc(sizeof(float) * keep);
    float sum = 0.0f;
    for (int i = 0; i < keep; ++i) { prob[i] = expf(pr[i].v - mx); sum += prob[i]; }
    for (int i = 0; i < keep; ++i) prob[i] /= sum;

    /* top-p (nucleus): corta a cauda acumulada */
    if (cfg->top_p > 0.0f && cfg->top_p < 1.0f) {
        float acc = 0.0f; int cut = keep;
        for (int i = 0; i < keep; ++i) { acc += prob[i]; if (acc >= cfg->top_p) { cut = i + 1; break; } }
        keep = cut;
        float renorm = 0.0f;
        for (int i = 0; i < keep; ++i) renorm += prob[i];
        for (int i = 0; i < keep; ++i) prob[i] /= renorm;
    }

    float r = tn_rng_f01(rng), acc = 0.0f;
    int chosen = pr[keep - 1].i;
    for (int i = 0; i < keep; ++i) { acc += prob[i]; if (r <= acc) { chosen = pr[i].i; break; } }

    free(prob); free(pr); free(l);
    return chosen;
}
