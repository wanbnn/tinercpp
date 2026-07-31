#include "tiner/rlhf.h"
#include "tiner/util.h"
#include <stdlib.h>
#include <math.h>

/* log-prob LM da sequência a partir de logits já computados */
static float seq_lp(const float *logits, const int *toks, int T, int V) {
    double lp = 0;
    for (int t = 0; t + 1 < T; ++t) {
        const float *lr = logits + (size_t)t * V;
        int tgt = toks[t + 1];
        float mx = lr[0]; for (int v = 1; v < V; ++v) if (lr[v] > mx) mx = lr[v];
        float sum = 0; for (int v = 0; v < V; ++v) sum += expf(lr[v] - mx);
        lp += (lr[tgt] - mx) - logf(sum);
    }
    return (float)lp;
}

/* dlogits = coef * (onehot - softmax) por posição (grad de coef*logprob) */
static void fill_grad(const float *logits, const int *toks, int T, int V,
                      float coef, float *dl) {
    for (int t = 0; t < T; ++t) {
        float *dr = dl + (size_t)t * V;
        if (t + 1 >= T) { for (int v = 0; v < V; ++v) dr[v] = 0; continue; }
        const float *lr = logits + (size_t)t * V;
        int tgt = toks[t + 1];
        float mx = lr[0]; for (int v = 1; v < V; ++v) if (lr[v] > mx) mx = lr[v];
        float sum = 0; for (int v = 0; v < V; ++v) sum += expf(lr[v] - mx);
        for (int v = 0; v < V; ++v) {
            float p = expf(lr[v] - mx) / sum;
            dr[v] = coef * (-p);
        }
        dr[tgt] += coef;   /* +coef*onehot */
    }
}

float tn_dpo_step(TnModel *policy, const TnModel *ref,
                  const TnPrefPair *pair, float beta, int *out_acc) {
    TnConfig c = tn_model_config(policy);
    int V = c.vocab;
    const int *ch = pair->chosen, *rj = pair->rejected;
    int Lc = pair->chosen_len, Lr = pair->rejected_len;

    /* referência (congelada) */
    const float *lg = tn_model_forward((TnModel *)ref, ch, Lc);
    float lp_c_ref = seq_lp(lg, ch, Lc, V);
    lg = tn_model_forward((TnModel *)ref, rj, Lr);
    float lp_r_ref = seq_lp(lg, rj, Lr, V);

    /* política */
    lg = tn_model_forward(policy, ch, Lc);
    float lp_c_pol = seq_lp(lg, ch, Lc, V);
    lg = tn_model_forward(policy, rj, Lr);
    float lp_r_pol = seq_lp(lg, rj, Lr, V);

    float margin = (lp_c_pol - lp_c_ref) - (lp_r_pol - lp_r_ref);
    float s = beta * margin;
    float sig = 1.0f / (1.0f + expf(-s));
    float loss = (s > 0) ? logf(1.0f + expf(-s)) : (-s + logf(1.0f + expf(s)));
    if (out_acc) *out_acc = margin > 0;

    float coef_c = (sig - 1.0f) * beta;   /* dloss/dlp_c_pol */
    float coef_r = (1.0f - sig) * beta;   /* dloss/dlp_r_pol */

    int maxT = Lc > Lr ? Lc : Lr;
    float *dl = (float *)tn_xmalloc(sizeof(float) * (size_t)maxT * V);

    lg = tn_model_forward(policy, ch, Lc);
    fill_grad(lg, ch, Lc, V, coef_c, dl);
    tn_model_backward(policy, ch, Lc, dl);

    lg = tn_model_forward(policy, rj, Lr);
    fill_grad(lg, rj, Lr, V, coef_r, dl);
    tn_model_backward(policy, rj, Lr, dl);

    free(dl);
    return loss;
}
