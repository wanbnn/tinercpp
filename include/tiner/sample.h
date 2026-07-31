/* sample.h — amostragem do próximo token para inferência. */
#ifndef TINER_SAMPLE_H
#define TINER_SAMPLE_H

#include "tiner/util.h"

typedef struct {
    float temperature;   /* 0 => greedy (argmax)            */
    int   top_k;         /* 0 => desativado                 */
    float top_p;         /* 0 => desativado (nucleus)       */
    float rep_penalty;   /* 1.0 => sem penalidade           */
} TnSampleCfg;

static inline TnSampleCfg tn_sample_default(void) {
    TnSampleCfg c; c.temperature = 0.9f; c.top_k = 40; c.top_p = 0.95f;
    c.rep_penalty = 1.1f; return c;
}

/* Escolhe um token a partir de logits[V]. 'recent'/'n_recent' alimentam a
 * penalidade de repetição. Modifica uma cópia interna dos logits. */
int tn_sample(const float *logits, int V, const TnSampleCfg *cfg,
              const int *recent, int n_recent, TnRng *rng);

#endif /* TINER_SAMPLE_H */
