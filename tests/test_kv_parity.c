/* Paridade: decode com KV-cache vs forward completo (devem ser idênticos). */
#include "tiner/model.h"
#include "tiner/util.h"
#include <stdio.h>
#include <math.h>

int main(void) {
    int fails = 0;
    TnConfig cfg = tn_config_nano(64);
    TnModel *m = tn_model_create(cfg, 7);
    int T = 24; int toks[24]; TnRng r; tn_rng_seed(&r, 3);
    for (int i = 0; i < T; ++i) toks[i] = (int)(tn_rng_u64(&r) % cfg.vocab);

    const float *full = tn_model_forward(m, toks, T);
    int V = cfg.vocab;
    float ref[24 * 64];
    for (int i = 0; i < T * V; ++i) ref[i] = full[i];

    TnKVCache *kv = tn_kv_create(m);
    double worst = 0; int pos = 0;
    for (int t = 0; t < T; ++t) {
        const float *lg = tn_model_decode_step(m, kv, toks[t], pos++);
        const float *fr = ref + (size_t)t * V;
        for (int v = 0; v < V; ++v) { double d = fabs(lg[v] - fr[v]); if (d > worst) worst = d; }
    }
    int ok = worst < 1e-4;
    printf("%s KV-cache == forward completo (maior |diff| = %.2e)\n", ok ? "[PASS]" : "[FAIL]", worst);
    if (!ok) fails++;

    tn_kv_free(kv); tn_model_free(m);
    printf("RESULT %s\n", fails ? "FAIL" : "OK");
    return fails ? 1 : 0;
}
