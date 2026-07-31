/* Persistência: save/load e clone preservam os pesos (logits idênticos). */
#include "tiner/model.h"
#include "tiner/util.h"
#include <stdio.h>
#include <math.h>

static double maxdiff(const float *a, const float *b, int n) {
    double w = 0; for (int i = 0; i < n; ++i) { double d = fabs(a[i] - b[i]); if (d > w) w = d; } return w;
}

int main(void) {
    int fails = 0;
    TnConfig cfg = tn_config_nano(80);
    TnModel *m = tn_model_create(cfg, 123);
    int T = 16, V = cfg.vocab; int toks[16]; TnRng r; tn_rng_seed(&r, 9);
    for (int i = 0; i < T; ++i) toks[i] = (int)(tn_rng_u64(&r) % V);

    const float *l0 = tn_model_forward(m, toks, T);
    float ref[16 * 80]; for (int i = 0; i < T * V; ++i) ref[i] = l0[i];

    const char *path = "tests/bin/_tmp_model.tnm";
    int saved = tn_model_save(m, path);
    printf("%s salvar modelo\n", saved ? "[PASS]" : "[FAIL]"); if (!saved) fails++;

    TnModel *m2 = tn_model_load(path);
    int loaded = (m2 != NULL);
    printf("%s carregar modelo\n", loaded ? "[PASS]" : "[FAIL]"); if (!loaded) { fails++; goto done; }

    TnConfig c2 = tn_model_config(m2);
    int cfg_ok = c2.vocab == cfg.vocab && c2.d_model == cfg.d_model &&
                 c2.n_layers == cfg.n_layers && c2.n_heads == cfg.n_heads &&
                 c2.d_ff == cfg.d_ff && c2.max_seq == cfg.max_seq;
    printf("%s config preservada\n", cfg_ok ? "[PASS]" : "[FAIL]"); if (!cfg_ok) fails++;

    const float *l1 = tn_model_forward(m2, toks, T);
    double d1 = maxdiff(ref, l1, T * V);
    int ok1 = d1 < 1e-6;
    printf("%s logits apos load identicos (|diff|=%.2e)\n", ok1 ? "[PASS]" : "[FAIL]", d1); if (!ok1) fails++;

    TnModel *mc = tn_model_clone(m);
    const float *l2 = tn_model_forward(mc, toks, T);
    double d2 = maxdiff(ref, l2, T * V);
    int ok2 = d2 < 1e-6;
    printf("%s logits do clone identicos (|diff|=%.2e)\n", ok2 ? "[PASS]" : "[FAIL]", d2); if (!ok2) fails++;
    tn_model_free(mc); tn_model_free(m2);

done:
    tn_model_free(m);
    printf("RESULT %s\n", fails ? "FAIL" : "OK");
    return fails ? 1 : 0;
}
