/* gpu_backward_check — valida o backward on-GPU (tn_cu_fwd_bwd) comparando os
 * gradientes com o backward de CPU (tn_model_backward) nos mesmos dados. */
#include "tiner/model.h"
#include "tiner/util.h"
#include "backend_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main(void) {
    TnConfig cfg = tn_config_small(256);
    cfg.n_heads = 2; cfg.n_kv_heads = 1; /* hd=128: caminho usado pelo xl15 */
    cfg.max_seq = 64;
    TnModel *m = tn_model_create(cfg, 123);
    int T = 48, V = cfg.vocab;
    int *toks = (int *)tn_xmalloc(sizeof(int) * T);
    int *tgts = (int *)tn_xmalloc(sizeof(int) * T);
    TnRng r; tn_rng_seed(&r, 9);
    for (int i = 0; i < T; ++i) toks[i] = (int)(tn_rng_u64(&r) % V);
    for (int i = 0; i < T; ++i) tgts[i] = (i + 1 < T) ? toks[i + 1] : -1;

    /* ---- CPU: grads de referência ---- */
    float *dl = (float *)tn_xmalloc(sizeof(float) * T * V);
    tn_model_zero_grad(m);
    const float *lg = tn_model_forward(m, toks, T);
    float cpu_loss = tn_cross_entropy(lg, tgts, T, V, dl);
    tn_model_backward(m, toks, T, dl);

    TnTensor *Ts; int nT = tn_model_tensors(m, &Ts);
    /* copia os grads de CPU */
    long tot = tn_model_num_params(m);
    float *cpu_g = (float *)tn_xmalloc(sizeof(float) * tot);
    long off = 0;
    for (int i = 0; i < nT; ++i) { for (int j = 0; j < Ts[i].n; ++j) cpu_g[off + j] = Ts[i].g[j]; off += Ts[i].n; }

    /* ---- GPU: tn_cu_fwd_bwd sobrescreve Ts[i].g ---- */
    float gpu_loss = 0;
    int ok = tn_cu_fwd_bwd(cfg, Ts, nT, toks, tgts, T, &gpu_loss);
    if (!ok) { printf("[FAIL] tn_cu_fwd_bwd retornou 0\nRESULT FAIL\n"); return 1; }

    /* compara por tensor (erro relativo da norma) */
    int fails = 0; double worst_rel = 0; const char *worst_name = "";
    off = 0;
    for (int i = 0; i < nT; ++i) {
        double dot = 0, na = 0, nb = 0;
        for (int j = 0; j < Ts[i].n; ++j) {
            double a = cpu_g[off + j], b = Ts[i].g[j];
            dot += (a - b) * (a - b); na += a * a; nb += b * b;
        }
        off += Ts[i].n;
        double denom = sqrt(na) + sqrt(nb) + 1e-9;
        double rel = sqrt(dot) / denom;
        if (rel > worst_rel) { worst_rel = rel; worst_name = Ts[i].name; }
        if (rel > 1e-2) { fails++; if (fails <= 4) printf("  [FAIL] %-7s rel=%.2e\n", Ts[i].name, rel); }
    }
    printf("loss CPU=%.5f GPU=%.5f\n", cpu_loss, gpu_loss);
    printf("%s backward GPU vs CPU: pior erro relativo por tensor = %.3e (%s)\n",
           worst_rel < 1e-2 ? "[PASS]" : "[FAIL]", worst_rel, worst_name);
    printf("RESULT %s\n", (fails == 0) ? "OK" : "FAIL");

    free(toks); free(tgts); free(dl); free(cpu_g); tn_model_free(m);
    return fails ? 1 : 0;
}
