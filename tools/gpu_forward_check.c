/* gpu_forward_check — valida o forward on-GPU (tn_cu_forward) contra o forward
 * de CPU (tn_model_forward) nos mesmos pesos/tokens. Build só no backend CUDA. */
#include "tiner/model.h"
#include "tiner/util.h"
#include "backend_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main(void) {
    /* modelo 'small' p/ exercitar tudo (GQA, ctx, SwiGLU) */
    TnConfig cfg = tn_config_small(512);
    cfg.n_heads = 2; cfg.n_kv_heads = 1; /* hd=128: caminho usado pelo xl15 */
    cfg.max_seq = 64;                 /* sequência de teste curta */
    TnModel *m = tn_model_create(cfg, 123);
    int T = 48, V = cfg.vocab;
    int *toks = (int *)tn_xmalloc(sizeof(int) * T);
    TnRng r; tn_rng_seed(&r, 9);
    for (int i = 0; i < T; ++i) toks[i] = (int)(tn_rng_u64(&r) % V);

    const float *cpu = tn_model_forward(m, toks, T);   /* referência */
    float *cpu_copy = (float *)tn_xmalloc(sizeof(float) * T * V);
    for (int i = 0; i < T * V; ++i) cpu_copy[i] = cpu[i];

    TnTensor *Ts; int nT = tn_model_tensors(m, &Ts);
    float *gpu = (float *)tn_xmalloc(sizeof(float) * T * V);
    int ok = tn_cu_forward(cfg, Ts, nT, toks, T, gpu);
    if (!ok) { printf("[FAIL] tn_cu_forward retornou 0 (sem GPU?)\nRESULT FAIL\n"); return 1; }

    double worst = 0; int argw = 0;
    for (int i = 0; i < T * V; ++i) { double d = fabs(cpu_copy[i] - gpu[i]); if (d > worst) { worst = d; argw = i; } }
    /* magnitude típica dos logits p/ erro relativo */
    double scale = 0; for (int i = 0; i < T * V; ++i) scale += fabs(cpu_copy[i]); scale /= (T * V);
    int pass = worst < 1e-2 * (scale + 1.0);
    printf("%s forward GPU vs CPU: maior |diff|=%.3e (logit ~%.2f, pos %d)\n",
           pass ? "[PASS]" : "[FAIL]", worst, cpu_copy[argw], argw);
    printf("RESULT %s\n", pass ? "OK" : "FAIL");

    free(toks); free(cpu_copy); free(gpu); tn_model_free(m);
    return pass ? 0 : 1;
}
