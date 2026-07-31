/* q8_demo — prova que um modelo grande (ex.: 1B) RODA em inferência INT8 nesta
 * máquina, mesmo sem poder ser TREINADO aqui. Cria o modelo com pesos aleatórios
 * (saída sem sentido — é só demonstração de memória/throughput), quantiza para
 * int8 e roda alguns passos de decode. Uso: q8_demo [xl|base|small] [vocab]
 */
#include "tiner/model.h"
#include "tiner/config.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int main(int argc, char **argv) {
    const char *size = argc > 1 ? argv[1] : "xl";
    int vocab = argc > 2 ? atoi(argv[2]) : 32000;
    TnConfig cfg = !strcmp(size, "xl")    ? tn_config_xl(vocab)
                 : !strcmp(size, "base")  ? tn_config_base(vocab)
                 : !strcmp(size, "small") ? tn_config_small(vocab)
                 :                          tn_config_tiny(vocab);
    cfg.max_seq = 64;   /* ctx pequeno: KV-cache e buffers de ativação enxutos */

    long P = tn_config_num_params(cfg);
    printf("=== q8_demo %s: %.3f B params (vocab %d) ===\n", size, P/1e9, vocab);
    printf("alocando fp32 (pico ~%.1f GB de RAM)...\n", P*8.0/1073741824.0);
    fflush(stdout);

    TnModel *m = tn_model_create(cfg, 1);   /* pesos aleatórios */
    printf("  parametros fp32 residentes: %.2f GB\n", tn_model_param_bytes(m)/1073741824.0);
    fflush(stdout);

    tn_model_quantize_int8(m);              /* -> int8 (libera fp32 das camadas) */
    printf("  parametros INT8 residentes: %.2f GB\n", tn_model_param_bytes(m)/1073741824.0);
    fflush(stdout);

    TnKVCache *kv = tn_kv_create(m);
    int N = 16; const float *lg = NULL;
    clock_t t0 = clock();
    for (int i = 0; i < N; ++i) lg = tn_model_decode_step(m, kv, i % vocab, i);
    double mspt = (double)(clock() - t0) * 1000.0 / CLOCKS_PER_SEC / N;
    printf("  decode INT8: %.1f ms/token em %d passos  (logit[0]=%.3f)\n", mspt, N, lg ? lg[0] : 0);
    printf("  -> RODA. (pesos aleatorios: saida sem sentido; prova memoria+throughput, nao qualidade)\n");

    tn_kv_free(kv); tn_model_free(m);
    return 0;
}
