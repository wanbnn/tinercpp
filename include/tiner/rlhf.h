/* rlhf.h — alinhamento por preferência (DPO) sobre o modelo de linguagem.
 *
 * DPO (Direct Preference Optimization) substitui o ciclo reward-model+PPO por
 * uma perda direta em pares (chosen, rejected), usando uma cópia congelada do
 * modelo como referência. Mais leve e estável para CPU.
 */
#ifndef TINER_RLHF_H
#define TINER_RLHF_H

#include "tiner/model.h"
#include "tiner/optim.h"

/* Um par de preferência já tokenizado (prompt embutido em ambos). */
typedef struct {
    const int *chosen;   int chosen_len;
    const int *rejected; int rejected_len;
} TnPrefPair;

/* Um passo de DPO sobre um par. Acumula gradiente em 'policy' (não zera, não
 * dá step — o chamador controla batch/otimizador). 'ref' é o modelo congelado.
 * beta ~ 0.1. Retorna a perda DPO do par e, via out_acc, 1 se o modelo já
 * prefere o 'chosen' (margem > 0). */
float tn_dpo_step(TnModel *policy, const TnModel *ref,
                  const TnPrefPair *pair, float beta, int *out_acc);

#endif /* TINER_RLHF_H */
