/* model.h — transformer decoder-only com self-attention causal.
 *
 * Convenção de autograd:
 *   - tn_model_forward preenche os logits e CACHEIA as ativações.
 *   - tn_model_backward ACUMULA gradientes em cada TnTensor.g
 *     (chame tn_model_zero_grad antes de iniciar um passo/batch).
 * Processa UMA sequência por vez (B=1) — memória minúscula; o batch é feito
 * por acumulação de gradiente no laço de treino.
 */
#ifndef TINER_MODEL_H
#define TINER_MODEL_H

#include "tiner/config.h"

typedef struct TnModel TnModel;

TnModel *tn_model_create(TnConfig cfg, uint64_t seed);
void     tn_model_free(TnModel *m);
/* Libera o scratch de forward/backward da CPU e os gradientes no host, mantendo
 * só os PESOS (T[i].p). Usado no treino on-device (CUDA/ROCm): o motor mantém
 * ativações e gradientes no device, então esses buffers de host (vários GB num
 * modelo de ~1B+) são peso morto. Depois disto NÃO chame tn_model_forward/
 * backward; tn_model_save (só pesos) e o motor de GPU seguem funcionando. */
void     tn_model_free_scratch(TnModel *m);
/* Libera / rematerializa os PESOS de host (T[i].p), mantendo a forma (n, nome).
 * No treino on-device os pesos vivem na VRAM; a cópia fp32 de host (~5,8 GB num
 * 1.5B) só serve para salvar checkpoint. Fluxo: subir os pesos ao device ->
 * tn_model_free_weights (RAM ~0 em regime) -> na hora de salvar,
 * tn_model_alloc_weights -> tn_backend_train_sync (device->host) -> save ->
 * free de novo. free_weights é NULL-safe; alloc_weights é no-op se já existem. */
void     tn_model_free_weights(TnModel *m);
void     tn_model_alloc_weights(TnModel *m);
TnConfig tn_model_config(const TnModel *m);

/* Forward de uma sequência de T tokens (T <= max_seq).
 * Retorna ponteiro para logits [T*vocab] (memória interna do modelo). */
const float *tn_model_forward(TnModel *m, const int *tokens, int T);

/* Cross-entropy de predição do próximo token.
 * targets[t] é o token correto na posição t (use tokens[t+1]).
 * Posições com target < 0 são ignoradas (máscara).
 * Preenche dlogits [T*vocab] = (softmax - onehot)/Nvalid  (pronto p/ backward).
 * Retorna a perda média. */
float tn_cross_entropy(const float *logits, const int *targets,
                       int T, int V, float *dlogits);

/* Backward a partir de dlogits [T*vocab]. Acumula em .g. Usa o cache do
 * último forward com os mesmos tokens. */
void tn_model_backward(TnModel *m, const int *tokens, int T, const float *dlogits);

void tn_model_zero_grad(TnModel *m);

/* Lista interna de tensores de parâmetro (para otimizador e IO). */
int  tn_model_tensors(TnModel *m, TnTensor **out);
long tn_model_num_params(const TnModel *m);

/* Quantização INT8 dos pesos para INFERÊNCIA (4x menos memória). Após chamar,
 * o modelo só serve para inferência (os pesos fp32 das camadas são liberados). */
void tn_model_quantize_int8(TnModel *m);
long long tn_model_param_bytes(const TnModel *m);   /* bytes residentes dos parâmetros */

/* log-prob LM somada da sequência (sum_t log p(tok[t+1]|tok[<=t])).
 * Não precisa de cache; faz um forward interno. Usado por DPO. */
float tn_model_seq_logprob(TnModel *m, const int *tokens, int T);

int      tn_model_save(const TnModel *m, const char *path);
TnModel *tn_model_load(const char *path);
TnModel *tn_model_clone(const TnModel *m);   /* cópia profunda (modelo de referência) */

/* ----------------------- inferência com KV-cache ----------------------
 * Decodificação incremental: cada passo processa UM token e reaproveita os
 * K/V já calculados (custo O(ctx) por token em vez de O(ctx^2)).
 */
typedef struct TnKVCache TnKVCache;
TnKVCache *tn_kv_create(const TnModel *m);
void       tn_kv_free(TnKVCache *kv);
void       tn_kv_reset(TnKVCache *kv);   /* recomeça em pos=0 */

/* Processa 'token' na posição absoluta 'pos' (0 <= pos < max_seq), atualiza o
 * cache e retorna os logits [vocab] para o próximo token. */
const float *tn_model_decode_step(TnModel *m, TnKVCache *kv, int token, int pos);

#endif /* TINER_MODEL_H */
