/* backend.h — camada de cálculo plugável.
 *
 * O modelo chama tn_gemm/tn_gemm_bias para as multiplicações pesadas.
 * A implementação concreta é escolhida em tempo de build (CMake):
 *   TN_BACKEND_CPU    (padrão, sempre disponível)
 *   TN_BACKEND_CUDA   / TN_BACKEND_ROCM / TN_BACKEND_VULKAN / TN_BACKEND_METAL
 * Os backends de GPU implementam a MESMA interface; hoje os stubs delegam
 * para a CPU (ver src/backend_*.c) e servem de ponto de extensão.
 */
#ifndef TINER_BACKEND_H
#define TINER_BACKEND_H

#include <stddef.h>
#include "tiner/config.h"

const char *tn_backend_name(void);

/* ------- controle de runtime para a ferramenta de inferência ------- */
/* nº de threads de CPU para os GEMMs (n<=0 => todos os núcleos). No-op sem OpenMP. */
void tn_backend_set_threads(int n);
int  tn_backend_get_threads(void);          /* threads ativos (1 sem OpenMP) */
/* liga/desliga o backend de GPU em runtime (só efetivo se compilado com GPU).
 * Permite à ferramenta escolher CPU (com threads) por padrão e GPU sob demanda. */
void tn_backend_set_gpu(int on);
int  tn_backend_has_gpu(void);              /* este binário tem GPU disponível? */

/* C[M,N] = A[M,K] * op(B)
 *   transB==0:  B é [K,N]
 *   transB==1:  B é [N,K] e usamos B^T  (usado p.ex. nos logits com tok_emb)
 * C é sobrescrito (não acumula).
 */
void tn_gemm(int M, int N, int K,
             const float *A, const float *B, float *C, int transB);

/* Igual a tn_gemm, somando um bias[N] em cada linha de C. bias pode ser NULL. */
void tn_gemm_bias(int M, int N, int K,
                  const float *A, const float *B, const float *bias,
                  float *C, int transB);

/* Gradiente de pesos: C[M,N] += A^T @ B, onde A é [K,M] e B é [K,N].
 * ACUMULA em C (semântica de gradiente). Usado no backward das camadas
 * lineares e da projeção de saída. Rotear isto pela GPU é o que torna o
 * TREINO (não só o forward) acelerado.
 */
void tn_gemm_atb(int M, int N, int K,
                 const float *A, const float *B, float *C);

/* ------- pesos residentes na GPU (elimina o H2D do peso a cada GEMM) -------
 * Registra um tensor de peso (host) para ficar cacheado no device. No backend
 * de CPU são no-ops. Fluxo: registrar uma vez; após cada passo do otimizador
 * chamar tn_backend_weights_changed() para invalidar (re-upload preguiçoso).
 */
void tn_backend_register_weight(const float *host, int n);
void tn_backend_unregister_weight(const float *host);
void tn_backend_weights_changed(void);

/* ----------------- treino on-device (motor de backend) -----------------
 * Interface genérica: o backend ativo (CUDA hoje; ROCm/Vulkan/Metal no futuro)
 * roda forward+backward+otimizador inteiramente no seu device, sem H2D/D2H por
 * GEMM. Retorna 1 se um motor de device assumiu o treino; 0 => use a CPU.
 */
/* precisão do compute (GEMM) no motor de treino: 1=fp16 (tensor cores), 0=fp32.
 * No-op em backends sem motor fp16. Chamar antes de tn_backend_train_begin. */
void  tn_backend_set_fp16(int on);
/* armazenamento fp16 dos PESOS grandes; gradientes ficam fp32 e o Adam em 8-bit
 * (arredondamento estocástico; tensores pequenos seguem fp32).
 * Reduz ~10 B/param para ~8 B/param — é o que permite treinar
 * ~1.5B numa GPU de 16 GB. Chamar antes de tn_backend_train_begin. */
void  tn_backend_set_fp16w(int on);
/* Sequências processadas simultaneamente pelo motor GPU.
 * 0 escolhe automaticamente; valores maiores consomem mais VRAM. */
void  tn_backend_set_microbatch(int n);
int   tn_backend_train_begin(TnConfig cfg, TnTensor *tensors, int nT);
/* um passo: B sequências em toks/tgts ([B*T]); retorna a loss média.
 * out_gnorm (pode ser NULL) recebe a norma global do gradiente (antes do clip). */
float tn_backend_train_step(const int *toks, const int *tgts, int B, int T,
                            float lr, float b1, float b2, float eps, float wd, float clip,
                            float *out_gnorm);
void  tn_backend_train_sync(TnTensor *tensors, int nT);   /* pesos device -> host */
void  tn_backend_train_end(void);

#endif /* TINER_BACKEND_H */
