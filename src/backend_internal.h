/* backend_internal.h — contrato entre o dispatcher e as implementações.
 *
 * O kernel de CPU (tn_cpu_gemm_bias) é SEMPRE compilado e serve de fallback.
 * Cada backend de GPU expõe um par (init, gemm) que RETORNA sucesso/fracasso
 * em vez de abortar — o dispatcher (backend.c) decide quando cair para a CPU.
 */
#ifndef TINER_BACKEND_INTERNAL_H
#define TINER_BACKEND_INTERNAL_H

#include "tiner/config.h"   /* TnConfig, TnTensor (usados pelo motor on-GPU) */

#ifdef __cplusplus
extern "C" {   /* backend_cuda.cu é C++: garante ligação C para casar as defs */
#endif

/* fallback de CPU (sempre disponível) */
void tn_cpu_gemm_bias(int M, int N, int K, const float *A, const float *B,
                      const float *bias, float *C, int transB);
void tn_cpu_gemm_atb(int M, int N, int K, const float *A, const float *B, float *C);

/* Backend Vulkan (compilado só com TN_BACKEND_VULKAN). Funções retornam
 * 1 (ok) / 0 (falha) — o dispatcher refaz na CPU em caso de falha. */
int tn_vk_init(void);
int tn_vk_gemm_bias(int M, int N, int K, const float *A, const float *B,
                    const float *bias, float *C, int transB);

/* Backend CUDA (compilado só com TN_CUDA_KERNEL). Mesma convenção 1/0. */
int tn_cu_init(void);
int tn_cu_gemm_bias(int M, int N, int K, const float *A, const float *B,
                    const float *bias, float *C, int transB);
int tn_cu_gemm_atb(int M, int N, int K, const float *A, const float *B, float *C);
/* pesos residentes */
int  tn_cu_register_weight(const float *host, int n);
void tn_cu_unregister_weight(const float *host);
void tn_cu_weights_changed(void);

/* motor on-GPU (Stage B): forward inteiro no device, só tokens entram e logits
 * saem. tensors = lista plana na ordem de mk(). Retorna 1 ok / 0 falha. */
int  tn_cu_forward(TnConfig cfg, TnTensor *tensors, int nT,
                   const int *tokens, int T, float *out_logits);
/* forward+cross-entropy+backward no device; preenche tensors[i].g, retorna loss. */
int  tn_cu_fwd_bwd(TnConfig cfg, TnTensor *tensors, int nT,
                   const int *tokens, const int *targets, int T, float *out_loss);
void  tn_cu_set_fp16(int on);   /* precisão do GEMM no motor: 1=fp16, 0=fp32 */
/* fp16w: matrizes grandes com pesos FP16, gradientes FP32 e Adam8 no device.
 * Arredondamento estocástico preserva updates pequenos. Necessário p/ ~1.5B/16GB.
 * Chamar antes de tn_cu_train_begin. */
void  tn_cu_set_fp16w(int on);
void  tn_cu_set_microbatch(int n);
/* motor de treino persistente (pesos+Adam residentes no device) */
int   tn_cu_train_begin(TnConfig cfg, TnTensor *tensors, int nT);
float tn_cu_train_step(const int *toks, const int *tgts, int B, int T,
                       float lr, float b1, float b2, float eps, float wd, float clip,
                       float *out_gnorm);
void  tn_cu_train_sync(TnTensor *tensors, int nT);
void  tn_cu_train_end(void);

#ifdef __cplusplus
}
#endif

#endif /* TINER_BACKEND_INTERNAL_H */
