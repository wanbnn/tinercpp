/* backend.c — dispatcher público com fallback automático para CPU.
 *
 * Expõe tn_gemm/tn_gemm_bias/tn_backend_name. Na primeira chamada tenta inicia-
 * lizar o backend selecionado em tempo de build; se falhar (sem GPU, sem SDK,
 * driver ausente, erro de alocação...), cai para a CPU de forma transparente.
 * Uma falha de GPU em runtime também rebaixa para CPU dali em diante.
 */
#include "tiner/backend.h"
#include "backend_internal.h"
#include <stdio.h>
#include <stdlib.h>
#ifdef TN_OPENMP
#include <omp.h>
#endif

/* CUDA (nvcc) e ROCm (hipcc/clang via src/hip_shim/) compilam os MESMOS
 * kernels (backend_cuda.cu + gpu_engine.cu) e expõem os mesmos entry points
 * tn_cu_*. TN_GPU_ENGINE marca "motor on-device presente", seja qual for. */
#if defined(TN_CUDA_KERNEL) || defined(TN_HIP_KERNEL)
#  define TN_GPU_ENGINE 1
#endif

#if defined(TN_BACKEND_VULKAN)
#  define GPU_LABEL "vulkan"
#  define GPU_INIT  tn_vk_init
#  define GPU_GEMM  tn_vk_gemm_bias
   /* Vulkan ainda não tem kernel de A^T@B -> gradiente de pesos cai na CPU */
#elif defined(TN_BACKEND_CUDA)
#  define GPU_LABEL "cuda"
#  ifdef TN_CUDA_KERNEL          /* só quando backend_cuda.cu é compilado (nvcc) */
#    define GPU_INIT     tn_cu_init
#    define GPU_GEMM     tn_cu_gemm_bias
#    define GPU_GEMM_ATB tn_cu_gemm_atb
#  endif
#elif defined(TN_BACKEND_ROCM)
#  define GPU_LABEL "rocm"
#  ifdef TN_HIP_KERNEL           /* só quando os kernels são compilados como HIP */
#    define GPU_INIT     tn_cu_init
#    define GPU_GEMM     tn_cu_gemm_bias
#    define GPU_GEMM_ATB tn_cu_gemm_atb
#  endif
#elif defined(TN_BACKEND_METAL)
#  define GPU_LABEL "metal"
#endif

static int  g_init = 0;     /* já tentou inicializar?            */
static int  g_gpu  = 0;     /* backend de GPU ativo?             */
static int  g_gpu_avail = 0;/* GPU disponível (init ok)?         */
static char g_name[48] = "cpu";

static void set_name(const char *s) {
    int i = 0; for (; s[i] && i < 47; ++i) g_name[i] = s[i]; g_name[i] = '\0';
}

static void ensure_init(void) {
    if (g_init) return;
    g_init = 1;
#if defined(GPU_INIT)
    if (GPU_INIT()) { g_gpu = 1; g_gpu_avail = 1; set_name(GPU_LABEL); }
    else { g_gpu = 0; set_name(GPU_LABEL "->cpu (init falhou)");
           fprintf(stderr, "tiner: backend %s indisponivel; usando CPU\n", GPU_LABEL); }
#elif defined(GPU_LABEL)
    /* backend de GPU selecionado mas sem kernel real linkado (ver backends_gpu/) */
    g_gpu = 0; set_name(GPU_LABEL "->cpu (sem kernel)");
#else
    g_gpu = 0; set_name("cpu");
#endif
}

const char *tn_backend_name(void) { ensure_init(); return g_name; }

/* ------- controle de runtime (ferramenta de inferência) ------- */
void tn_backend_set_threads(int n) {
#ifdef TN_OPENMP
    if (n <= 0) n = omp_get_num_procs();   /* todos os núcleos */
    if (n < 1) n = 1;
    omp_set_num_threads(n);
#else
    (void)n;
#endif
}
int tn_backend_get_threads(void) {
#ifdef TN_OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}
int tn_backend_has_gpu(void) { ensure_init(); return g_gpu_avail; }
void tn_backend_set_gpu(int on) {
    ensure_init();
#if defined(GPU_GEMM)
    if (on && g_gpu_avail) { g_gpu = 1; set_name(GPU_LABEL); return; }
#endif
    if (!on) { g_gpu = 0; set_name("cpu"); }
    (void)on;
}

void tn_gemm_bias(int M, int N, int K, const float *A, const float *B,
                  const float *bias, float *C, int transB) {
    ensure_init();
#if defined(GPU_GEMM)
    if (g_gpu) {
        if (GPU_GEMM(M, N, K, A, B, bias, C, transB)) return;
        /* falha em runtime: rebaixa para CPU permanentemente */
        g_gpu = 0; set_name(GPU_LABEL "->cpu (falha runtime)");
        fprintf(stderr, "tiner: %s falhou em runtime; caindo para CPU\n", GPU_LABEL);
    }
#endif
    tn_cpu_gemm_bias(M, N, K, A, B, bias, C, transB);
}

void tn_gemm(int M, int N, int K, const float *A, const float *B,
             float *C, int transB) {
    tn_gemm_bias(M, N, K, A, B, NULL, C, transB);
}

void tn_gemm_atb(int M, int N, int K, const float *A, const float *B, float *C) {
    ensure_init();
#if defined(GPU_GEMM_ATB)
    if (g_gpu) {
        if (GPU_GEMM_ATB(M, N, K, A, B, C)) return;
        g_gpu = 0; set_name(GPU_LABEL "->cpu (falha runtime)");
        fprintf(stderr, "tiner: %s falhou em runtime; caindo para CPU\n", GPU_LABEL);
    }
#endif
    tn_cpu_gemm_atb(M, N, K, A, B, C);
}

/* ------- pesos residentes (no-op sem motor on-device) ------- */
void tn_backend_register_weight(const float *host, int n) {
#if defined(TN_GPU_ENGINE)
    if (getenv("TINER_NO_RESIDENT")) return;   /* A/B: desativa pesos residentes */
    ensure_init(); if (g_gpu) tn_cu_register_weight(host, n);
#else
    (void)host; (void)n;
#endif
}
void tn_backend_unregister_weight(const float *host) {
#if defined(TN_GPU_ENGINE)
    if (g_gpu) tn_cu_unregister_weight(host);
#else
    (void)host;
#endif
}
void tn_backend_weights_changed(void) {
#if defined(TN_GPU_ENGINE)
    if (g_gpu) tn_cu_weights_changed();
#endif
}

/* -------- treino on-device (CUDA/ROCm; CPU/outros caem no fallback) -------- */
void tn_backend_set_fp16(int on) {
#if defined(TN_GPU_ENGINE)
    ensure_init(); if (g_gpu) tn_cu_set_fp16(on);
#else
    (void)on;
#endif
}
void tn_backend_set_fp16w(int on) {
#if defined(TN_GPU_ENGINE)
    ensure_init(); if (g_gpu) tn_cu_set_fp16w(on);
#else
    (void)on;
#endif
}
void tn_backend_set_microbatch(int n) {
#if defined(TN_GPU_ENGINE)
    ensure_init(); if (g_gpu) tn_cu_set_microbatch(n);
#else
    (void)n;
#endif
}
int tn_backend_train_begin(TnConfig cfg, TnTensor *T, int nT) {
#if defined(TN_GPU_ENGINE)
    ensure_init(); if (g_gpu) return tn_cu_train_begin(cfg, T, nT);
#endif
    (void)cfg; (void)T; (void)nT; return 0;   /* 0 => caminho de CPU */
}
float tn_backend_train_step(const int *toks, const int *tgts, int B, int T,
                            float lr, float b1, float b2, float eps, float wd, float clip,
                            float *out_gnorm) {
#if defined(TN_GPU_ENGINE)
    if (g_gpu) return tn_cu_train_step(toks, tgts, B, T, lr, b1, b2, eps, wd, clip, out_gnorm);
#endif
    (void)toks;(void)tgts;(void)B;(void)T;(void)lr;(void)b1;(void)b2;(void)eps;(void)wd;(void)clip;(void)out_gnorm;
    return -1.0f;
}
void tn_backend_train_sync(TnTensor *T, int nT) {
#if defined(TN_GPU_ENGINE)
    if (g_gpu) tn_cu_train_sync(T, nT);
#else
    (void)T; (void)nT;
#endif
}
void tn_backend_train_end(void) {
#if defined(TN_GPU_ENGINE)
    if (g_gpu) tn_cu_train_end();
#endif
}
