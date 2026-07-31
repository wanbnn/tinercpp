/* backend_cpu.c — kernel GEMM de referência em CPU (sempre compilado).
 *
 * Exposto como tn_cpu_gemm_bias; o dispatcher (backend.c) o usa diretamente e
 * também como fallback quando um backend de GPU falha. Paralelismo opcional via
 * OpenMP (-DTN_OPENMP).
 */
#include "backend_internal.h"
#include <stddef.h>

/* C[M,N] += A^T @ B   (A é [K,M], B é [K,N]); acumula. Paralelo sobre M. */
void tn_cpu_gemm_atb(int M, int N, int K,
                     const float *A, const float *B, float *C) {
    int m;
#ifdef TN_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (m = 0; m < M; ++m) {
        float *Cm = C + (size_t)m * N;
        for (int k = 0; k < K; ++k) {
            float a = A[(size_t)k * M + m];
            const float *Bk = B + (size_t)k * N;
            for (int n = 0; n < N; ++n) Cm[n] += a * Bk[n];
        }
    }
}

void tn_cpu_gemm_bias(int M, int N, int K,
                      const float *A, const float *B, const float *bias,
                      float *C, int transB) {
    /* DECODE (geração) tem M=1: a paralelização padrão sobre M não faz nada.
     * Caminho dedicado que paraleliza sobre N -> as threads aceleram o decode
     * (matvec do MLP e dos logits). É o que faz "-t" ter efeito no chat. */
    if (M == 1) {
        int j;
#ifdef TN_OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (j = 0; j < N; ++j) {
            float s = bias ? bias[j] : 0.0f;
            if (transB) {
                const float *Bj = B + (size_t)j * K;
                for (int k = 0; k < K; ++k) s += A[k] * Bj[k];
            } else {
                for (int k = 0; k < K; ++k) s += A[k] * B[(size_t)k * N + j];
            }
            C[j] = s;
        }
        return;
    }
    int i;   /* declarado fora do for: exigido pelo OpenMP 2.0 do MSVC */
#ifdef TN_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (i = 0; i < M; ++i) {
        const float *Ai = A + (size_t)i * K;
        float *Ci = C + (size_t)i * N;
        for (int j = 0; j < N; ++j) Ci[j] = bias ? bias[j] : 0.0f;
        if (transB) {
            /* B é [N,K]; C[i,j] += sum_k A[i,k]*B[j,k] */
            for (int j = 0; j < N; ++j) {
                const float *Bj = B + (size_t)j * K;
                float s = 0.0f;
                for (int k = 0; k < K; ++k) s += Ai[k] * Bj[k];
                Ci[j] += s;
            }
        } else {
            /* B é [K,N]; ordem i-k-j para boa localidade de cache */
            for (int k = 0; k < K; ++k) {
                float a = Ai[k];
                const float *Bk = B + (size_t)k * N;
                for (int j = 0; j < N; ++j) Ci[j] += a * Bk[j];
            }
        }
    }
}
