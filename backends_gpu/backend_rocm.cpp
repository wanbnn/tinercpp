/* backend_rocm.cpp — TEMPLATE de backend ROCm/HIP.
 * Estrutura idêntica ao CUDA (HIP é quase 1:1). Em produção use rocBLAS.
 *   hipcc -O3 -c backends_gpu/backend_rocm.cpp -Iinclude -o backend_rocm.o
 */
#include "tiner/backend.h"
#include <hip/hip_runtime.h>

extern "C" const char *tn_backend_name(void) { return "rocm"; }

#define TILE 16
__global__ void gemm_k(int M, int N, int K, const float *A, const float *B,
                       const float *bias, float *C, int transB) {
    __shared__ float As[TILE][TILE], Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y, col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int ak = t * TILE + threadIdx.x, bk = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? A[row * K + ak] : 0.f;
        Bs[threadIdx.y][threadIdx.x] = (col < N && bk < K)
            ? (transB ? B[col * K + bk] : B[bk * N + col]) : 0.f;
        __syncthreads();
        for (int k = 0; k < TILE; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc + (bias ? bias[col] : 0.f);
}

extern "C" void tn_gemm_bias(int M, int N, int K, const float *A, const float *B,
                             const float *bias, float *C, int transB) {
    float *dA, *dB, *dC, *db = nullptr;
    hipMalloc(&dA, (size_t)M * K * 4); hipMalloc(&dB, (size_t)K * N * 4); hipMalloc(&dC, (size_t)M * N * 4);
    hipMemcpy(dA, A, (size_t)M * K * 4, hipMemcpyHostToDevice);
    hipMemcpy(dB, B, (size_t)K * N * 4, hipMemcpyHostToDevice);
    if (bias) { hipMalloc(&db, (size_t)N * 4); hipMemcpy(db, bias, (size_t)N * 4, hipMemcpyHostToDevice); }
    dim3 blk(TILE, TILE), grd((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    hipLaunchKernelGGL(gemm_k, grd, blk, 0, 0, M, N, K, dA, dB, db, dC, transB);
    hipMemcpy(C, dC, (size_t)M * N * 4, hipMemcpyDeviceToHost);
    hipFree(dA); hipFree(dB); hipFree(dC); if (db) hipFree(db);
}
extern "C" void tn_gemm(int M, int N, int K, const float *A, const float *B, float *C, int transB) {
    tn_gemm_bias(M, N, K, A, B, nullptr, C, transB);
}
