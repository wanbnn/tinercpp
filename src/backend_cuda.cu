/* backend_cuda.cu — backend CUDA otimizado (GEMM tiled em shared memory).
 *
 * Implementa tn_cu_init / tn_cu_gemm_bias / tn_cu_gemm_atb (ver backend_internal.h).
 * NÃO aborta: qualquer erro retorna 0 e o dispatcher (backend.c) cai para a CPU.
 *
 * Otimizações (genéricas p/ qualquer GPU NVIDIA):
 *   - Tiling 16x16 em __shared__: cada elemento de A/B é lido da memória global
 *     uma vez por tile (≈TILE menos tráfego global) — o grande ganho vs. o
 *     kernel ingênuo.
 *   - Buffers de device PERSISTENTES (crescem sob demanda, nunca realocam à toa)
 *     reutilizados entre todas as chamadas; contexto CUDA criado uma vez.
 *   - Um único kernel parametrizado por template cobre os 3 padrões usados
 *     (forward, gradiente de entrada com transB, gradiente de pesos A^T·B),
 *     mantendo exatamente a semântica row-major da CPU.
 *
 * Semântica idêntica a backend_cpu.c — valide com `tiner-train --gradcheck`.
 * Arquitetura padrão sm_75 (RTX 20xx); ajuste em CMAKE_CUDA_ARCHITECTURES.
 */
#include "backend_internal.h"
#include <cuda_runtime.h>

#define TILE 16
#define CU_OK(x) do { if ((x) != cudaSuccess) return 0; } while (0)

/* C[M,N] = opA(A) * opB(B) (+bias), acumulando ou sobrescrevendo.
 *   TA=0: A é [M,K]      TA=1: A é [K,M]  (A^T)
 *   TB=0: B é [K,N]      TB=1: B é [N,K]  (B^T)
 *   ACC : C += ...  (senão C = ...)
 * As leituras de A/B usam exatamente os mesmos índices do backend de CPU. */
template <bool TA, bool TB, bool ACC>
__global__ void k_gemm(int M, int N, int K,
                       const float *__restrict__ A, const float *__restrict__ B,
                       const float *__restrict__ bias, float *__restrict__ C) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int ty = threadIdx.y, tx = threadIdx.x;
    int row = blockIdx.y * TILE + ty;   /* m */
    int col = blockIdx.x * TILE + tx;   /* n */
    float acc = 0.0f;

    int ntiles = (K + TILE - 1) / TILE;
    for (int t = 0; t < ntiles; ++t) {
        int kA = t * TILE + tx;         /* coluna-k carregada por este thread em As */
        int kB = t * TILE + ty;         /* linha-k  carregada por este thread em Bs */
        As[ty][tx] = (row < M && kA < K)
                   ? (TA ? A[(size_t)kA * M + row] : A[(size_t)row * K + kA]) : 0.0f;
        Bs[ty][tx] = (col < N && kB < K)
                   ? (TB ? B[(size_t)col * K + kB] : B[(size_t)kB * N + col]) : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < M && col < N) {
        if (bias) acc += bias[col];
        size_t idx = (size_t)row * N + col;
        if (ACC) C[idx] += acc; else C[idx] = acc;
    }
}

/* ---- memória de device persistente (cresce sob demanda) ---- */
typedef struct { float *ptr; size_t cap; } DBuf;
static DBuf dA, dB, dBI, dC;
static int g_ready = 0;

/* ---- cache de pesos residentes (host_ptr -> buffer no device) ---- */
typedef struct { const float *host; float *dev; size_t bytes; int dirty; } WCache;
static WCache g_wc[2048];
static int g_wcn = 0;

static int wc_index(const float *host) {
    for (int i = 0; i < g_wcn; ++i) if (g_wc[i].host == host) return i;
    return -1;
}
/* devolve o ponteiro de device do peso (re-upload se sujo), ou NULL se não é peso */
static float *wc_device(const float *host) {
    int i = wc_index(host);
    if (i < 0) return NULL;
    if (g_wc[i].dirty) {
        if (cudaMemcpy(g_wc[i].dev, host, g_wc[i].bytes, cudaMemcpyHostToDevice) != cudaSuccess) return NULL;
        g_wc[i].dirty = 0;
    }
    return g_wc[i].dev;
}

static int ensure(DBuf *b, size_t bytes) {
    if (b->cap >= bytes && b->ptr) return 1;
    if (b->ptr) cudaFree(b->ptr);
    b->ptr = NULL; b->cap = 0;
    if (bytes < 256) bytes = 256;
    /* folga de 1.5x para amortizar realocações conforme T/V variam */
    size_t alloc = bytes + bytes / 2;
    if (cudaMalloc((void **)&b->ptr, alloc) != cudaSuccess) return 0;
    b->cap = alloc;
    return 1;
}

extern "C" int tn_cu_init(void) {
    if (g_ready) return 1;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 0;
    if (cudaSetDevice(0) != cudaSuccess) return 0;
    if (cudaFree(0) != cudaSuccess) return 0;   /* cria o contexto agora */
    g_ready = 1;
    return 1;
}

extern "C" int tn_cu_register_weight(const float *host, int n) {
    if (!g_ready && !tn_cu_init()) return 0;
    if (wc_index(host) >= 0) return 1;          /* já registrado */
    if (g_wcn >= 2048) return 0;
    float *dev;
    if (cudaMalloc((void **)&dev, (size_t)n * sizeof(float)) != cudaSuccess) return 0;
    g_wc[g_wcn].host = host; g_wc[g_wcn].dev = dev;
    g_wc[g_wcn].bytes = (size_t)n * sizeof(float); g_wc[g_wcn].dirty = 1;
    g_wcn++;
    return 1;
}
extern "C" void tn_cu_unregister_weight(const float *host) {
    int i = wc_index(host);
    if (i < 0) return;
    cudaFree(g_wc[i].dev);
    g_wc[i] = g_wc[--g_wcn];                     /* swap-remove */
}
extern "C" void tn_cu_weights_changed(void) {
    for (int i = 0; i < g_wcn; ++i) g_wc[i].dirty = 1;
}

extern "C" int tn_cu_gemm_bias(int M, int N, int K, const float *A, const float *B,
                               const float *bias, float *C, int transB) {
    if (!g_ready) return 0;
    if (!ensure(&dA, (size_t)M * K * sizeof(float))) return 0;
    if (!ensure(&dC, (size_t)M * N * sizeof(float))) return 0;
    CU_OK(cudaMemcpy(dA.ptr, A, (size_t)M * K * sizeof(float), cudaMemcpyHostToDevice));
    /* B é peso? usa a cópia residente no device (sem H2D); senão envia */
    float *Bdev = wc_device(B);
    if (!Bdev) {
        if (!ensure(&dB, (size_t)K * N * sizeof(float))) return 0;
        CU_OK(cudaMemcpy(dB.ptr, B, (size_t)K * N * sizeof(float), cudaMemcpyHostToDevice));
        Bdev = dB.ptr;
    }
    const float *biasDev = NULL;
    if (bias) {
        if (!ensure(&dBI, (size_t)N * sizeof(float))) return 0;
        CU_OK(cudaMemcpy(dBI.ptr, bias, (size_t)N * sizeof(float), cudaMemcpyHostToDevice));
        biasDev = dBI.ptr;
    }
    dim3 blk(TILE, TILE), grd((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    if (transB)
        k_gemm<false, true, false><<<grd, blk>>>(M, N, K, dA.ptr, Bdev, biasDev, dC.ptr);
    else
        k_gemm<false, false, false><<<grd, blk>>>(M, N, K, dA.ptr, Bdev, biasDev, dC.ptr);
    CU_OK(cudaGetLastError());
    CU_OK(cudaMemcpy(C, dC.ptr, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
    return 1;
}

extern "C" int tn_cu_gemm_atb(int M, int N, int K, const float *A, const float *B, float *C) {
    if (!g_ready) return 0;
    if (!ensure(&dA, (size_t)K * M * sizeof(float))) return 0;
    if (!ensure(&dB, (size_t)K * N * sizeof(float))) return 0;
    if (!ensure(&dC, (size_t)M * N * sizeof(float))) return 0;
    CU_OK(cudaMemcpy(dA.ptr, A, (size_t)K * M * sizeof(float), cudaMemcpyHostToDevice));
    CU_OK(cudaMemcpy(dB.ptr, B, (size_t)K * N * sizeof(float), cudaMemcpyHostToDevice));
    CU_OK(cudaMemcpy(dC.ptr, C, (size_t)M * N * sizeof(float), cudaMemcpyHostToDevice)); /* C += */
    dim3 blk(TILE, TILE), grd((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    k_gemm<true, false, true><<<grd, blk>>>(M, N, K, dA.ptr, dB.ptr, NULL, dC.ptr);
    CU_OK(cudaGetLastError());
    CU_OK(cudaMemcpy(C, dC.ptr, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
    return 1;
}
