/* Valida a lógica do kernel TILED de src/backend_cuda.cu sem precisar de GPU:
 * replica EXATAMENTE k_gemm<TA,TB,ACC> no host (incluindo o laço de tiles e o
 * zero-fill de borda) e compara com o backend de CPU. Cobre tamanhos que NÃO
 * são múltiplos de TILE (onde mora o risco do tiling). O plumbing CUDA
 * (malloc/memcpy/launch) é validado pelo gradcheck num build com nvcc. */
#include "backend_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define TILE 16

/* espelha k_gemm<TA,TB,ACC>: mesmo laço de tiles, mesmos índices, mesmo zero-fill */
static void host_tiled(int M, int N, int K, const float *A, const float *B,
                       const float *bias, float *C, int TA, int TB, int ACC) {
    int gy = (M + TILE - 1) / TILE, gx = (N + TILE - 1) / TILE;
    int ntiles = (K + TILE - 1) / TILE;
    for (int by = 0; by < gy; ++by)
        for (int bx = 0; bx < gx; ++bx)
            for (int ty = 0; ty < TILE; ++ty)
                for (int tx = 0; tx < TILE; ++tx) {
                    int row = by * TILE + ty, col = bx * TILE + tx;
                    float acc = 0.0f;
                    for (int t = 0; t < ntiles; ++t)
                        for (int k = 0; k < TILE; ++k) {
                            int kA = t * TILE + k, kB = t * TILE + k;
                            float av = (row < M && kA < K)
                                     ? (TA ? A[(size_t)kA * M + row] : A[(size_t)row * K + kA]) : 0.0f;
                            float bv = (col < N && kB < K)
                                     ? (TB ? B[(size_t)col * K + kB] : B[(size_t)kB * N + col]) : 0.0f;
                            acc += av * bv;
                        }
                    if (row < M && col < N) {
                        if (bias) acc += bias[col];
                        size_t idx = (size_t)row * N + col;
                        if (ACC) C[idx] += acc; else C[idx] = acc;
                    }
                }
}
static float rnd(unsigned *s) { *s = *s * 1103515245u + 12345u; return ((*s >> 9) & 0xFFFF) / 65536.0f - 0.5f; }
static double cmp(const float *a, const float *b, int n) {
    double w = 0; for (int i = 0; i < n; ++i) { double d = fabs(a[i] - b[i]); if (d > w) w = d; } return w; }

int main(void) {
    unsigned s = 7; int fails = 0;
    /* inclui tamanhos NÃO múltiplos de 16: 12, 48, 260, 65 */
    int shapes[][3] = { {8,12,4}, {1,512,128}, {128,384,128}, {65,65,260}, {260,128,48} };
    for (int t = 0; t < 2; ++t) for (int si = 0; si < 5; ++si) {
        int M = shapes[si][0], N = shapes[si][1], K = shapes[si][2], transB = t;
        float *A = malloc(sizeof(float) * M * K), *B = malloc(sizeof(float) * K * N);
        float *bias = malloc(sizeof(float) * N);
        float *C1 = malloc(sizeof(float) * M * N), *C2 = malloc(sizeof(float) * M * N);
        for (int i = 0; i < M * K; ++i) A[i] = rnd(&s);
        for (int i = 0; i < N; ++i) bias[i] = rnd(&s);
        for (int i = 0; i < K * N; ++i) B[i] = rnd(&s);
        host_tiled(M, N, K, A, B, bias, C1, /*TA*/0, transB, /*ACC*/0);
        tn_cpu_gemm_bias(M, N, K, A, B, bias, C2, transB);
        double d = cmp(C1, C2, M * N);
        printf("%s gemm_bias(tiled) transB=%d %dx%dx%d |diff|=%.2e\n", d < 1e-3 ? "[PASS]" : "[FAIL]", transB, M, N, K, d);
        if (d >= 1e-3) fails++;
        free(A); free(B); free(bias); free(C1); free(C2);
    }
    for (int si = 0; si < 5; ++si) {
        int M = shapes[si][0], N = shapes[si][1], K = shapes[si][2];
        float *A = malloc(sizeof(float) * K * M), *B = malloc(sizeof(float) * K * N);
        float *C1 = malloc(sizeof(float) * M * N), *C2 = malloc(sizeof(float) * M * N);
        for (int i = 0; i < K * M; ++i) A[i] = rnd(&s);
        for (int i = 0; i < K * N; ++i) B[i] = rnd(&s);
        for (int i = 0; i < M * N; ++i) C1[i] = C2[i] = rnd(&s);  /* testa o acúmulo (C +=) */
        host_tiled(M, N, K, A, B, NULL, C1, /*TA*/1, /*TB*/0, /*ACC*/1);
        tn_cpu_gemm_atb(M, N, K, A, B, C2);
        double d = cmp(C1, C2, M * N);
        printf("%s gemm_atb(tiled) %dx%dx%d |diff|=%.2e\n", d < 1e-3 ? "[PASS]" : "[FAIL]", M, N, K, d);
        if (d >= 1e-3) fails++;
        free(A); free(B); free(C1); free(C2);
    }
    printf("RESULT %s\n", fails ? "FAIL" : "OK");
    return fails ? 1 : 0;
}
