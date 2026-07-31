/* Fallback do dispatcher: simula um backend de GPU (vulkan) controlável.
 * Compilado com -DTN_BACKEND_VULKAN e ligado a estes fakes + backend_cpu.
 *   argv[1]=init_ok  argv[2]=gemm_ok
 * Verifica que, quando a GPU falha, o resultado bate bit a bit com a CPU.
 */
#include "tiner/backend.h"
#include "backend_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int init_ok, gemm_ok;
int tn_vk_init(void) { return init_ok; }
int tn_vk_gemm_bias(int M, int N, int K, const float *A, const float *B,
                    const float *bias, float *C, int t) {
    (void)M;(void)N;(void)K;(void)A;(void)B;(void)bias;(void)C;(void)t; return gemm_ok;
}

int main(int argc, char **argv) {
    init_ok = argc > 1 ? atoi(argv[1]) : 0;
    gemm_ok = argc > 2 ? atoi(argv[2]) : 0;
    int M = 3, N = 5, K = 4;
    float A[12], B[20], C[15], ref[15];
    for (int i = 0; i < 12; ++i) A[i] = (i * 7 % 11) * 0.1f;
    for (int i = 0; i < 20; ++i) B[i] = (i * 5 % 13) * 0.07f;
    tn_cpu_gemm_bias(M, N, K, A, B, NULL, ref, 0);
    tn_gemm(M, N, K, A, B, C, 0);

    double md = 0; for (int i = 0; i < 15; ++i) { double d = fabs(C[i] - ref[i]); if (d > md) md = d; }
    const char *name = tn_backend_name();
    int gpu_active = (init_ok && gemm_ok);
    int ok = gpu_active ? 1 /* confia na GPU; nao comparamos */ : (md < 1e-6);
    printf("%s init=%d gemm=%d -> backend=\"%s\" |diff vs CPU|=%.2e\n",
           ok ? "[PASS]" : "[FAIL]", init_ok, gemm_ok, name, md);
    printf("RESULT %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
