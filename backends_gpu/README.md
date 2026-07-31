# Backends de GPU (pontos de extensão)

O modelo isola **toda** a computação pesada atrás de duas funções declaradas em
`include/tiner/backend.h`:

```c
void tn_gemm     (int M,int N,int K, const float*A,const float*B, float*C, int transB);
void tn_gemm_bias(int M,int N,int K, const float*A,const float*B,const float*bias, float*C, int transB);
```

Implementar um backend de GPU = reescrever **apenas** essas duas funções com
kernels nativos. O resto (atenção, layernorm, softmax, backward, otimizador)
chama-as e não precisa mudar. Como o forward já roteia os 5 GEMMs por token
(QKV, proj. de atenção, FC1, FC2, logits) por aqui, portar o `tn_gemm` já
acelera a maior fatia do custo.

## Como ligar um backend

`CMakeLists.txt` aceita `-DTINER_BACKEND=cuda|rocm|vulkan|metal`. Hoje a macro
correspondente (`TN_BACKEND_CUDA`, ...) é definida e o `tn_backend_name()`
reflete a escolha, mas o GEMM ainda é o de CPU (`src/backend_cpu.c`). Para
ativar um backend real:

1. Implemente os kernels em um arquivo deste diretório (templates abaixo).
2. No `CMakeLists.txt`, troque `src/backend_cpu.c` pelo arquivo do backend
   quando a opção estiver ativa e linke a runtime correspondente.

| Backend | Onde                                   | Estado |
|---------|----------------------------------------|--------|
| CUDA    | `src/backend_cuda.cu`                  | **implementado** — `-DTINER_BACKEND=cuda` (forward+backward) |
| Vulkan  | `src/backend_vulkan.c` + `src/shaders/gemm.comp` | **implementado** — `-DTINER_BACKEND=vulkan` (GEMMs; `atb` na CPU) |
| ROCm    | `backends_gpu/backend_rocm.cpp`        | template (kernel tiled completo) |
| Metal   | `backends_gpu/backend_metal.txt`       | esqueleto (.metal + Obj-C)       |

CUDA e Vulkan já são ligados pelo CMake (ver [docs/GPU.md](../docs/GPU.md)). ROCm
e Metal seguem como pontos de extensão: implemente `tn_<x>_init` /
`tn_<x>_gemm_bias` / `tn_<x>_gemm_atb` (retornando 1/0, ver
`src/backend_internal.h`), adicione os hooks no dispatcher `src/backend.c` e a
fonte no `CMakeLists.txt`. Nunca aborte — devolva 0 para o fallback de CPU agir.

A regra de ouro: o resultado de cada backend deve casar com o
`src/backend_cpu.c` (use o `--gradcheck` do `tiner-train` como teste de
regressão numérica).
