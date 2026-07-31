# Treino e inferência em GPU

## RX 9060 XT 16 GB — caminho otimizado

O backend ROCm usa `hipBLASLt` com planos persistentes por shape, pesos FP16,
gradientes FP32 e Adam8. O motor funde as sequências em microbatches reais,
recomputa ativações por camada para caber na VRAM e executa o backward da
atenção sem `atomicAdd` em `dK/dV`.

Receita medida nesta máquina (`xl15`, 1.452.076.032 parâmetros):

```bat
benchmark-rx9060xt-1.5b.bat
```

Resultado sustentado em 10 passos: aproximadamente **1.003–1.012 tokens/s**
após aquecimento, **4,05–4,08 s/passo**, **8,74–8,81 TFLOP/s** e
**13,30/15,92 GB** de VRAM. A receita usa `seq=128`, `batch=32` e
`microbatch=32`, mantendo 4.096 tokens por passo.

Para contexto 512, use `batch=8` e `microbatch=8`; o custo quadrático da atenção
reduz a taxa para aproximadamente 640 tokens/s. A estratégia recomendada é
treinar a maior parte dos tokens em contexto 128 e fazer uma fase final menor
em contexto 512.

O CLI exibe tempo por passo, tokens/s, TFLOP/s e ETA. `--no-save` evita que
benchmarks sejam contaminados pelo download e pela gravação do checkpoint.

## Como a aceleração funciona

Toda a matemática pesada do tiner passa por três primitivas do backend
(`include/tiner/backend.h`):

| Primitiva | Uso | Onde |
|-----------|-----|------|
| `tn_gemm` / `tn_gemm_bias` | QKV, proj. de atenção, FC1, FC2, logits | forward **e** backward (entrada) |
| `tn_gemm_atb` (`C += Aᵀ·B`) | gradiente dos pesos | backward |

> **Importante:** o backward (gradiente de pesos via `tn_gemm_atb` e de entrada
> via `tn_gemm` com transB) também passa pelo backend. Por isso um backend de GPU
> acelera o **treino inteiro**, não só a inferência. (Isso foi um refactor
> recente — antes o backward era CPU puro e single-thread.)

Operações elementwise/atenção/layernorm seguem na CPU; os GEMMs dominam o custo.

## Estado nesta máquina

| Recurso | Estado |
|---------|--------|
| GPU + driver | ✅ RTX 2060 (6 GB), driver OK (`nvidia-smi`) |
| Vulkan runtime + GPU visível | ✅ (`vulkaninfo` enxerga a RTX 2060) |
| **CUDA Toolkit** (nvcc, cudart) | ❌ não instalado de verdade |
| **Compilador de shader** (glslc) | ❌ ausente |

Ou seja: **o hardware está pronto, mas falta o toolkit/SDK para *compilar* o
kernel**. Instale um dos dois (instruções abaixo) e o backend liga.

## Opção A — CUDA (recomendado para NVIDIA)

Backend real em `src/backend_cuda.cu` (sem dependência de cuBLAS — só `cudart`),
com otimizações genéricas para qualquer GPU NVIDIA:

- **Tiling 16×16 em `__shared__`**: cada elemento de A/B é lido da memória global
  uma vez por tile (≈16× menos tráfego global) — o grande ganho vs. o kernel
  ingênuo. Um único kernel parametrizado por template (`k_gemm<TA,TB,ACC>`) cobre
  os 3 padrões (forward, gradiente de entrada com `transB`, gradiente de pesos
  `Aᵀ·B`).
- **Memória de device persistente**: buffers reutilizados entre chamadas, crescem
  com folga de 1,5× (amortiza realocações conforme T/V variam), contexto criado
  uma vez.

A **lógica do kernel tiled** (incluindo o zero-fill de borda em tamanhos não
múltiplos de 16) está validada contra a CPU sem GPU (`tests/test_cuda_logic.c`,
15/15 ✅). Falta só compilar com `nvcc` e validar o plumbing com `--gradcheck`.

> Evoluções possíveis: *register blocking* (cada thread computa um bloco 4×4 →
> mais FLOP/byte), memória de host *pinned* para H2D/D2H mais rápido. O tiling já
> entrega o maior salto sobre o kernel ingênuo.

### Reduzindo H2D/D2H — pesos residentes (Stage A, feito)

Cada peso ficava sendo re-enviado para o device a cada GEMM, a cada sequência do
batch, a cada passo. Agora o otimizador **registra os pesos como residentes na
GPU** (`tn_backend_register_weight`); eles são enviados uma vez e re-enviados só
quando mudam (`tn_backend_weights_changed` após o passo do AdamW). O GEMM usa a
cópia no device e pula o H2D do peso.

- **Correção** validada de forma forte: a trajetória de loss na GPU é **idêntica
  bit a bit** à da CPU (mesmo seed) — o cache nunca serve peso velho.
- **Ganho**: ~8% no modelo `tiny` (A/B com `TINER_NO_RESIDENT=1`). Modesto **de
  propósito honesto**: num modelo minúsculo o gargalo não é a banda dos pesos
  (~600 KB), e sim a latência de lançamento de kernel + o vai-e-vem das
  **ativações** por GEMM. Em modelos maiores o ganho cresce.

### Motor on-GPU — ativações residentes (Stage B, feito)

`src/gpu_engine.cu` roda **todo o forward+backward+AdamW no device**: embedding,
RMSNorm, RoPE, **flash-attention (fwd e bwd)**, SwiGLU, residual, cross-entropy,
gradientes de peso e o passo do AdamW com gradient clipping — tudo com kernels
CUDA. Pesos, estados do Adam (m,v) e ativações ficam **residentes**: só os tokens
entram e a loss sai. O H2D/D2H por GEMM desaparece.

- **Correção**: a trajetória de loss na GPU é **idêntica bit a bit** à da CPU
  (mesmo seed). Validado op a op (`tests/test_gpu_ops.cu`), forward
  (`gpu-forward-check`, diff 1e-6) e backward (`gpu-backward-check`, grad rel 7e-7).
- **Desempenho** (modelo `tiny`, 100 passos): GPU on-device **35 s** vs CPU-12t
  **137 s** (~3,9×), e ~1,6× sobre o GPU com transferências por GEMM.
- **GEMM via cuBLAS** (truque row-major↔column-major): os GEMMs usam `cublasSgemm`;
  a loss continua **idêntica bit a bit** à CPU. GPU a **99%** de utilização.
- **Flash-attention paralelizado**: 1 **bloco** por (cabeça,query) e 1 **thread**
  por dimensão `hd` (produto interno via redução em shared, acumulador em
  registrador — sem o array local que vazava). Lançado com `blockDim = hd`.
  Validado (fwd/bwd batem com a CPU) e **~2,7× no tempo de passo** — tornou o
  `base` (34,5M) treinável a ~1 s/passo na 2060.
- **`|g|` (norma do gradiente)** é devolvido pelo motor (`tn_cu_train_step` →
  `out_gnorm`) e exibido no treino — não é mais 0.
- **Integração backend-agnóstica**: `tn_backend_train_begin/step/sync/end`
  (`backend.h`). O CUDA assume o treino; **CPU e futuros ROCm/Vulkan/Metal** caem
  no caminho de referência. O `tiner-train` usa o motor automaticamente no build
  CUDA (imprime "treino on-device: motor cuda").

> **Runtime**: o build CUDA usa cuBLAS dinâmico — `cublas64_*.dll` precisa estar
> no PATH (fica em `CUDA/v13.3/bin/x64`). Sem isso o exe não inicia.

1. Instale o **CUDA Toolkit 12.x/13.x** (inclui `nvcc` e `cudart`) + a integração
   do Visual Studio (vem com o toolkit quando o VS está presente).
2. Build (gerador Visual Studio). No Windows o MSBuild precisa de `CUDA_PATH` e do
   toolset CUDA — sem isso o CMake reporta "CUDA compiler NOTFOUND":
   ```bash
   # ajuste a versão (aqui v13.3)
   export CUDA_PATH='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3'
   export CUDA_PATH_V13_3="$CUDA_PATH"
   export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/bin:$PATH"
   cmake -S . -B build-cuda -DTINER_BACKEND=cuda -T cuda=13.3
   cmake --build build-cuda --config Release -j
   ```
   O CMake compila `backend_cuda.cu` com `sm_75` (RTX 20xx) e define `TN_CUDA_KERNEL`.
3. **Valide** contra a CPU:
   ```bash
   build-cuda/Release/tiner-train data/corpus.txt --gradcheck
   # -> "OK: backward consistente"  (verificado: erro 2.07e-4 na RTX 2060)
   ```
4. Treine na GPU (confirme com `nvidia-smi` que o processo aparece usando a GPU):
   ```bash
   build-cuda/Release/tiner-train data/corpus16.txt --out modelo --size tiny \
     --vocab 2048 --seq 128 --batch 32 --steps 20000
   ```

**Medição nesta máquina** (RTX 2060, `tiny`, 100 passos): GPU **50 s** vs CPU
12 threads **80 s** (~1,6×). O ganho é modesto porque o modelo é pequeno e o
gargalo vira a transferência H2D/D2H por GEMM (GPU ~20–36% de uso). Batches/modelos
maiores e a evolução "ativações residentes na GPU" aumentam bastante esse fator.

Se a GPU/driver falhar em runtime, o dispatcher cai para a CPU automaticamente
(imprime `cuda->cpu (...)`).

> Ajuste a arquitetura em `CMakeLists.txt` (`CUDA_ARCHITECTURES "75"`): 75=RTX20,
> 86=RTX30, 89=RTX40.

## Opção B — Vulkan (multiplataforma)

Backend real em `src/backend_vulkan.c` + `src/shaders/gemm.comp`. Acelera os
GEMMs de `tn_gemm`/`tn_gemm_bias` (forward inteiro + gradiente de entrada). O
gradiente de **pesos** (`tn_gemm_atb`) ainda não tem shader e usa a CPU — ou
seja, aceleração parcial do treino (forward 100%, backward ~metade).

1. Instale o **Vulkan SDK** (traz `glslc`/`glslangValidator`).
2. Build:
   ```bash
   cmake -S . -B build-vk -DTINER_BACKEND=vulkan
   cmake --build build-vk --config Release -j
   ```
3. Valide: `build-vk/tiner-train data/corpus.txt --gradcheck`.

Para treino 100% em Vulkan, falta adicionar um segundo shader (`Aᵀ·B`) e
`tn_vk_gemm_atb` — o ponto de extensão já está previsto no dispatcher.

## CPU multi-thread (sem GPU)

OpenMP vem ligado por padrão e agora paraleliza forward **e** backward. Controle
os threads com `OMP_NUM_THREADS` (esta máquina tem 12):

```bash
OMP_NUM_THREADS=12 build/tiner-train data/corpus16.txt --size tiny --steps 5000
```

Medição (modelo `tiny`, 40 passos): 1 thread = 64,9 s · 4 = 36,4 s · 12 = 31,3 s
(~2,1×). O ganho é sublinear porque as matrizes são pequenas (memory-bound) e há
overhead de fork/join em muitos GEMMs por passo — perfil em que a GPU rende bem.
Paralelizar no nível do *batch* (uma sequência por thread) escalaria melhor e é
uma evolução natural.

## Treino incremental (qualquer backend)

Use `--init PREFIX` para continuar de um checkpoint e treinar em blocos:

```bash
build/tiner-train data/corpus16.txt --out m --size tiny --vocab 2048 --steps 4000
build/tiner-train data/corpus16.txt --init m --out m --steps 4000   # continua
```
