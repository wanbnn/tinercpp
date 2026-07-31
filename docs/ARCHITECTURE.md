# Arquitetura do tiner

Pipeline completo de predição de próximo token em C11, sem dependências externas
(exceto a runtime do backend de GPU, quando escolhido). Tudo em `float32`.

## Fluxo de dados

```
texto ──► tokenizador BPE ──► ids ──► modelo (forward) ──► logits ──► amostragem ──► próximo token
                                          │
                                          ├─ cross-entropy ──► dlogits ──► backward ──► grads ──► AdamW
                                          └─ (inferência) decode incremental com KV-cache
```

## Componentes

### Tokenizador (`src/tokenizer.c`)
BPE byte-level. Vocabulário = 256 bytes + 4 especiais (`PAD/BOS/EOS/UNK`) +
merges aprendidos. Treino: conta pares adjacentes num mapa aberto `u64→int`,
funde o mais frequente, repete até o vocab alvo. Encode aplica os merges por
rank (segmentado por `\n` para custo baixo). Decode expande cada id em bytes.

### Modelo (`src/model.c`)
Transformer decoder-only, pré-norm, com blocos modernos (estilo LLaMA):

```
x = tok_emb[token]                       # posição via RoPE (sem pos_emb)
para cada camada L:
    x = x + AttnProj( GQA( RoPE(Q,K), RMSNorm(x) ) )
    x = x + SwiGLU( RMSNorm(x) )         # (Swish(x·W1) * (x·W3)) · W2
logits = RMSNorm(x) · tok_embᵀ           # pesos atados
```

- **RMSNorm** (sem média nem bias) no lugar de LayerNorm — mais barato.
- **RoPE** (rotary position embeddings) aplicado a Q,K — sem tabela de posições.
- **SwiGLU** no MLP (gate W1 + up W3 + down W2) — melhor qualidade/param.
- **GQA** (grouped-query attention): `n_kv_heads` < `n_heads`; K/V compartilhados
  por grupos de cabeças de query — reduz o KV-cache e a projeção K/V.
- **Atenção flash (softmax online)**: o forward não materializa a matriz T×T de
  scores — usa softmax incremental e guarda só o `logsumexp` por (cabeça, query)
  em `lse[nq*T]`. O backward recomputa os scores. Memória **O(T) em vez de
  O(T²)**: ctx 144k cai de ~332 GB/camada para ~2,3 MB/camada. Resultado idêntico
  ao softmax clássico (validado por gradcheck e por paridade com o decode).
- Self-attention causal com softmax estável; cada bloco é validável por gradcheck.

### Presets

| preset | d_model | camadas | heads (q/kv) | d_ff | ctx | params (vocab típico) |
|--------|---------|---------|--------------|------|-----|------------------------|
| `nano` | 64  | 2 | 2/1 | 256  | 64   | ~137k |
| `tiny` | 128 | 4 | 4/2 | 512  | 128  | ~1M |
| `small`| 256 | 6 | 8/2 | 1024 | 512  | ~7M (vocab 4k) |
| `base` | 512 | 8 | 8/2 | 2048 | 1024 | ~30M (vocab 8k) |
- **Autograd manual**: o forward cacheia ativações por camada; o backward
  percorre na ordem inversa com as derivadas escritas à mão de cada operação
  (atenção, softmax, GELU tanh, LayerNorm, lineares, embeddings).
- **Forward e backward roteados pelo backend**: os GEMMs do forward usam
  `tn_gemm`/`tn_gemm_bias`; no backward, o gradiente de entrada usa `tn_gemm`
  (transB) e o gradiente de pesos usa `tn_gemm_atb` (`C += Aᵀ·B`). Assim um
  backend de GPU acelera o **treino inteiro**, e o OpenMP paraleliza o backward
  na CPU. Ver [GPU.md](GPU.md).
- `B=1` por forward; o batch é feito por **acúmulo de gradiente** (RAM mínima).
- Convenção: `tn_model_backward` **acumula** em `.g`; zere com
  `tn_model_zero_grad` antes de cada passo.

### Otimizador (`src/optim.c`)
AdamW com *decoupled weight decay*, *bias correction* e *gradient clipping* por
norma global. Momentos `m`/`v` num bloco contíguo paralelo aos tensores.

### Inferência (`src/sample.c`, KV-cache em `src/model.c`)
- Amostragem: temperatura, top-k, top-p (nucleus) e penalidade de repetição.
- **KV-cache**: `tn_model_decode_step` processa **um** token reusando os K/V já
  calculados (custo O(ctx) por token). `tiner-infer` usa prefill incremental +
  janela deslizante. Validado **bit a bit** contra o forward completo.

### RLHF / Alinhamento (`src/rlhf.c`)
**DPO** (Direct Preference Optimization): sobre pares (chosen, rejected) com uma
cópia congelada do modelo como referência.

```
s    = β · [ (logπ_chosen − logπ_ref_chosen) − (logπ_rejected − logπ_ref_rejected) ]
loss = −log σ(s)
```

O gradiente de `loss` vira `dlogits = coef · (onehot − softmax)` por posição e é
propagado pelo **mesmo** backward do pré-treino. Também há SFT (fine-tuning
supervisionado), que reusa o laço de treino.

## Backends e fallback (`src/backend*.c`)

Toda a matemática pesada passa por `tn_gemm`/`tn_gemm_bias`/`tn_gemm_atb`. A
seleção é em build (`-DTINER_BACKEND=cpu|cuda|rocm|vulkan|metal`), mas a
resolução é em **runtime**:

```
              ┌───────────────────────────┐
 tn_gemm ───► │  backend.c (dispatcher)   │
              │  1ª chamada: tn_<gpu>_init │──ok──► usa GPU (ex.: tn_vk_gemm_bias)
              │  falhou? ───────────────── │──não─► tn_cpu_gemm_bias (sempre compilado)
              └───────────────────────────┘
```

- `src/backend_cpu.c` — kernel de CPU (`tn_cpu_gemm_bias`), **sempre** compilado;
  é o fallback. OpenMP opcional (`-DTN_OPENMP`, ligado por padrão).
- `src/backend.c` — dispatcher público + lógica de fallback. `tn_backend_name()`
  reflete o estado real (`vulkan`, `vulkan->cpu (init falhou)`, ...).
- `src/backend_cuda.cu` — backend CUDA real (kernels row-major, só `cudart`);
  acelera forward e backward. Compilado com `nvcc` quando `-DTINER_BACKEND=cuda`.
- `src/backend_vulkan.c` + `src/shaders/gemm.comp` — backend Vulkan real (compute
  shader → SPIR-V embutido pelo CMake). Acelera os GEMMs; o `tn_gemm_atb` ainda
  cai na CPU. Funções retornam sucesso/fracasso, nunca abortam.
- `src/backend_internal.h` — contrato `init`/`gemm` que um novo backend implementa.
- `backends_gpu/` — templates de ROCm/Metal (pontos de extensão).

**Regra de ouro:** todo backend deve casar numericamente com a CPU; o
`tiner-train --gradcheck` é o teste de regressão.

## Layout de arquivos

```
include/tiner/   API pública (config, backend, tokenizer, model, optim, sample, rlhf)
src/             implementação + backend_internal.h + shaders/
tools/           CLIs (train, infer, tokenizer, rlhf) + extract_corpus.py
tests/           suíte de testes (run_e2e.sh + test_*.c)
docs/            esta documentação + relatório de testes
backends_gpu/    templates de kernels de GPU
```

## Formatos de arquivo

- **Modelo (`.tnm`)**: magic + config (6 ints) + arrays `float32` na ordem
  determinística dos tensores.
- **Tokenizador (`.tok`)**: magic + nº de merges + pares `(a,b)` de cada merge.
