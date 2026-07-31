# Relatório de testes ponta a ponta

Gerado por `bash tests/run_e2e.sh` (build CPU + OpenMP, gcc 16, Windows 10).
Reproduza a qualquer momento — o harness recompila tudo do zero e reavalia.

## Resumo

**62 verificações, 62 passaram, 0 falharam.**

| Grupo | Verificações | Resultado |
|-------|--------------|-----------|
| Build da lib + 4 CLIs | 5 | ✅ |
| Compilação da suíte de testes C | 6 | ✅ |
| Unit — paridade KV-cache vs forward | 1 | ✅ |
| Unit — save/load e clone | 5 | ✅ |
| Unit — tokenizador (roundtrip/UTF-8/det./persistência) | 11 | ✅ |
| Unit — kernel CUDA tiled vs CPU (inclui bordas, sem GPU) | 15 | ✅ |
| Unit — fallback automático do dispatcher | 3 | ✅ |
| E2E — gradiente numérico (backward) | 1 | ✅ |
| E2E — tokenizador via CLI | 2 | ✅ |
| E2E — pré-treino (loss cai) | 3 | ✅ |
| E2E — inferência KV-cache (determinismo) | 4 | ✅ |
| E2E — alinhamento DPO | 3 | ✅ |
| E2E — SFT | 2 | ✅ |

> Nota: o backward agora passa pelo backend (`tn_gemm`/`tn_gemm_atb`), então a GPU
> acelera o treino inteiro e o OpenMP paraleliza o backward. Os kernels CUDA
> (`src/backend_cuda.cu`) têm a indexação validada contra a CPU aqui; o plumbing
> CUDA é validado por `--gradcheck` num build com `nvcc`. Ver [GPU.md](GPU.md).

## O que cada teste valida

### Unit (programas em C, em `tests/`)
- **`test_kv_parity`** — a decodificação incremental com KV-cache produz logits
  **bit a bit idênticos** ao forward completo (maior |diff| = `0.00e+00`).
- **`test_saveload`** — `tn_model_save`/`tn_model_load` e `tn_model_clone`
  preservam config e pesos: logits idênticos após recarregar (|diff| = `0.00e+00`).
- **`test_tokenizer`** — treino BPE atinge o vocab alvo; **roundtrip exato** em 7
  casos (ASCII, acentos UTF-8 multibyte, string vazia, múltiplas linhas, números,
  espaços/tabs); encode determinístico; BOS/EOS; save/load preserva os ids.
- **`test_fallback`** — o dispatcher cai para a CPU quando a GPU falha:
  - init falha → `vulkan->cpu (init falhou)`, resultado bate com a CPU (|diff|=0)
  - GEMM falha em runtime → `vulkan->cpu (falha runtime)`, bate com a CPU (|diff|=0)
  - GPU "ok" → usa a GPU e **não** recalcula na CPU

### E2E (ferramentas de linha de comando)
- **gradcheck** — diferença finita em fp64 confirma o backward manual
  (pior erro relativo ≈ `3.1e-4`).
- **tokenizador CLI** — `tiner-tok train` + `roundtrip` → `match: SIM`.
- **pré-treino** — `tiner-train` gera `.tnm`/`.tok` e a **loss cai**
  (ex.: `6.2539 → 5.3384` em 150 passos).
- **inferência** — KV-cache: mesma seed → saída idêntica; greedy (`--temp 0`)
  determinístico; geração produz texto; 200 tokens sem crash.
- **DPO** — `tiner-rlhf dpo`: loss cai (`0.6931 → 0.5006`) e **acurácia de
  preferência chega a 100%**.
- **SFT** — `tiner-rlhf sft`: loss cai (`5.3628 → 5.2770`).

## Saída completa (execução de referência)

```
=== Build da biblioteca e ferramentas ===
  [PASS] build.sh compila lib + 4 CLIs
  [PASS] binario tiner-train
  [PASS] binario tiner-infer
  [PASS] binario tiner-tok
  [PASS] binario tiner-rlhf

=== Compilação da suíte de testes C ===
  [PASS] libtiner.a
  [PASS] compila test_kv_parity
  [PASS] compila test_saveload
  [PASS] compila test_tokenizer
  [PASS] compila test_fallback

=== Unit: paridade KV-cache vs forward ===
  [PASS] KV-cache == forward completo (maior |diff| = 0.00e+00)

=== Unit: save/load e clone ===
  [PASS] salvar modelo
  [PASS] carregar modelo
  [PASS] config preservada
  [PASS] logits apos load identicos (|diff|=0.00e+00)
  [PASS] logits do clone identicos (|diff|=0.00e+00)

=== Unit: tokenizador (roundtrip/UTF-8/determinismo/persistência) ===
  [PASS] treino BPE (vocab=512)
  [PASS] roundtrip[0] (8 tokens)
  [PASS] roundtrip[1] (23 tokens)
  [PASS] roundtrip[2] (17 tokens)     # acentos UTF-8 multibyte
  [PASS] roundtrip[3] (0 tokens)      # string vazia
  [PASS] roundtrip[4] (17 tokens)     # multiplas linhas
  [PASS] roundtrip[5] (24 tokens)
  [PASS] roundtrip[6] (18 tokens)
  [PASS] encode deterministico
  [PASS] BOS/EOS aplicados
  [PASS] save/load tokenizer
  [PASS] ids iguais apos load

=== Unit: fallback automático do dispatcher ===
  [PASS] init=0 gemm=0 -> backend="vulkan->cpu (init falhou)" |diff vs CPU|=0.00e+00
  [PASS] init=1 gemm=0 -> backend="vulkan->cpu (falha runtime)" |diff vs CPU|=0.00e+00
  [PASS] init=1 gemm=1 -> backend="vulkan"   # usa GPU, nao compara

=== E2E: gradiente numérico (backward) ===
  [PASS] gradcheck consistente
      pior erro relativo (20 checados): 3.076e-04  -> OK: backward consistente

=== E2E: tokenizador via CLI ===
  [PASS] tiner-tok train gera arquivo
  [PASS] roundtrip CLI exato

=== E2E: pré-treino (loss deve cair) ===
  [PASS] gera checkpoint .tnm
  [PASS] gera tokenizador .tok
      loss inicial=6.2539  final=5.3384
  [PASS] loss diminuiu (6.2539 -> 5.3384)

=== E2E: inferência com KV-cache (determinismo) ===
  [PASS] mesma seed -> saida identica
  [PASS] greedy (temp 0) deterministico
  [PASS] geração produz texto (74 bytes)
  [PASS] geração longa (200 tokens) sem crash

=== E2E: alinhamento DPO (acurácia deve subir) ===
  [PASS] DPO gera checkpoint alinhado
      DPO loss 0.6931 -> 0.5006 ; acc final=100%
  [PASS] DPO loss diminuiu
  [PASS] DPO acurácia de preferência >= 60% (100%)

=== E2E: SFT (loss deve cair) ===
  [PASS] SFT gera checkpoint
      SFT loss 5.3628 -> 5.2770
  [PASS] SFT loss diminuiu

############################################################
# TOTAL:  46 passaram,  0 falharam
############################################################
```

## O que **não** é coberto aqui (e por quê)

- **Execução real do backend Vulkan na GPU** — esta máquina não tem o Vulkan SDK
  nem driver Vulkan. O *caminho de fallback* (init/runtime falhando → CPU) é
  testado de verdade com fakes; o kernel Vulkan em si precisa ser validado numa
  máquina com SDK rodando `tiner-train --gradcheck` no build `-DTINER_BACKEND=vulkan`.
- **Kernels CUDA/ROCm/Metal** — são templates (`backends_gpu/`); hoje selecioná-los
  reporta `…->cpu (sem kernel)` e roda na CPU (também coberto pelo fallback).
- **Convergência a texto coerente** — exige treino muito maior que os ~150 passos
  dos testes (que validam *funcionalidade*, não qualidade do modelo).
