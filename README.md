# tinercpp

`tinercpp` é um motor experimental de transformers decoder-only escrito em
C/C++ com forward, backward e otimizador implementados manualmente. O projeto
roda em CPU e possui um caminho de treinamento integral em GPU para CUDA e
HIP/ROCm.

O foco atual é explorar treinamento eficiente em hardware de consumo, com
atenção causal, GQA, RoPE, RMSNorm, SwiGLU, KV-cache e kernels especializados.

## Destaques

- Transformer decoder-only com GQA, RoPE, RMSNorm e SwiGLU.
- Tokenizador BPE byte-level próprio.
- Forward e backward manuais, comparados numericamente com a CPU.
- Treino on-device: pesos, gradientes, ativações e Adam permanecem na GPU.
- Backend CPU com OpenMP.
- Backend CUDA.
- Backend HIP/ROCm reutilizando o motor CUDA através de uma camada de
  compatibilidade.
- hipBLASLt com planos persistentes por formato de matriz.
- Microbatch GPU real e activation checkpointing.
- Backward de atenção sem atomics em `dK/dV`.
- Adam8, pesos FP16, gradientes FP32 e arredondamento estocástico.
- Métricas de tempo por passo, tokens/s, TFLOP/s e ETA.
- Inferência incremental com KV-cache.

## Benchmark na RX 9060 XT

Configuração validada:

- GPU: AMD Radeon RX 9060 XT 16 GB, `gfx1200`.
- Backend: HIP/ROCm 6.4 + hipBLASLt.
- Modelo `xl15`: 1.452.076.032 parâmetros.
- Sequência 128, batch/microbatch 32.
- 4.096 tokens por passo.

Resultado sustentado após aquecimento:

| Métrica | Resultado |
|---|---:|
| Throughput | 1.003–1.012 tokens/s |
| Tempo por passo | 4,05–4,08 s |
| Compute estimado | 8,74–8,81 TFLOP/s |
| VRAM | 13,30 / 15,92 GB |

O contexto 512 atinge aproximadamente 640 tokens/s devido ao custo quadrático
da atenção. Veja [o relatório completo](docs/BENCHMARK_RX9060XT.md).

> O benchmark mede o motor de pré-treino. O preset `xl15` não inclui pesos
> pré-treinados. Suporte a importação de checkpoints e LoRA está em evolução.

## Estrutura

```text
include/tiner/   API pública
src/             modelo, tokenizer, otimizador e backends
src/hip_shim/    compatibilidade CUDA → HIP
tools/           CLIs de treino, inferência, tokenizer e RLHF
tests/           testes unitários e de paridade CPU/GPU
docs/            arquitetura, GPU, testes e benchmarks
cmake/           utilitários do build
```

Corpora, datasets, builds e checkpoints não fazem parte do repositório.
Consulte [data/README.md](data/README.md).

## Build CPU

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTINER_BACKEND=cpu
cmake --build build --config Release -j
```

OpenMP é habilitado por padrão quando disponível:

```bash
cmake -S . -B build -DTINER_BACKEND=cpu -DTINER_OPENMP=OFF
```

No Windows também é possível usar:

```powershell
.\build.bat
```

## Build HIP/ROCm no Windows

Requisitos usados no ambiente de referência:

- AMD HIP SDK/ROCm 6.4.
- Visual Studio com toolset C++.
- CMake e Ninja.
- GPU AMD compatível com o target configurado.

Para a RX 9060 XT:

```powershell
.\build-rocm.bat
```

O comando equivalente é:

```powershell
cmake -S . -B build-rocm -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DTINER_BACKEND=rocm `
  -DTINER_OPENMP=OFF `
  -DTINER_HIP_ARCH=gfx1200

cmake --build build-rocm -j
```

Os caminhos locais do HIP SDK e do Visual Studio usados pelo script podem ser
ajustados em [build-rocm.bat](build-rocm.bat).

## Treinamento

Exemplo pequeno:

```powershell
.\build-rocm\tiner-train.exe data\corpus.txt `
  --size tiny --vocab 2048 `
  --seq 128 --batch 16 `
  --precision fp16 `
  --steps 1000 --out build\modelo
```

Opções relevantes:

```text
--size          nano|tiny|small|base|large|xl|xl15
--precision     fp32|fp16|fp16w
--seq           comprimento da sequência
--batch         sequências por passo
--microbatch    sequências simultâneas na GPU; 0 escolhe automaticamente
--steps         passos de otimização
--save-every    intervalo de checkpoints
--log-every     intervalo das métricas
--no-save       benchmark sem gravar checkpoint
--describe      exibe parâmetros e estimativa de memória
```

Para reproduzir o benchmark de 1,5B, coloque localmente o corpus
`data/train_v4.txt` e o tokenizer `build/v4.tok`, então execute:

```powershell
.\benchmark-rx9060xt-1.5b.bat
```

O benchmark usa `--no-save` e não altera checkpoints.

## Inferência

```powershell
.\build-rocm\tiner-infer.exe build\modelo `
  --prompt "Olá, como posso ajudar?" `
  --n 128 --temp 0.7 --topk 40
```

Também há uma interface de chat:

```powershell
.\build-rocm\tiner-chat.exe build\modelo
```

## Validação

Paridade forward e backward CPU/GPU:

```powershell
.\build-rocm\gpu-forward-check.exe
.\build-rocm\gpu-backward-check.exe
```

Resultados medidos com `head_dim=128`, igual ao preset `xl15`:

- Forward: maior diferença absoluta de aproximadamente `1,25e-6`.
- Backward: pior erro relativo por tensor de aproximadamente `7,31e-7`.

Testes CPU/E2E:

```bash
bash tests/run_e2e.sh
```

## Documentação

- [Arquitetura](docs/ARCHITECTURE.md)
- [Treino em GPU](docs/GPU.md)
- [Benchmark RX 9060 XT](docs/BENCHMARK_RX9060XT.md)
- [Testes](docs/TESTING.md)
- [Chat e inferência](docs/CHAT.md)

## Estado do projeto

Este é um projeto de pesquisa e aprendizado, não uma biblioteca de produção.
O formato de checkpoint e as APIs podem mudar. Para resultados úteis com
modelos grandes, o caminho recomendado é importar um checkpoint pré-treinado e
aplicar fine-tuning eficiente; essa integração ainda não está concluída.

## Licença

Ainda não há uma licença definida. Até que um arquivo `LICENSE` seja adicionado,
o código permanece sob os direitos autorais do autor.

