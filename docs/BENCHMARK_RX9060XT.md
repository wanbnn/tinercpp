# Benchmark de treino — RX 9060 XT 16 GB

Data: 30/07/2026  
Backend: ROCm/HIP 6.4, `gfx1200`, hipBLASLt  
Modelo: `xl15`, vocab 8000, 1.452.076.032 parâmetros

## Receita de 1.000 tokens/s

```bat
benchmark-rx9060xt-1.5b.bat
```

Configuração: FP16 nos pesos/GEMMs, gradientes FP32, Adam8, sequência 128,
batch e microbatch 32. São 4.096 tokens por passo.

Resultado de dez passos:

| Passos considerados | Tokens/s | Tempo/passo | TFLOP/s |
|---|---:|---:|---:|
| Aquecimento, passo 0 | 989 | 4,14 s | 8,62 |
| Passos 1–9 | 1.003–1.012 | 4,05–4,08 s | 8,74–8,81 |

VRAM após alocação: 13,30 / 15,92 GB. Os 15 planos hipBLASLt foram usados em
5.730 chamadas, sem fallback para hipBLAS.

## Comparação

| Implementação/receita | Tokens/s aproximados |
|---|---:|
| Motor anterior, seq 512, batch acumulado sequencial | 45 |
| Microbatch 2 real | 124 |
| Backward de atenção sem atomics, seq 512 | 500–518 |
| Reuso de P/dS + redução otimizada, seq 512 | 632–641 |
| Currículo seq 128, batch/microbatch 32 | 1.003–1.012 |

O contexto 512 permanece disponível, mas mede aproximadamente 640 tokens/s
porque a atenção cresce quadraticamente com a sequência. Para maximizar
throughput, treine a maior parte dos tokens em contexto 128 e reserve uma fase
menor para contexto 512.

## Validação

- Forward GPU vs CPU com `head_dim=128`: maior diferença absoluta 1,252e-6.
- Backward GPU vs CPU com `head_dim=128`: pior erro relativo 7,311e-7.
- Loss CPU/GPU no teste de backward: 5,62172 em ambos.
- Trajetória de loss e norma de gradiente permaneceram finitas no benchmark.

