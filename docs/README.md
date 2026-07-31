# Documentação do tiner

- [ARCHITECTURE.md](ARCHITECTURE.md) — desenho do pipeline (tokenizador,
  transformer, autograd, otimizador, KV-cache, DPO/SFT, backends e fallback).
- [CHAT.md](CHAT.md) — modo conversa: um modelo nano (137k params) que responde
  a saudações simples, e os gotchas resolvidos.
- [GPU.md](GPU.md) — treino/inferência em GPU (CUDA/Vulkan), CPU multi-thread,
  treino incremental e o estado do hardware.
- [TESTING.md](TESTING.md) — como rodar a suíte de testes e validar um backend.
- [TEST_REPORT.md](TEST_REPORT.md) — resultado da última execução (62/62 ✅).
- [smoke/smoke_report.pdf](smoke/smoke_report.pdf) — smoke test e2e da inferência
  em uso conversacional (qualidade das saídas). Gere com `bash tools/smoke_report.sh`.

Visão geral, build e uso das CLIs: ver o [README.md](../README.md) na raiz.
