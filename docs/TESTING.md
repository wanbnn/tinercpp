# Como testar o tiner

## Suíte completa (recomendado)

```bash
bash tests/run_e2e.sh
```

O harness, da raiz do projeto:
1. recompila a biblioteca e os 4 executáveis (`build.sh`);
2. compila a suíte de testes C (`tests/*.c`) numa `tests/bin/libtiner.a`;
3. roda testes unitários (paridade KV-cache, save/load, tokenizador, fallback);
4. roda testes ponta a ponta das CLIs (gradcheck, treino, inferência, DPO, SFT);
5. imprime `TOTAL: X passaram, Y falharam` e sai com código ≠ 0 se algo falhar.

Saída de referência: [`TEST_REPORT.md`](TEST_REPORT.md).

## Testes individuais

```bash
# gradiente numérico (valida o backward manual)
build/tiner-train data/corpus.txt --gradcheck

# paridade KV-cache vs forward completo
gcc -O2 -Iinclude -o tests/bin/test_kv tests/test_kv_parity.c \
    src/util.c src/backend.c src/backend_cpu.c src/model.c -lm && tests/bin/test_kv

# fallback do dispatcher (simula a GPU falhando/funcionando)
gcc -O2 -Iinclude -Isrc -DTN_BACKEND_VULKAN -o tests/bin/test_fb \
    tests/test_fallback.c src/backend.c src/backend_cpu.c -lm
tests/bin/test_fb 0 0   # init falha   -> CPU
tests/bin/test_fb 1 0   # gemm falha   -> CPU
tests/bin/test_fb 1 1   # GPU ok       -> GPU
```

## O que cada arquivo de teste cobre

| Arquivo | Cobertura |
|---------|-----------|
| `tests/test_kv_parity.c`  | KV-cache idêntico ao forward completo |
| `tests/test_saveload.c`   | save/load e clone preservam pesos/logits |
| `tests/test_tokenizer.c`  | roundtrip (UTF-8/vazio/linhas), determinismo, persistência |
| `tests/test_fallback.c`   | dispatcher cai para CPU quando a GPU falha |
| `tests/run_e2e.sh`        | orquestra tudo + E2E das CLIs |

## Validar um backend de GPU

Num build de GPU (ex.: `-DTINER_BACKEND=vulkan`), o teste de regressão é o
**gradcheck**: o backward usa os mesmos GEMMs do forward, então se o kernel da
GPU divergir da CPU o erro relativo dispara.

```bash
cmake -S . -B build-vk -DTINER_BACKEND=vulkan
cmake --build build-vk --config Release -j
build-vk/tiner-train data/corpus.txt --gradcheck   # deve dar "OK: backward consistente"
```

Se a GPU/driver não estiver disponível, o dispatcher imprime
`backend ... indisponivel; usando CPU` e o teste roda na CPU — sem crash.
