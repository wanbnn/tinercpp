# Modo conversa (chat)

Um modelo **`nano` de 137 mil parâmetros** (547 KB) conversa de forma coerente
num domínio estreito, em CPU, a poucos ms/token. A chave é a abordagem
**TinyStories**: dado simples e estreito torna um modelo minúsculo coerente.

## Receita

```bash
# 1) gera o corpus de diálogos simples (Usuário:/Assistente:)
python tools/make_chat_data.py data/chat_ptbr.txt 8000

# 2) treina (nano; 1 thread é MAIS RÁPIDO aqui — ver nota abaixo)
OMP_NUM_THREADS=1 build/tiner-train data/chat_ptbr.txt --out build/chat \
  --vocab 512 --size nano --seq 64 --batch 32 --steps 1200 --lr 5e-4

# 3) conversa
build/tiner-infer build/chat --chat --prompt "Olá, tudo bem?"
# 🤖 Olá! Estou bem, obrigado. Como posso ajudar?
```

Exemplos (greedy):

| Você | tiner |
|------|-------|
| Olá, tudo bem? | Olá! Estou bem, obrigado. Como posso ajudar? |
| Qual é o seu nome? | Sou o tiner, um assistente de conversa. O que você precisa? |
| Você pode me ajudar? | Posso sim! Conte o que você precisa. |
| Qual é a capital do Brasil? | A capital do Brasil é Brasília. |
| Tchau! | Até logo! Foi um prazer ajudar. |

Fora do domínio (ex.: "teoria da relatividade") o modelo responde de forma vazia
— é estreito de propósito. Para ampliar, basta enriquecer `make_chat_data.py`.

## Escalando com dados reais (alpaca-gpt4-portuguese)

Para um chat com muito mais tópicos, use o corpus de 49k conversas em português:

```bash
# corpus de chat a partir do alpaca (filtra respostas que cabem no ctx)
python tools/make_chat_corpus.py data/chat_big.txt 1200    # 37k diálogos, ~19 MB

# treina um modelo maior (small ~7M / base ~30M) — de preferência na GPU
build-cuda/Release/tiner-train data/chat_big.txt --out modelo --vocab 4000 \
  --size small --seq 256 --batch 16 --steps 8000 --lr 4e-4 --max-bytes 18000000

# conversa
build/tiner-infer modelo --chat --prompt "Explique o que é fotossíntese"
```

A **atenção flash** (memória O(T)) permite `ctx` grande sem estourar a RAM; os
presets `small`/`base` dão capacidade para respostas mais longas e variadas.
Expectativa honesta: numa RTX 2060 chega-se a um modelo **coerente porém
limitado** (10–50M params) — bem acima do nano, mas longe de LLaMA/GPT, que
exigem 1B+ params e milhares de horas de GPU. Use `--init` para treinar em blocos.

## Melhor qualidade no limite do hardware (receita LLaMA/TinyStories)

O lever #1 é **dado**, não tamanho. Com mais dados em português (`datasets/`), a
receita que dá o melhor modelo treinável numa RTX 2060 (`build/large_final`, 52M):

```bash
# 1) corpus combinado: prosa geral (fineweb, fluência) + chat (alpaca)
python tools/make_pretrain.py 50 data/big_mix.txt        # ~20M tokens (4x mais)

# 2) ESTÁGIO 1 — pré-treino de fluência (on-GPU)
tiner-train data/big_mix.txt --out build/large_s1 --size large --vocab 8000 \
  --seq 256 --batch 16 --steps 2000 --lr 4e-4 --save-every 1000 --max-bytes 75000000

# 3) ESTÁGIO 2 — SFT de chat (continua do estágio 1; afia o formato Usuário/Assistente)
tiner-train data/chat_big.txt --init build/large_s1 --out build/large_sft \
  --size large --seq 256 --batch 16 --steps 1000 --lr 2e-4 --max-bytes 18000000

# 4) DPO — alinhamento de estilo (SUAVE: beta alto evita mode collapse!)
python tools/make_prefs.py data/prefs.txt
tiner-rlhf dpo build/large_sft build/large_final data/prefs.txt \
  --steps 35 --beta 0.5 --lr 5e-6 --batch 4
```

Ganho vs o modelo anterior (`base_alpaca`): fatos corretos ("capital da França é
**Paris**", antes errava "Lisboa"), fluência melhor, saudações variadas. **Limite
honesto**: explicações abertas seguem fluentes-porém-incoerentes — é o teto de
~20M tokens (não do hardware). Mais qualidade = **mais/melhores dados**, não mais
parâmetros. **DPO agressivo** (beta baixo, loss→0) colapsa a diversidade; use
beta alto e poucos passos.

## Gotchas resolvidos (não-óbvios)

1. **BOS consistente**: o pré-treino codifica o corpus *sem* BOS; a inferência
   também não deve adicionar BOS (senão o 1º token vira lixo — token nunca visto).
2. **Fronteira de BPE no template**: terminar o prompt em `"Assistente:"` quebra
   a tokenização no meio de um merge. Solução: alimentar só `"Usuário: <texto>"`
   e deixar o modelo gerar `"\nAssistente: <resposta>"`; a resposta é extraída.
3. **`argv` no Windows é cp1252**: o modelo treina em UTF-8. `infer` converte o
   prompt cp1252→UTF-8 (`MultiByteToWideChar`/`WideCharToMultiByte`).
4. **OpenMP em modelo minúsculo é contraproducente**: com `nano`, 12 threads
   ficaram ~10× **mais lentos** que 1 thread — as matrizes (64×512) são pequenas
   demais e o overhead de fork/join (~1.440 regiões paralelas por passo) domina.
   Use `OMP_NUM_THREADS=1` para `nano`. (TODO: gatear o OpenMP por tamanho de M.)
5. **Seed aleatória na inferência**: sem `--seed`, o `tiner-infer` usa uma seed de
   alta resolução (`QueryPerformanceCounter`/`clock`), então execuções repetidas do
   **mesmo** prompt **variam**. Passe `--seed N` para saída determinística (útil em
   testes). Antes a seed era fixa → parecia "frase pronta", mas era só determinismo.
6. **`--chat` transmite token a token**: a resposta sai ao vivo (antes acumulava e
   imprimia no fim para extrair a fala do "Assistente:", o que parecia instantâneo).
