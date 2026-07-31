#!/usr/bin/env python3
# Corpus PT maior e mais diverso a partir de datasets públicos HF (locais):
#   fineweb-portuguese (prosa) + XLSum (notícias + resumos) + alpaca (chat).
# Gera:
#   data/pretrain_big.txt  -> fluência (estágio 1)
#   data/sft_big.txt       -> chat + sumarização (estágio 2 SFT)
import json, sys

FW  = "datasets/fineweb-portuguese-100k/fineweb2_por_100k_classified.jsonl"
XL  = "datasets/XLSum_portuguese/train_data.json"   # JSONL: title/summary/text
ALP = "data/chat_big.txt"

fw_mb = int(sys.argv[1]) if len(sys.argv) > 1 else 100
xl_mb = int(sys.argv[2]) if len(sys.argv) > 2 else 40
sft_n = int(sys.argv[3]) if len(sys.argv) > 3 else 12000   # tarefas de resumo p/ SFT

def stream_text(path, field, budget, minlen, o, sep="\n\n"):
    w = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if w >= budget:
                break
            try:
                t = json.loads(line).get(field, "").strip()
            except Exception:
                continue
            if len(t) < minlen:
                continue
            o.write(t + sep)
            w += len(t) + len(sep)
    return w

# ---- pré-treino (fluência): fineweb + XLSum prosa + alpaca ----
with open("data/pretrain_big.txt", "w", encoding="utf-8") as o:
    a = stream_text(FW, "text", fw_mb * 1024 * 1024, 120, o)
    b = stream_text(XL, "text", xl_mb * 1024 * 1024, 200, o)
    with open(ALP, encoding="utf-8") as f:
        d = f.read(); o.write(d); c = len(d)
print(f"pretrain_big.txt: fineweb {a/1e6:.0f}MB + XLSum {b/1e6:.0f}MB + alpaca {c/1e6:.0f}MB = {(a+b+c)/1e6:.0f}MB")

# ---- SFT (chat): alpaca + tarefas de sumarização (instrução -> resumo) ----
with open("data/sft_big.txt", "w", encoding="utf-8") as o:
    with open(ALP, encoding="utf-8") as f:
        o.write(f.read())
    cnt = 0
    with open(XL, encoding="utf-8") as f:
        for line in f:
            if cnt >= sft_n:
                break
            try:
                r = json.loads(line); t = r.get("text", "").strip(); s = r.get("summary", "").strip()
            except Exception:
                continue
            if len(t) < 200 or len(s) < 20:
                continue
            o.write(f"Usuário: Resuma a seguinte notícia.\n{t[:1200]}\nAssistente: {s}\n\n")
            cnt += 1
print(f"sft_big.txt: alpaca + {cnt} tarefas de sumarização")
