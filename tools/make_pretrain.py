#!/usr/bin/env python3
# Monta um corpus combinado: prosa geral PT (fineweb, p/ fluência) + chat (alpaca).
# Uso: make_pretrain.py [fineweb_MB] [saida]
import json, sys, os

fw_mb = int(sys.argv[1]) if len(sys.argv) > 1 else 50
out    = sys.argv[2] if len(sys.argv) > 2 else "data/big_mix.txt"
budget = fw_mb * 1024 * 1024

FW  = "datasets/fineweb-portuguese-100k/fineweb2_por_100k_classified.jsonl"
ALP = "data/chat_big.txt"   # já extraído do alpaca (Usuário:/Assistente:)

written = 0
with open(out, "w", encoding="utf-8") as o:
    # 1) prosa geral (fineweb) até o orçamento
    with open(FW, encoding="utf-8") as f:
        for line in f:
            if written >= budget:
                break
            try:
                t = json.loads(line).get("text", "").strip()
            except Exception:
                continue
            if len(t) < 120:
                continue
            o.write(t + "\n\n")
            written += len(t) + 2
    fw_written = written
    # 2) corpus de chat (alpaca) — comportamento de assistente
    if os.path.exists(ALP):
        with open(ALP, encoding="utf-8") as a:
            data = a.read()
            o.write(data)
            written += len(data)
print(f"fineweb: {fw_written/1e6:.1f} MB | alpaca: {(written-fw_written)/1e6:.1f} MB | total: {written/1e6:.1f} MB -> {out}")
