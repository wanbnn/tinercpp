#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Constrói um corpus de chat (formato Usuário:/Assistente:) a partir do
alpaca-gpt4-portuguese (49k pares) + as saudações sintéticas simples.

Uso:
  python tools/make_chat_corpus.py data/chat_big.txt [max_resp_chars]
    max_resp_chars: filtra respostas longas demais (0 = sem filtro).
"""
import sys, json, io, os, random

def load_alpaca(path):
    data = json.load(io.open(path, encoding="utf-8"))
    out = []
    for ex in data:
        c = ex.get("conversations", [])
        if len(c) == 2 and c[0].get("from") == "human" and c[1].get("from") == "gpt":
            h = c[0]["value"].strip()
            g = c[1]["value"].strip()
            if h and g:
                out.append((h, g))
    return out

def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "data/chat_big.txt"
    max_resp = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    rng = random.Random(7)

    pairs = load_alpaca("datasets/alpaca-gpt4-portuguese/alpaca-gpt4-portuguese.json")
    if max_resp > 0:
        pairs = [(h, g) for (h, g) in pairs if len(g) <= max_resp]
    print("alpaca: %d pares (filtro resp<=%s)" % (len(pairs), max_resp or "inf"))

    # saudações sintéticas (mantém o modelo afiado no básico) — repetidas p/ peso
    synth = []
    if os.path.exists("data/chat_ptbr.txt"):
        synth = [open("data/chat_ptbr.txt", encoding="utf-8").read()]

    blocks = ["Usuário: %s\nAssistente: %s\n" % (h, g) for (h, g) in pairs]
    rng.shuffle(blocks)
    text = "\n".join(blocks)
    if synth:
        text = synth[0] + "\n" + text   # saudações no começo

    with io.open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    mb = len(text.encode("utf-8")) / 1024 / 1024
    print("escrito %s: %.1f MB (%d diálogos alpaca + saudações)" % (out_path, mb, len(blocks)))

if __name__ == "__main__":
    main()
