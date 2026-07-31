#!/usr/bin/env python3
"""Extrai texto cru dos datasets para um .txt que o tiner-train consome.

Exemplos:
  python tools/extract_corpus.py datasets/fineweb-portuguese-100k/fineweb2_por_100k_classified.jsonl corpus.txt --field text --max-mb 8
  python tools/extract_corpus.py datasets/alpaca-gpt4-portuguese/alpaca-gpt4-portuguese.json corpus.txt --alpaca --max-mb 8
"""
import argparse, json, io, sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--field", default="text")
    ap.add_argument("--alpaca", action="store_true",
                    help="formato {conversations:[{from,value}]}")
    ap.add_argument("--max-mb", type=float, default=8.0)
    a = ap.parse_args()
    limit = int(a.max_mb * 1024 * 1024)
    written = 0
    with io.open(a.out, "w", encoding="utf-8") as o:
        if a.alpaca or a.inp.endswith(".json"):
            data = json.load(io.open(a.inp, encoding="utf-8"))
            for ex in data:
                if "conversations" in ex:
                    for turn in ex["conversations"]:
                        line = turn.get("value", "").strip()
                        if line: o.write(line + "\n")
                        written += len(line) + 1
                elif a.field in ex:
                    o.write(ex[a.field].strip() + "\n"); written += len(ex[a.field]) + 1
                if written >= limit: break
        else:  # jsonl
            for ln in io.open(a.inp, encoding="utf-8"):
                try: ex = json.loads(ln)
                except Exception: continue
                t = ex.get(a.field, "")
                if t: o.write(t.strip() + "\n"); written += len(t) + 1
                if written >= limit: break
    print("escrito %.2f MB em %s" % (written / 1024 / 1024, a.out))

if __name__ == "__main__":
    main()
