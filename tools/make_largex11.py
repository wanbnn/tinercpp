#!/usr/bin/env python3
# Monta os corpora do LargeX-1.1.
#
# Correção sobre o largeX (que PIOROU em fatos: prosa demais dilui Q&A):
#   - MENOS prosa geral (fineweb reduzido de 105MB -> ~40MB);
#   - MAIS Q&A / instrução: alpaca (PT, todos os tópicos) + R1 math (conhecimento
#     language-independent) entram com peso maior na mistura;
#   - XLSum (notícias) entra moderado (prosa factual + tarefas de resumo no SFT).
#
# Saídas:
#   data/largex11_tokmix.txt   ~ amostra BALANCEADA p/ treinar o tokenizador 16k
#                                (PT prosa + chat PT + math) -> merges p/ ambos
#   data/largex11_pretrain.txt   estágio-1 fluência/morfologia
#   data/largex11_sft.txt        estágio-2 chat (comportamento de assistente)
import json, os

FW  = "datasets/fineweb-portuguese-100k/fineweb2_por_100k_classified.jsonl"
XL  = "datasets/XLSum_portuguese/train_data.json"
ALP = "data/chat_big.txt"        # alpaca PT (Usuário:/Assistente:)
R1  = "data/r1_math_pt.txt"      # math R1 no template de chat (make_r1_corpus.py)

MB = 1024 * 1024

def jsonl_field(path, field, budget, minlen, sep="\n\n"):
    """Lê linhas JSON, devolve concatenação do campo até `budget` bytes."""
    buf = []; w = 0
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
            buf.append(t); w += len(t) + len(sep)
    return sep.join(buf) + sep, w

def readfile(path):
    with open(path, encoding="utf-8") as f:
        return f.read()

alp = readfile(ALP)
r1  = readfile(R1)

# ---------- 1) tokmix: amostra balanceada para o BPE (PT prosa + chat + math) ----------
fw_tok, _ = jsonl_field(FW, "text", 3 * MB, 120)
with open("data/largex11_tokmix.txt", "w", encoding="utf-8") as o:
    o.write(fw_tok)            # ~3MB prosa PT
    o.write(alp[: 2 * MB])     # ~2MB chat PT
    o.write(r1[: 3 * MB])      # ~3MB math (dígitos, símbolos, subpalavras EN)
print(f"tokmix: {os.path.getsize('data/largex11_tokmix.txt')/MB:.1f} MB")

# ---------- 2) pretrain: fluência (prosa reduzida) + Q&A (alpaca + r1) ----------
fw, fw_b = jsonl_field(FW, "text", 40 * MB, 120)      # prosa PT reduzida
xl, xl_b = jsonl_field(XL, "text", 25 * MB, 200)      # notícias PT
with open("data/largex11_pretrain.txt", "w", encoding="utf-8") as o:
    o.write(fw)
    o.write(xl)
    o.write(alp)
    o.write(r1)
tot = os.path.getsize("data/largex11_pretrain.txt") / MB
print(f"pretrain: fineweb {fw_b/MB:.0f} + XLSum {xl_b/MB:.0f} + alpaca {len(alp)/MB:.0f} "
      f"+ r1 {len(r1)/MB:.0f} = {tot:.0f} MB "
      f"(Q&A={'%.0f' % (100*(len(alp)+len(r1))/(tot*MB)*MB)}% do corpus)")

# ---------- 3) SFT: comportamento de assistente (alpaca + r1 math + resumos) ----------
sft_n = 12000
with open("data/largex11_sft.txt", "w", encoding="utf-8") as o:
    o.write(alp)               # chat PT geral (geografia, ciência, idioma, saudação)
    o.write(r1)                # math Q&A (conhecimento language-independent)
    cnt = 0                    # tarefas de sumarização (instrução -> resumo)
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
print(f"sft: alpaca + r1 math + {cnt} resumos = {os.path.getsize('data/largex11_sft.txt')/MB:.0f} MB")
