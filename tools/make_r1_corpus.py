#!/usr/bin/env python3
# Extrai uma fatia TRANSFERÍVEL do R1-Distill-SFT (raciocínio matemático, EN) e a
# embrulha no template de chat PT do tiner ("Usuário:/Assistente:").
#
# Ideia (pedida pelo usuário): o modelo aprende a CONVERSAR em português, mas
# absorve CONHECIMENTO independente da língua. A matemática do R1 (aritmética,
# álgebra simples) é em grande parte language-independent: os números e as
# operações são os mesmos; só a redação do enunciado é inglesa. Por isso:
#   - mantemos a instrução/scaffolding em PORTUGUÊS (ancora no comportamento PT);
#   - usamos o campo `solution` (conciso, com os passos + \boxed{}), NÃO o
#     `reannotated_assistant_content` (raciocínio <think> de ~5800 ch, longo
#     demais para ctx 512 e que inundaria o PT — a diluição que piorou o largeX);
#   - filtramos para problemas/soluções CURTOS (aritmética de banca escolar:
#     orca_math, gsm8k, cn_k12, synthetic_math), descartando olimpíadas/provas
#     longas cheias de LaTeX que não cabem num modelo minúsculo.
#
# Uso: make_r1_corpus.py <parquet> [saida] [max_rows]
import sys, re
import pyarrow.parquet as pq

src_path = sys.argv[1] if len(sys.argv) > 1 else \
    "datasets/R1-Distill-SFT/v0/train-00000-of-00003.parquet"
out_path = sys.argv[2] if len(sys.argv) > 2 else "data/r1_math_pt.txt"
max_rows = int(sys.argv[3]) if len(sys.argv) > 3 else 0   # 0 = todos os selecionados

# Instruções PT variadas — o enunciado em si fica em inglês (conhecimento), mas o
# pedido é em português, então o modelo associa "prompt PT -> raciocínio/resposta".
INSTR = [
    "Resolva o seguinte problema de matemática e explique o passo a passo.",
    "Calcule o resultado, mostrando o raciocínio.",
    "Resolva o problema abaixo.",
    "Resolva e explique a solução.",
    "Encontre a resposta para o problema a seguir.",
    "Resolva este exercício de matemática.",
]

def clean(s):
    s = (s or "").strip()
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s

t = pq.read_table(src_path, columns=["problem", "solution", "source"]).to_pylist()
n_in = len(t)

kept = 0
with open(out_path, "w", encoding="utf-8") as o:
    for i, r in enumerate(t):
        p = clean(r["problem"]); s = clean(r["solution"])
        # transferível: curto o bastante p/ ctx 512, sem quebrar o template
        if not (8 <= len(p) <= 400 and 10 <= len(s) <= 700):
            continue
        if "Usuário" in p or "Assistente" in p or "Usuário" in s or "Assistente" in s:
            continue
        instr = INSTR[i % len(INSTR)]
        o.write(f"Usuário: {instr}\n{p}\nAssistente: {s}\n\n")
        kept += 1
        if max_rows and kept >= max_rows:
            break

import os
mb = os.path.getsize(out_path) / 1e6
print(f"r1: lidos {n_in} -> mantidos {kept} diálogos -> {out_path} ({mb:.1f} MB)")
