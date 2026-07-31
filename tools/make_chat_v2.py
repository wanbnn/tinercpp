#!/usr/bin/env python3
# Monta o corpus de treino v2 (special tokens) do modelo right-sized.
#   - alpaca (data/chat_big.txt) convertido p/ <|user|>..<|assistant|>..<|eot|>
#   - knowledge_qa (cobertura ampla de fatos PT, já em formato marcador) UPWEIGHTED
#   - uma fração de prosa PT (fineweb+XLSum) p/ fluência/morfologia (sem marcadores)
# Saídas: data/train_v2.txt (treino) e data/tokmix_v2.txt (amostra p/ o tokenizador).
import json, os, random

random.seed(7)
MB = 1024 * 1024
FW = "datasets/fineweb-portuguese-100k/fineweb2_por_100k_classified.jsonl"
XL = "datasets/XLSum_portuguese/train_data.json"

def convert_alpaca(path):
    """'Usuário: q\\nAssistente: a\\n\\n' -> '<|user|>q<|assistant|>a<|eot|>\\n'"""
    with open(path, encoding="utf-8") as f:
        txt = f.read()
    blocks = txt.split("\n\n")
    out = []
    for blk in blocks:
        blk = blk.strip()
        if not blk.startswith("Usuário:") or "Assistente:" not in blk:
            continue
        u, a = blk.split("Assistente:", 1)
        u = u[len("Usuário:"):].strip()
        a = a.strip()
        if not u or not a or "<|" in u or "<|" in a:
            continue
        out.append(f"<|user|>{u}<|assistant|>{a}<|eot|>\n")
    return out

def stream_prose(path, field, budget, minlen):
    buf, w = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if w >= budget: break
            try: t = json.loads(line).get(field, "").strip()
            except Exception: continue
            if len(t) < minlen: continue
            buf.append(t); w += len(t) + 2
    return "\n\n".join(buf) + "\n\n"

alpaca = convert_alpaca("data/chat_big.txt")
with open("data/knowledge_qa.txt", encoding="utf-8") as f:
    know_blocks = [ln for ln in f if ln.strip()]
prose = stream_prose(FW, "text", 3 * MB, 120) + stream_prose(XL, "text", 2 * MB, 200)

KNOW_REPEAT = 50   # upweight: fatos são poucos -> precisam de redundância p/ fixar
know_big = know_blocks * KNOW_REPEAT
random.shuffle(know_big)

# treino: chat (alpaca + conhecimento) dominante + prosa p/ fluência
chat_part = alpaca + know_big
random.shuffle(chat_part)
with open("data/train_v2.txt", "w", encoding="utf-8") as o:
    o.write("".join(chat_part))
    o.write("\n\n")
    o.write(prose)               # prosa ao final (janelas aleatórias misturam tudo)

# amostra p/ treinar o tokenizador (PT + marcadores + dígitos)
with open("data/tokmix_v2.txt", "w", encoding="utf-8") as o:
    o.write("".join(alpaca[:4000]))
    o.write("".join(know_blocks))
    o.write(prose[: 3 * MB])

na = len("".join(alpaca)); nk = len("".join(know_big)); npz = len(prose)
print(f"alpaca: {len(alpaca)} turnos ({na/MB:.1f} MB)")
print(f"knowledge: {len(know_blocks)} pares x{KNOW_REPEAT} = {nk/MB:.1f} MB")
print(f"prosa: {npz/MB:.1f} MB")
tot = os.path.getsize("data/train_v2.txt") / MB
print(f"train_v2.txt: {tot:.1f} MB  (chat+fatos ~{100*(na+nk)/(na+nk+npz):.0f}%, prosa ~{100*npz/(na+nk+npz):.0f}%)")
print(f"tokmix_v2.txt: {os.path.getsize('data/tokmix_v2.txt')/MB:.1f} MB")
