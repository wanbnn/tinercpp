#!/usr/bin/env python3
# Pipeline de treino PADRONIZADO em ShareGPT -> formato marcador (special tokens).
#
# ShareGPT canônico: lista de {conversations:[{from:'human'|'gpt'|'system', value}]}.
# Mapeamento de papéis -> tokens atômicos, com <|eot|> ao FIM DE CADA TURNO (estilo
# ChatML), e um system prompt de persona consistente:
#   <|system|>{SYS}<|eot|><|user|>{u}<|eot|><|assistant|>{a}<|eot|>
#
# Rebalanceado contra a DECOREBA (feedback do usuário: respostas pareciam decoradas):
#   - alpaca PT (49.969 instruções DIVERSAS, ShareGPT nativo) = backbone DOMINANTE
#     -> ensina a SEGUIR o pedido, não a decorar;
#   - math-portuguese (problema/solução EM PT, níveis fáceis) -> raciocínio PT real;
#   - knowledge_qa (cobertura de fatos) com peso MODESTO (x12, não x50) -> fatos
#     presentes sem virar rote;
#   - prosa leve p/ fluência.
import json, os, re, random, sys

random.seed(7)
MB = 1024 * 1024
# parâmetros (v3 = defaults): build_sharegpt.py [suffix] [know_repeat] [alpaca_cap] [prose_mb]
SUFFIX     = sys.argv[1] if len(sys.argv) > 1 else "v3"
KNOW_REPEAT = int(sys.argv[2]) if len(sys.argv) > 2 else 12
ALPACA_CAP = int(sys.argv[3]) if len(sys.argv) > 3 else 0      # 0 = todos
PROSE_MB   = int(sys.argv[4]) if len(sys.argv) > 4 else 4
SYS = "Você é o tiner, um assistente prestativo que responde em português de forma clara."
ROLE = {"human": "user", "user": "user", "gpt": "assistant",
        "assistant": "assistant", "system": "system"}

def emit(turns, with_sys=True):
    """turns: [(role, text)] -> string no formato marcador (ChatML)."""
    parts = []
    if with_sys:
        parts.append(f"<|system|>{SYS}<|eot|>")
    for role, text in turns:
        text = text.strip()
        if not text or "<|" in text:   # nunca deixa marcador vazar do conteúdo
            return None
        parts.append(f"<|{role}|>{text}<|eot|>")
    return "".join(parts) + "\n"

def from_sharegpt(conversations):
    turns = []
    for t in conversations:
        r = ROLE.get(t.get("from"))
        if r is None:
            return None
        turns.append((r, t.get("value", "")))
    if not any(r == "assistant" for r, _ in turns):
        return None
    return emit(turns)

out = []

# ---- 1) alpaca PT (ShareGPT nativo) — backbone diverso e dominante ----
alp = json.load(open("datasets/alpaca-gpt4-portuguese/alpaca-gpt4-portuguese.json", encoding="utf-8"))
n_alp = 0
random.shuffle(alp)
for r in alp:
    if ALPACA_CAP and n_alp >= ALPACA_CAP:
        break
    s = from_sharegpt(r["conversations"])
    if s: out.append(s); n_alp += 1

# ---- 2) math-portuguese (PT real, níveis fáceis) ----
math = json.load(open("datasets/math-portuguese/math_all_subsets_portuguese_final.json", encoding="utf-8"))
n_math = 0
for r in math:
    if r.get("level") not in ("Level 1", "Level 2", "Level 3"):
        continue
    p = (r.get("problem_portuguese") or "").strip()
    sol = (r.get("solution_portuguese") or "").strip()
    if not (10 <= len(p) <= 600 and 5 <= len(sol) <= 700):
        continue
    s = emit([("user", "Resolva o problema de matemática.\n" + p), ("assistant", sol)])
    if s:
        out.append(s); n_math += 1
math_block = [s for s in out[-n_math:]]   # p/ repetir 2x (math é minoria)
out.extend(math_block)

# ---- 3) knowledge_qa (cobertura) — peso = KNOW_REPEAT (v4: x50 p/ os fatos grudarem) ----
pairs = re.findall(r"<\|user\|>(.*?)<\|assistant\|>(.*?)<\|eot\|>",
                   open("data/knowledge_qa.txt", encoding="utf-8").read(), re.S)
know = [emit([("user", q), ("assistant", a)]) for q, a in pairs]
know = [s for s in know if s]
out.extend(know * KNOW_REPEAT)

# ---- 4) prosa leve p/ fluência (sem marcadores) ----
def prose(path, field, budget, minlen):
    buf, w = [], 0
    for line in open(path, encoding="utf-8"):
        if w >= budget: break
        try: t = json.loads(line).get(field, "").strip()
        except Exception: continue
        if len(t) >= minlen: buf.append(t); w += len(t) + 2
    return "\n\n".join(buf) + "\n\n"
pr = prose("datasets/fineweb-portuguese-100k/fineweb2_por_100k_classified.jsonl", "text", PROSE_MB * MB, 120)

random.shuffle(out)
train_path = f"data/train_{SUFFIX}.txt"; tok_path = f"data/tokmix_{SUFFIX}.txt"
with open(train_path, "w", encoding="utf-8") as o:
    o.write("".join(out))
    o.write(pr)

with open(tok_path, "w", encoding="utf-8") as o:
    o.write("".join(out[:6000]))
    o.write(pr[: 2 * MB])

sz = os.path.getsize(train_path) / MB
nk = len(know) * KNOW_REPEAT
print(f"alpaca: {n_alp} convos | math PT (L1-3): {n_math} x2 | knowledge: {len(know)} pares x{KNOW_REPEAT} ({nk} blocos)")
print(f"{train_path}: {sz:.1f} MB | {tok_path}: {os.path.getsize(tok_path)/MB:.1f} MB")
