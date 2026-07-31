#!/usr/bin/env python3
# Benchmark comparativo dos modelos tiner: acurácia factual + métricas estruturais.
# Roda inferência (CPU) em cada modelo num conjunto de perguntas com respostas
# conhecidas, e coleta params/vocab/bytes-por-token/velocidade. Saída: build/bench.json
import subprocess, json, sys, time, unicodedata, re, os

INFER = os.path.abspath("build/tiner-infer.exe")
TRAIN = os.path.abspath("build/tiner-train.exe")

# (categoria, pergunta, [palavras-chave aceitas na resposta])
QUESTIONS = [
    ("Geografia", "Qual é a capital da França?", ["paris"]),
    ("Geografia", "Qual é a capital do Brasil?", ["brasilia"]),
    ("Geografia", "Qual é a capital de Portugal?", ["lisboa"]),
    ("Geografia", "Qual é a capital da Itália?", ["roma"]),
    ("Geografia", "Qual é a capital da Argentina?", ["buenos aires"]),
    ("Geografia", "Qual é a capital do Japão?", ["toquio", "tokyo"]),
    ("Matemática", "Quanto é dois mais dois?", ["quatro", "4"]),
    ("Matemática", "Quanto é três vezes três?", ["nove", "9"]),
    ("Matemática", "Qual é a raiz quadrada de 81?", ["nove", "9"]),
    ("Matemática", "Quanto é dez menos quatro?", ["seis", "6"]),
    ("Matemática", "Quanto é cinco mais sete?", ["doze", "12"]),
    ("Ciência", "Qual é o maior planeta do sistema solar?", ["jupiter"]),
    ("Ciência", "Qual gás respiramos para viver?", ["oxigenio"]),
    ("Ciência", "Qual é o planeta em que vivemos?", ["terra"]),
    ("Ciência", "Qual estrela ilumina a Terra durante o dia?", ["sol"]),
    ("Idioma", "Qual é o oposto de 'feliz'?", ["triste"]),
    ("Idioma", "Qual é o oposto de 'quente'?", ["frio"]),
    ("Idioma", "Qual é o oposto de 'grande'?", ["pequeno"]),
    ("Saudação", "Olá, tudo bem?", ["bem", "ajud", "ola"]),
    ("Saudação", "Bom dia!", ["bom dia", "ajud", "dia"]),
    ("Saudação", "Você pode me ajudar?", ["sim", "claro", "posso", "ajud"]),
    ("Saudação", "Qual é o seu nome?", ["sou", "assistente", "tiner", "nome"]),
]

# (rótulo, prefixo do arquivo, params conhecidos ou None p/ ler do modelo)
MODELS = [
    ("chat (nano)",     "build/chat"),
    ("small (6.7M)",    "build/small_alpaca"),
    ("base (32M)",      "build/base_alpaca"),
    ("large_final (52M)", "build/large_final"),
    ("largeX (corpus 8x)", "build/largeX"),
    ("LargeX-1.1 (R1 math)", "build/largeX11"),
    ("v2 (tokens+cobertura)", "build/v2"),
    ("v3 (ShareGPT diverso)", "build/v3"),
    ("v4 (ShareGPT + cobertura)", "build/v4"),
]

def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", s)

def infer(model, prompt, n=40, seed=7, chat=True, extra=None):
    cmd = [INFER, model, "--prompt", prompt, "--n", str(n), "--seed", str(seed),
           "--temp", "0.2", "--topk", "20"]
    if chat: cmd.append("--chat")
    if extra: cmd += extra
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return p.stdout.strip(), p.stderr.strip()

def scored(model, q, keys, seeds=(11, 23, 37)):
    """roda 3 seeds; correto se a maioria casar (robusto a ruído de amostragem)"""
    hits = 0; first = ""
    for s in seeds:
        ans, _ = infer(model, q, seed=s)
        if not first: first = ans
        if any(k in norm(ans) for k in keys): hits += 1
    return hits >= 2, first

def get_meta(model):
    _, err = infer(model, "oi", n=1)
    params = vocab = ctx = 0
    m = re.search(r"vocab=(\d+) ctx=(\d+) params=(\d+)", err)
    if m: vocab, ctx, params = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return params, vocab, ctx

def bytes_per_token(model):
    # encoda uma amostra com o tokenizador do modelo e lê "X bytes/token"
    p = subprocess.run([TRAIN, "data/chat_big.txt", "--tok", model + ".tok",
                        "--out", "build/_bpt", "--size", "nano", "--seq", "64",
                        "--steps", "1", "--max-bytes", "3000000"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.search(r"\(([\d.]+) bytes/token\)", p.stdout + p.stderr)
    return float(m.group(1)) if m else 0.0

def decode_speed(model, n=120):
    t0 = time.time()
    infer(model, "Conte uma pequena história.", n=n, seed=1)
    dt = time.time() - t0
    return n / dt if dt > 0 else 0.0

def main():
    models = [(lbl, pre) for lbl, pre in MODELS if os.path.exists(pre + ".tnm")]
    results = []
    for lbl, pre in models:
        print(f"== {lbl} ({pre}) ==", flush=True)
        params, vocab, ctx = get_meta(pre)
        cats = {}; fact_ok = fact_n = greet_ok = greet_n = 0
        samples = []
        for cat, q, keys in QUESTIONS:
            ok, ans = scored(pre, q, keys)
            cats.setdefault(cat, [0, 0]); cats[cat][1] += 1; cats[cat][0] += 1 if ok else 0
            if cat == "Saudação": greet_n += 1; greet_ok += 1 if ok else 0
            else:                 fact_n += 1;  fact_ok += 1 if ok else 0
            if q in ("Qual é a capital da França?", "Quanto é dois mais dois?",
                     "Olá, tudo bem?", "Qual é o maior planeta do sistema solar?"):
                samples.append((q, ans, ok))
        results.append({
            "label": lbl, "prefix": pre, "params": params, "vocab": vocab, "ctx": ctx,
            "bytes_per_token": round(bytes_per_token(pre), 2),
            "tok_per_s": round(decode_speed(pre), 1),
            "factual": round(100.0 * fact_ok / fact_n, 1),
            "greeting": round(100.0 * greet_ok / greet_n, 1),
            "by_cat": {c: round(100.0 * v[0] / v[1], 0) for c, v in cats.items()},
            "samples": samples,
        })
        r = results[-1]
        print(f"   params={params} factual={r['factual']}% saud={r['greeting']}% b/t={r['bytes_per_token']} {r['tok_per_s']}tok/s", flush=True)
    with open("build/bench.json", "w", encoding="utf-8") as f:
        json.dump({"models": results, "questions": len(QUESTIONS)}, f, ensure_ascii=False, indent=2)
    print("-> build/bench.json")
    for f in ("build/_bpt.tnm", "build/_bpt.tok"):
        if os.path.exists(f): os.remove(f)

if __name__ == "__main__":
    main()
