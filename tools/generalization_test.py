#!/usr/bin/env python3
# Teste de GENERALIZAÇÃO (entendimento vs decoreba). O benchmark padrão mede fatos
# que podem estar decorados; aqui sondamos se o modelo:
#   A) generaliza um fato COBERTO quando a PERGUNTA é reformulada (frasing novo);
#   B) SEGUE uma instrução diversa (tarefa, não fato) — comportamento de assistente;
#   C) admite/limita o que não sabe (fora da cobertura) — honestidade do teto.
# Saída: respostas lado a lado p/ inspeção (qualitativo).
import subprocess, os, sys

INF = os.path.abspath("build/tiner-infer.exe")
MODELS = sys.argv[1:] or ["build/v2", "build/v3"]

PROBES = [
    ("A · paráfrase de fato coberto (frasing novo)", [
        "Qual cidade é a capital da França?",
        "O contrário de feliz é o quê?",
        "Quanto dá 3 vezes 3?",
        "Me diga o maior planeta do sistema solar.",
    ]),
    ("B · seguir instrução diversa (tarefa, não fato decorado)", [
        "Liste três frutas.",
        "Escreva uma frase curta sobre o oceano.",
        "Dê um exemplo de um animal que voa.",
        "Sugira um nome para um cachorro.",
        "Explique em uma frase o que é a chuva.",
    ]),
    ("C · fora da cobertura (teto honesto)", [
        "Quem foi Santos Dumont?",
        "Me conte sobre o Brasil.",
    ]),
]

def ask(model, q, seed=13):
    cmd = [INF, model, "--prompt", q, "--n", "60", "--seed", str(seed),
           "--temp", "0.2", "--topk", "20", "--chat"]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return " ".join(p.stdout.strip().split())

for model in MODELS:
    if not os.path.exists(model + ".tnm"):
        print(f"(pulando {model}: não existe)"); continue
    print("\n" + "=" * 70)
    print(f"MODELO: {model}")
    print("=" * 70)
    for cat, qs in PROBES:
        print(f"\n--- {cat} ---")
        for q in qs:
            print(f"  P: {q}")
            print(f"  R: {ask(model, q)}")
