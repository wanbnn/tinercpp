#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Smoke test e2e da ferramenta de inferência + relatório de qualidade (HTML).

Roda `tiner-infer` sobre prompts de conversação comum, mede métricas objetivas
(latência, diversidade/repetição, comprimento) e escreve um HTML pronto para
virar PDF. Uso:
    python tools/smoke_eval.py <prefix-modelo> <infer-exe> <saida.html>
"""
import sys, os, subprocess, time, html, datetime, re

PROMPTS = [
    "Olá, tudo bem?",
    "Qual é o seu nome?",
    "Me conte sobre o Brasil.",
    "Qual é a capital da França?",
    "Como faço um bolo de chocolate?",
    "Quanto é dois mais dois?",
    "O que você acha do tempo hoje?",
    "Pode me ajudar com uma dúvida?",
    "Recomende um livro para ler.",
    "Muito obrigado pela ajuda!",
]
N_TOKENS = 60
TEMP, TOPK, TOPP, REP = 0.8, 40, 0.95, 1.15

def run_infer(infer_exe, prefix, prompt, seed):
    cmd = [infer_exe, prefix, "--prompt", prompt, "--n", str(N_TOKENS),
           "--temp", str(TEMP), "--topk", str(TOPK), "--topp", str(TOPP),
           "--rep", str(REP), "--seed", str(seed), "--no-echo"]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
    dt = time.time() - t0
    # --no-echo: stdout é só a continuação gerada (UTF-8 do modelo)
    cont = (p.stdout or "").strip()
    backend = ""
    m = re.search(r"\[backend=([^\]]+)\]", p.stderr or "")
    if m: backend = m.group(1)
    return cont, dt, backend, p.returncode

def metrics(text):
    words = text.split()
    nw = len(words)
    d1 = len(set(words)) / nw if nw else 0.0
    bigrams = list(zip(words, words[1:]))
    d2 = len(set(bigrams)) / len(bigrams) if bigrams else 0.0
    # maior sequência de palavras idênticas consecutivas
    run = best = 1 if nw else 0
    for i in range(1, nw):
        run = run + 1 if words[i] == words[i-1] else 1
        best = max(best, run)
    avg_len = sum(len(w) for w in words) / nw if nw else 0.0
    return dict(chars=len(text), words=nw, distinct1=d1, distinct2=d2,
                max_run=best, avg_word_len=avg_len)

def grade(agg, smoke_ok):
    # Veredito conservador e honesto. Sem juiz externo não dá para medir
    # coerência; usamos os proxies disponíveis com a interpretação correta.
    if not smoke_ok:
        return ("FALHOU", "#b00020", "A ferramenta não produziu saída em algum prompt.")
    d1 = agg["distinct1"]; run = agg["max_run"]
    if d1 > 0.85:
        # distinct-1 quase 1 NÃO é sinal de qualidade: o português natural repete
        # palavras de função ("de", "a", "que"); diversidade total = word-salad.
        return ("Fraca — incoerente", "#b26a00",
            ("A ferramenta funciona e gera português válido (morfologia e palavras comuns), "
             "mas sem coerência conversacional e sem responder de fato aos prompts. "
             "distinct-1≈%.2f e quase nenhuma repetição indicam texto sem estrutura natural de "
             "frase — esperado para um modelo de 940k parâmetros treinado por apenas 2000 passos "
             "em 16 MB. Coerência real exige escala muito maior (modelo, dados e passos).") % d1)
    if 0.5 <= d1 <= 0.85 and run <= 3:
        return ("Razoável", "#1a7f37",
            "Diversidade lexical próxima do natural e pouca repetição; avalie a coerência manualmente.")
    return ("Muito fraca — repetitiva", "#b00020", "Repetição alta / pouca diversidade lexical.")

def main():
    prefix, infer_exe, out_html = sys.argv[1], sys.argv[2], sys.argv[3]
    infer_exe = os.path.abspath(infer_exe)   # Windows subprocess exige caminho resolvido
    rows, backend = [], ""
    for i, pr in enumerate(PROMPTS):
        cont, dt, bk, rc = run_infer(infer_exe, prefix, pr, seed=i+1)
        backend = bk or backend
        mt = metrics(cont)
        mt["latency_ms"] = dt * 1000.0
        mt["ms_per_tok"] = dt * 1000.0 / N_TOKENS
        mt["ok"] = (rc == 0 and len(cont) > 0)
        rows.append((pr, cont, mt))

    n = len(rows)
    def avg(k): return sum(r[2][k] for r in rows) / n
    agg = dict(distinct1=avg("distinct1"), distinct2=avg("distinct2"),
               max_run=max(r[2]["max_run"] for r in rows),
               words=avg("words"), latency_ms=avg("latency_ms"),
               ms_per_tok=avg("ms_per_tok"))
    smoke_ok = all(r[2]["ok"] for r in rows)
    qlabel, qcolor, qtext = grade(agg, smoke_ok)

    # metadados do treino (best-effort)
    loss0 = lossN = None
    log = os.path.join("build", "gpu_train.log")
    if os.path.exists(log):
        ls = re.findall(r"loss=([0-9.]+)", open(log, encoding="utf-8", errors="replace").read())
        if ls: loss0, lossN = ls[0], ls[-1]

    import math
    pplN = f"{math.exp(float(lossN)):.0f}" if lossN else "?"
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    esc = html.escape

    def card(pr, cont, mt):
        flag = "✓" if mt["ok"] else "✗"
        body = esc(cont) if cont else "<em>(vazio)</em>"
        return f"""
        <div class="card">
          <div class="prompt"><span class="flag">{flag}</span><b>Prompt:</b> {esc(pr)}</div>
          <div class="output">{body}</div>
          <div class="mrow">
            <span>palavras: <b>{mt['words']}</b></span>
            <span>distinct-1: <b>{mt['distinct1']:.2f}</b></span>
            <span>distinct-2: <b>{mt['distinct2']:.2f}</b></span>
            <span>maior repetição: <b>{mt['max_run']}</b></span>
            <span>latência: <b>{mt['latency_ms']:.0f} ms</b> ({mt['ms_per_tok']:.1f} ms/tok)</span>
          </div>
        </div>"""

    cards = "\n".join(card(*r) for r in rows)
    doc = f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<style>
  @page {{ size: A4; margin: 16mm; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color:#1b1b1b; font-size:12px; }}
  h1 {{ font-size: 20px; margin:0 0 2px; }}
  .sub {{ color:#666; margin-bottom:14px; }}
  .grid {{ display:flex; gap:10px; flex-wrap:wrap; margin-bottom:14px; }}
  .box {{ border:1px solid #ddd; border-radius:8px; padding:8px 12px; min-width:150px; }}
  .box .k {{ color:#777; font-size:10px; text-transform:uppercase; letter-spacing:.04em; }}
  .box .v {{ font-size:16px; font-weight:700; }}
  .verdict {{ border-left:5px solid {qcolor}; background:#fafafa; padding:10px 14px; border-radius:4px; margin-bottom:16px; }}
  .verdict .lab {{ color:{qcolor}; font-weight:800; font-size:15px; }}
  .card {{ border:1px solid #e3e3e3; border-radius:8px; padding:10px 12px; margin-bottom:9px; page-break-inside:avoid; }}
  .prompt {{ margin-bottom:5px; }}
  .flag {{ color:#1a7f37; font-weight:800; margin-right:6px; }}
  .output {{ font-family:Consolas,'Courier New',monospace; background:#f6f8fa; border-radius:5px;
            padding:7px 9px; white-space:pre-wrap; word-break:break-word; font-size:11px; }}
  .mrow {{ display:flex; gap:14px; flex-wrap:wrap; color:#444; margin-top:6px; font-size:10.5px; }}
  table.cfg {{ border-collapse:collapse; font-size:11px; margin-bottom:6px; }}
  table.cfg td {{ padding:2px 10px 2px 0; }}
  .foot {{ color:#888; font-size:10px; margin-top:14px; border-top:1px solid #eee; padding-top:6px; }}
</style></head><body>
  <h1>tiner — Smoke Test de Inferência (uso conversacional)</h1>
  <div class="sub">Gerado em {now} · backend de inferência: <b>{esc(backend or 'n/d')}</b></div>

  <div class="verdict">
    <div>Resultado do smoke (e2e): <span class="lab">{'PASSOU' if smoke_ok else 'FALHOU'}</span>
      &nbsp;|&nbsp; Qualidade das saídas: <span class="lab">{qlabel}</span></div>
    <div style="margin-top:4px">{qtext}</div>
  </div>

  <div class="grid">
    <div class="box"><div class="k">Prompts testados</div><div class="v">{n}</div></div>
    <div class="box"><div class="k">distinct-1 (média)</div><div class="v">{agg['distinct1']:.2f}</div></div>
    <div class="box"><div class="k">distinct-2 (média)</div><div class="v">{agg['distinct2']:.2f}</div></div>
    <div class="box"><div class="k">maior repetição</div><div class="v">{agg['max_run']}</div></div>
    <div class="box"><div class="k">palavras/resposta</div><div class="v">{agg['words']:.0f}</div></div>
    <div class="box"><div class="k">latência média</div><div class="v">{agg['ms_per_tok']:.1f} ms/tok</div></div>
  </div>

  <table class="cfg">
    <tr><td><b>Modelo</b></td><td>tiny · 940.800 params · vocab 1024 · ctx 128</td></tr>
    <tr><td><b>Treino</b></td><td>2000 passos na GPU (RTX 2060) · loss {loss0 or '?'} → {lossN or '?'} (ppl≈{pplN})</td></tr>
    <tr><td><b>Amostragem</b></td><td>temp={TEMP} · top-k={TOPK} · top-p={TOPP} · rep={REP} · n={N_TOKENS} tokens</td></tr>
  </table>

  <h3 style="margin:14px 0 8px">Respostas por prompt</h3>
  {cards}

  <div class="foot">
    Métricas objetivas (sem juiz externo): <b>distinct-1/2</b> = fração de unigramas/bigramas únicos
    (diversidade lexical; ↑ melhor); <b>maior repetição</b> = maior sequência de palavras idênticas
    consecutivas (↓ melhor). Coerência semântica requer avaliação humana ou um modelo-juiz —
    fora do escopo deste smoke. ✓ = a ferramenta gerou saída não-vazia sem erro.
  </div>
</body></html>"""
    open(out_html, "w", encoding="utf-8").write(doc)
    print(f"HTML: {out_html}")
    print(f"smoke={'PASS' if smoke_ok else 'FAIL'} qualidade={qlabel} "
          f"distinct1={agg['distinct1']:.2f} maxrun={agg['max_run']} "
          f"lat={agg['ms_per_tok']:.1f}ms/tok backend={backend}")

if __name__ == "__main__":
    main()
