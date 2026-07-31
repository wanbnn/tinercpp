#!/usr/bin/env python3
# Gera docs/benchmark/report.html (+ PDF via Chrome/Edge headless) com gráficos
# SVG comparando todos os modelos tiner. Lê build/bench.json e curvas de loss.
import json, os, re, math, html, subprocess, sys

OUT = "docs/benchmark"
os.makedirs(OUT, exist_ok=True)
PAL = ["#888", "#4e79a7", "#59a14f", "#e15759", "#b07aa1", "#f28e2b"]

def load_curve(path, every=1):
    xs, ys = [], []
    if not os.path.exists(path): return xs, ys
    for ln in open(path, encoding="utf-8", errors="replace"):
        m = re.search(r"passo\s+(\d+)/\d+\s+loss=([\d.]+)", ln)
        if m:
            y = float(m.group(2))
            if y < 50:  # ignora explosões
                xs.append(int(m.group(1))); ys.append(y)
    return xs, ys

def svg_bars(title, labels, values, fmt="{:.0f}", log=False, unit=""):
    W, H, pad, top = 760, 300, 46, 40
    n = len(values); bw = (W - 2*pad) / n * 0.62
    vmax = max(values) if values else 1
    def yof(v):
        if log:
            lo = math.log10(max(min([x for x in values if x > 0] + [1]), 1e-9))
            hi = math.log10(max(vmax, 10))
            t = (math.log10(max(v, 10**lo)) - lo) / (hi - lo + 1e-9)
        else:
            t = v / (vmax * 1.15 + 1e-9)
        return H - pad - t * (H - pad - top)
    s = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI,Arial">']
    s.append(f'<text x="{W/2}" y="22" text-anchor="middle" font-size="16" font-weight="700">{html.escape(title)}</text>')
    s.append(f'<line x1="{pad}" y1="{H-pad}" x2="{W-pad}" y2="{H-pad}" stroke="#ccc"/>')
    for i, (lb, v) in enumerate(zip(labels, values)):
        cx = pad + (i + 0.5) * (W - 2*pad) / n
        y = yof(v); col = PAL[i % len(PAL)]
        s.append(f'<rect x="{cx-bw/2:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{H-pad-y:.1f}" rx="3" fill="{col}"/>')
        s.append(f'<text x="{cx:.1f}" y="{y-6:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#333">{fmt.format(v)}{unit}</text>')
        for j, part in enumerate(lb.split("\n")):
            s.append(f'<text x="{cx:.1f}" y="{H-pad+16+j*13:.1f}" text-anchor="middle" font-size="11" fill="#555">{html.escape(part)}</text>')
    s.append("</svg>")
    return "".join(s)

def svg_lines(title, series):  # series: [(label,color,xs,ys)]
    W, H, pad, top = 760, 300, 50, 44
    allx = [x for _,_,xs,_ in series for x in xs] or [0,1]
    ally = [y for _,_,_,ys in series for y in ys] or [0,1]
    xmin, xmax = min(allx), max(allx); ymin, ymax = min(ally), max(ally)
    def px(x): return pad + (x - xmin) / (xmax - xmin + 1e-9) * (W - 2*pad)
    def py(y): return H - pad - (y - ymin) / (ymax - ymin + 1e-9) * (H - pad - top)
    s = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI,Arial">']
    s.append(f'<text x="{W/2}" y="22" text-anchor="middle" font-size="16" font-weight="700">{html.escape(title)}</text>')
    s.append(f'<line x1="{pad}" y1="{H-pad}" x2="{W-pad}" y2="{H-pad}" stroke="#ccc"/>')
    s.append(f'<line x1="{pad}" y1="{top}" x2="{pad}" y2="{H-pad}" stroke="#ccc"/>')
    s.append(f'<text x="{pad-8}" y="{top+4}" text-anchor="end" font-size="10" fill="#888">{ymax:.1f}</text>')
    s.append(f'<text x="{pad-8}" y="{H-pad}" text-anchor="end" font-size="10" fill="#888">{ymin:.1f}</text>')
    for k,(lb,col,xs,ys) in enumerate(series):
        if not xs: continue
        pts = " ".join(f"{px(x):.1f},{py(y):.1f}" for x,y in zip(xs,ys))
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.4"/>')
        s.append(f'<rect x="{pad+12+k*150}" y="{top-2}" width="12" height="12" fill="{col}"/>')
        s.append(f'<text x="{pad+28+k*150}" y="{top+8}" font-size="11" fill="#444">{html.escape(lb)}</text>')
    s.append(f'<text x="{W/2}" y="{H-12}" text-anchor="middle" font-size="11" fill="#777">passo de treino</text>')
    s.append("</svg>")
    return "".join(s)

D = json.load(open("build/bench.json", encoding="utf-8"))
M = D["models"]
labels = [m["label"].replace(" (", "\n(") for m in M]

def byprefix(p):
    return next((m for m in M if m["prefix"] == p), {})
def cat(m, c):
    return (m.get("by_cat", {}) or {}).get(c, 0)
_base = byprefix("build/base_alpaca")
_lx   = byprefix("build/largeX")
_lx11 = byprefix("build/largeX11")
_v2   = byprefix("build/v2")
lx_f, lx_geo, lx_mat = _lx.get("factual", 0), cat(_lx, "Geografia"), cat(_lx, "Matemática")
lx11_f, lx11_geo, lx11_mat = _lx11.get("factual", 0), cat(_lx11, "Geografia"), cat(_lx11, "Matemática")
lx11_g = _lx11.get("greeting", 0)
base_f = _base.get("factual", 0)
v2_f, v2_g, v2_p = _v2.get("factual", 0), _v2.get("greeting", 0), _v2.get("params", 0) / 1e6
v2_idi, v2_geo, v2_mat = cat(_v2, "Idioma"), cat(_v2, "Geografia"), cat(_v2, "Matemática")
_v3 = byprefix("build/v3"); _v4 = byprefix("build/v4")
v3_f, v3_g = _v3.get("factual", 0), _v3.get("greeting", 0)
v4_f, v4_g = _v4.get("factual", 0), _v4.get("greeting", 0)

charts = []
charts.append(svg_bars("Parâmetros por modelo (escala log)", labels,
                       [m["params"] for m in M], fmt="{:,.0f}", log=True))
charts.append(svg_bars("Acurácia factual (perguntas com resposta conhecida)", labels,
                       [m["factual"] for m in M], fmt="{:.0f}", unit="%"))
charts.append(svg_bars("Coerência em saudações", labels,
                       [m["greeting"] for m in M], fmt="{:.0f}", unit="%"))
charts.append(svg_bars("Eficiência do vocabulário (bytes/token — maior é melhor)", labels,
                       [m["bytes_per_token"] for m in M], fmt="{:.2f}"))
charts.append(svg_bars("Velocidade de geração (tokens/s, CPU — escala log)", labels,
                       [m["tok_per_s"] for m in M], fmt="{:.0f}", log=True))

series = []
for log, lbl, col in [("build/v4_train.log", "v4 (ShareGPT + cobertura ×50)", "#4e79a7"),
                      ("build/v3_train.log", "v3 (ShareGPT diverso)", "#59a14f"),
                      ("build/v2_train.log", "v2 (cobertura)", "#e15759")]:
    cx2, cy2 = load_curve(log)
    if cx2: series.append((lbl, col, cx2, cy2))
curve = svg_lines("Curvas de treino — v4 vs v3 vs v2", series) if series else ""

rows = ""
for m in M:
    sm = "<br>".join(f"<b>{html.escape(q)}</b> → {'✓' if ok else '✗'} {html.escape(a[:90])}" for q,a,ok in m.get("samples",[]))
    rows += f"<tr><td><b>{html.escape(m['label'])}</b></td><td>{m['params']:,}</td><td>{m['vocab']}</td><td>{m['factual']}%</td><td>{m['greeting']}%</td><td>{m['bytes_per_token']}</td><td>{m['tok_per_s']}</td></tr>"
    rows += f"<tr class='sm'><td colspan='7'>{sm}</td></tr>"

HTML = f"""<!doctype html><html lang="pt-br"><head><meta charset="utf-8"><style>
body{{font-family:'Segoe UI',Arial;color:#222;margin:34px;font-size:13px}}
h1{{font-size:24px;margin:0 0 2px}} h2{{font-size:17px;border-bottom:2px solid #eee;padding-bottom:4px;margin-top:26px}}
.sub{{color:#777;margin-bottom:18px}} .grid{{display:flex;flex-wrap:wrap;gap:10px}}
.card{{border:1px solid #eee;border-radius:8px;padding:6px;width:48%;box-sizing:border-box}}
.full{{width:100%}} table{{border-collapse:collapse;width:100%;font-size:12px}}
td,th{{border:1px solid #e5e5e5;padding:5px 7px;text-align:left}} th{{background:#f7f7f7}}
.sm td{{color:#666;font-size:11px;background:#fafafa}} .note{{background:#fff8e6;border:1px solid #ffe2a8;border-radius:8px;padding:10px 14px;margin:14px 0}}
</style></head><body>
<h1>tiner — Benchmark comparativo dos modelos</h1>
<div class="sub">Transformer próprio em C · RTX 2060 · {D['questions']} perguntas, 3 seeds (voto majoritário), temp 0,2</div>

<h2>1. Visão geral</h2>
<table><tr><th>Modelo</th><th>Params</th><th>Vocab</th><th>Factual</th><th>Saudação</th><th>bytes/token</th><th>tok/s</th></tr>{rows}</table>

<h2>2. Gráficos</h2>
<div class="grid">
<div class="card">{charts[0]}</div><div class="card">{charts[3]}</div>
<div class="card">{charts[1]}</div><div class="card">{charts[2]}</div>
<div class="card full">{charts[4]}</div>
{'<div class="card full">'+curve+'</div>' if curve else ''}
</div>

<h2>3. Leitura honesta — do experimento R1 ao v2 (a virada)</h2>
<div class="note">
<b>A ideia testada:</b> usar a matemática do <b>R1-Distill</b> (raciocínio em inglês) para que o LargeX <b>aprenda a conversar em português mas absorva conhecimento independente da língua</b>. Receita: corrigir a diluição de prosa do largeX (menos fineweb, SFT alpaca-dominante) e injetar a fatia de matemática do R1 como Q&amp;A no template de chat. Tokenizador 16k re-treinado numa mistura PT+matemática.<br><br>

<b>① O conserto de composição funcionou.</b> O <b>largeX</b> havia <b>caído para {lx_f}% em fatos</b> (de ~28% do base) porque os dados extras eram <b>prosa</b> que diluía o Q&amp;A — em particular a <b>Geografia desabou para {lx_geo:.0f}%</b>. O <b>LargeX-1.1</b> corrigiu a receita e <b>dobrou os fatos para {lx11_f}%</b>, com a <b>Geografia recuperada para {lx11_geo:.0f}%</b>. Reconfirma a tese central do projeto: <b>composição &gt; quantidade</b>.<br><br>

<b>② A transferência cross-lingual de conhecimento NÃO se confirmou (achado honesto negativo).</b> A hipótese principal — absorver matemática em inglês e respondê-la em português — <b>falhou neste modelo minúsculo</b>. A categoria <b>Matemática até caiu ({lx_mat:.0f}% → {lx11_mat:.0f}%)</b>: a aritmética do R1 está em <b>inglês e em dígitos</b> (&quot;27 + 35 = 62&quot;), e o benchmark pergunta em <b>português por extenso</b> (&quot;quanto é dois mais dois?&quot;). Um transformer de 57M <b>não faz a ponte semântica entre as duas línguas</b> — o conhecimento fica preso à forma inglesa em que foi visto. Conhecimento factual não é, aqui, &quot;independente da língua&quot;: ele é aprendido na superfície linguística dos dados.<br><br>

<b>③ Custo de capacidade.</b> Misturar matemática-EN no SFT disputou a capacidade do modelo com o chat-PT: foi preciso re-equilibrar (alpaca dominante) para não quebrar a coerência, e ainda assim as <b>saudações ficaram em {lx11_g:.0f}%</b> (vs 100% dos outros ≥32M). DPO (mesmo suave) não ajudou aqui — as preferências já eram satisfeitas pelo SFT — e o agressivo colapsa a diversidade; o modelo final é o SFT.<br><br>

<b>④ O diagnóstico que destravou tudo (v2).</b> Medindo o corpus, o gargalo não era "falta de dados" genérica: os fatos errados <b>não estavam na FORMA DE PERGUNTA</b> (&quot;oposto de feliz&quot;, &quot;capital da Argentina&quot;, &quot;três vezes três&quot; = <b>0 ocorrências</b>) e os modelos <b>maiores ficavam piores</b> (over-parametrização: ~128× abaixo do Chinchilla). O <b>v2 ({v2_p:.0f}M)</b> ataca os três eixos de uma vez: <b>(a) special tokens</b> — &lt;|user|&gt;/&lt;|assistant|&gt;/&lt;|eot|&gt; com um token de PARADA, então o modelo aprende a <b>terminar o turno</b> (acaba o texto que divagava); <b>(b) cobertura</b> — Q&amp;A ampla em PT (capitais do mundo, antônimos, aritmética por extenso, ciência básica) na forma de pergunta, redundante; <b>(c) right-size</b> — 34,6M casa melhor com o orçamento de tokens que os 57M. Resultado: factual <b>{base_f:.0f}% → {v2_f:.0f}%</b>, saudação {v2_g:.0f}%, e categorias antes zeradas resolvidas (<b>Idioma 0→{v2_idi:.0f}%</b>, Matemática {v2_mat:.0f}%, Geografia {v2_geo:.0f}%) — num modelo <b>menor</b>.<br><br>

<b>Caveat honesto sobre o v2:</b> esse salto é <b>cobertura</b>, não generalização. O benchmark agora testa, em boa parte, conhecimento que foi <b>colocado no treino na forma de pergunta</b> (gerado AMPLO, não mirando o teste — mas há sobreposição inevitável). Em perguntas <b>fora da cobertura</b> o modelo ainda alucina (ex.: &quot;Me conte sobre o Brasil&quot; → um fato de capital), porém agora <b>coerente e com parada limpa</b>. A lição real, validada: para um modelo minúsculo, <b>recuperação de fato = cobertura redundante na forma de pergunta</b>, e <b>coerência/parada = special tokens</b> — não tamanho. Para subir a <i>generalização</i> (fatos não vistos), aí sim entra volume real de dados PT diversos.
</div>

<h2>4. ShareGPT e o teto de ESCALA — memorização ≠ entendimento</h2>
<div class="note">
<b>Padronização ShareGPT (feita):</b> o treino foi migrado para o formato padrão <b>role/content</b> — special tokens com papéis (<code>&lt;|system|&gt;/&lt;|user|&gt;/&lt;|assistant|&gt;/&lt;|eot|&gt;</code>), ingestão nativa do alpaca-PT (50k conversas), math-PT real e persona consistente. Isso limpou a <b>forma</b> (papéis, parada, persona).<br><br>

<b>O teste que revela a verdade (paráfrase):</b> mudar uma palavra da pergunta quebra os modelos. O <b>v2</b> ({v2_f:.0f}% no benchmark) responde &quot;Qual <i>cidade</i> é a capital da França?&quot; → <b>&quot;Oslo&quot;</b>: ele decorou a <i>string</i> exata, não o fato. Isso expõe que o número alto é <b>memorização</b>, não compreensão.<br><br>

<b>O tradeoff duro a 34,6M / ~10M tokens</b> (três receitas, mesmo tamanho):
<table style="margin:6px 0">
<tr><th>Modelo</th><th>Receita</th><th>Factual</th><th>Saud.</th><th>Forma/parada</th><th>Generaliza?</th></tr>
<tr><td><b>v2</b></td><td>cobertura ×50</td><td>{v2_f:.0f}%</td><td>{v2_g:.0f}%</td><td>ok, sem persona</td><td>❌ quebra na paráfrase</td></tr>
<tr><td><b>v3</b></td><td>ShareGPT diverso ×12</td><td>{v3_f:.0f}%</td><td>{v3_g:.0f}%</td><td>✅ limpa, persona</td><td>❌ forma sem conteúdo</td></tr>
<tr><td><b>v4</b></td><td>ShareGPT + cobertura ×50</td><td>{v4_f:.0f}%</td><td>{v4_g:.0f}%</td><td>✅ limpa, persona</td><td>❌ ainda memoriza</td></tr>
</table>

<b>v3</b> (diverso, pouca repetição) aprendeu a <b>forma</b> mas <b>desabou em fatos ({v3_f:.0f}%)</b> — sem densidade, nada gruda. <b>v4</b> junta os dois: forma limpa do v3 + cobertura forte do v2 → <b>{v4_f:.0f}% factual + saudação {v4_g:.0f}%</b>, o melhor modelo <b>USÁVEL</b>. Mas a paráfrase ainda quebra: é <b>memorização polida</b>, não entendimento.<br><br>

<b>Conclusão honesta:</b> a 34M params sobre poucos milhões de tokens existe um <b>tradeoff fundamental</b> entre decorar fatos (bom no benchmark, frágil) e aprender a forma (coerente, sem conteúdo). Nenhum é &quot;entender o pedido&quot; — essa abstração é <b>propriedade de ESCALA</b> (params + dados na ordem de bilhões). ShareGPT/special tokens consertam a <b>forma</b>; a <b>compreensão</b> não é problema de formato. O v4 é o melhor assistente tiny prático que dá para extrair deste hardware; ultrapassá-lo exige escalar modelo e dados, não mais ajuste de receita.
</div>
</body></html>"""

with open(f"{OUT}/report.html", "w", encoding="utf-8") as f:
    f.write(HTML)
print(f"-> {OUT}/report.html")

# HTML -> PDF via Chrome/Edge headless
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
if not os.path.exists(EDGE): EDGE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
ah = os.path.abspath(f"{OUT}/report.html"); ap = os.path.abspath(f"{OUT}/report.pdf")
if os.path.exists(EDGE):
    subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={ap}", f"file:///{ah}"], capture_output=True)
    print(f"-> {OUT}/report.pdf" if os.path.exists(ap) else "PDF falhou (sem navegador headless)")
else:
    print("navegador headless não encontrado; HTML gerado")
