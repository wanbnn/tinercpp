#!/usr/bin/env bash
# Smoke test e2e da inferência + relatório PDF (uso conversacional).
# Uso:  bash tools/smoke_report.sh [prefix-modelo] [infer-exe]
set -u
cd "$(dirname "$0")/.."
PREFIX="${1:-build/gpu_ptbr}"
INFER="${2:-build/tiner-infer.exe}"
OUTDIR="docs/smoke"
HTML="$OUTDIR/smoke_report.html"
PDF="$OUTDIR/smoke_report.pdf"
mkdir -p "$OUTDIR"

echo "[1/2] rodando smoke test ($PREFIX)..."
python tools/smoke_eval.py "$PREFIX" "$INFER" "$HTML" || { echo "falhou o smoke"; exit 1; }

echo "[2/2] HTML -> PDF (Edge headless)..."
EDGE="/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
[ -x "$EDGE" ] || EDGE="/c/Program Files/Google/Chrome/Application/chrome.exe"
# caminho no formato Windows (C:/...) — o file:// do Edge nao aceita /c/... do MinGW
winpath() { python -c "import os,sys;print(os.path.abspath(sys.argv[1]).replace('\\\\','/'))" "$1"; }
ABS_HTML="$(winpath "$HTML")"; ABS_PDF="$(winpath "$PDF")"
"$EDGE" --headless --disable-gpu --no-pdf-header-footer \
        --print-to-pdf="$ABS_PDF" "file:///$ABS_HTML" >/dev/null 2>&1
[ -f "$PDF" ] && echo "OK -> $PDF ($(wc -c < "$PDF") bytes)" || { echo "falha ao gerar PDF"; exit 1; }
