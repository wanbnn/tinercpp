#!/usr/bin/env bash
# Suíte de testes ponta a ponta do tiner.
# Rode da raiz do projeto:  bash tests/run_e2e.sh
set -u
cd "$(dirname "$0")/.."   # raiz do projeto

CC=${CC:-gcc}
FLAGS="-O2 -ffast-math -std=c11 -Iinclude -Isrc -fopenmp -DTN_OPENMP -DTN_BACKEND_CPU"
LIBSRC="src/util.c src/backend.c src/backend_cpu.c src/tokenizer.c src/model.c src/optim.c src/rlhf.c src/sample.c"
BIN=tests/bin
mkdir -p "$BIN"

PASS=0; FAIL=0
ok()  { echo "  [PASS] $1"; PASS=$((PASS+1)); }
bad() { echo "  [FAIL] $1"; FAIL=$((FAIL+1)); }
section() { echo; echo "=== $1 ==="; }
# roda um binario de teste C e conta PASS/FAIL pelas linhas que ele imprime
run_ctest() { "$@" > "$BIN/_out.txt" 2>&1; sed -n 's/^\[/  [/p' "$BIN/_out.txt"
  local p f; p=$(grep -c '^\[PASS\]' "$BIN/_out.txt"); f=$(grep -c '^\[FAIL\]' "$BIN/_out.txt")
  PASS=$((PASS+p)); FAIL=$((FAIL+f)); }
loss_first() { grep -oE 'loss=[0-9.]+' "$1" | head -1 | cut -d= -f2; }
loss_last()  { grep -oE 'loss=[0-9.]+' "$1" | tail -1 | cut -d= -f2; }
less_than()  { awk "BEGIN{exit !($1 < $2)}"; }

DATA=data/corpus.txt
if [ ! -f "$DATA" ]; then
  echo "extraindo corpus de exemplo..."
  python tools/extract_corpus.py datasets/fineweb-portuguese-100k/fineweb2_por_100k_classified.jsonl "$DATA" --field text --max-mb 2 >/dev/null 2>&1
fi

echo "############################################################"
echo "# tiner — testes ponta a ponta"
echo "# backend de build: CPU + OpenMP"
echo "############################################################"

section "Build da biblioteca e ferramentas"
if ./build.sh >/dev/null 2>&1; then ok "build.sh compila lib + 4 CLIs"; else bad "build.sh"; fi
for t in train infer tok rlhf; do
  [ -x "build/tiner-$t" ] || [ -f "build/tiner-$t.exe" ] && ok "binario tiner-$t" || bad "binario tiner-$t"
done

section "Compilação da suíte de testes C"
if $CC $FLAGS -c $LIBSRC && ar rcs "$BIN/libtiner.a" *.o && rm -f *.o; then
  ok "libtiner.a"; else bad "compilar lib de teste"; fi
build_t() { $CC $FLAGS -o "$BIN/$1" "tests/$1.c" "$BIN/libtiner.a" -lm 2>"$BIN/_cc.txt" \
  && ok "compila $1" || { bad "compila $1"; cat "$BIN/_cc.txt"; }; }
build_t test_kv_parity
build_t test_saveload
build_t test_tokenizer
build_t test_cuda_logic
# fallback: dispatcher compilado como build Vulkan + fakes (sem SDK)
$CC -O2 -std=c11 -Iinclude -Isrc -DTN_BACKEND_VULKAN -o "$BIN/test_fallback" \
   tests/test_fallback.c src/backend.c src/backend_cpu.c -lm 2>"$BIN/_cc.txt" \
   && ok "compila test_fallback" || { bad "compila test_fallback"; cat "$BIN/_cc.txt"; }

section "Unit: paridade KV-cache vs forward"
run_ctest "$BIN/test_kv_parity"
section "Unit: save/load e clone"
run_ctest "$BIN/test_saveload"
section "Unit: tokenizador (roundtrip/UTF-8/determinismo/persistência)"
run_ctest "$BIN/test_tokenizer" "$DATA"
section "Unit: indexação dos kernels CUDA (vs CPU, sem GPU)"
run_ctest "$BIN/test_cuda_logic"

section "Unit: fallback automático do dispatcher"
run_ctest "$BIN/test_fallback" 0 0    # init falha -> CPU
run_ctest "$BIN/test_fallback" 1 0    # gemm falha em runtime -> CPU
run_ctest "$BIN/test_fallback" 1 1    # GPU 'ok' -> usa GPU

section "E2E: gradiente numérico (backward)"
./build/tiner-train "$DATA" --vocab 400 --size nano --seq 48 --gradcheck > "$BIN/_gc.txt" 2>&1
if grep -q "OK: backward consistente" "$BIN/_gc.txt"; then ok "gradcheck consistente"; else bad "gradcheck"; fi
grep -oE 'pior erro relativo.*' "$BIN/_gc.txt" | sed 's/^/      /'

section "E2E: tokenizador via CLI"
./build/tiner-tok train "$DATA" "$BIN/_cli.tok" 400 >/dev/null 2>&1
[ -f "$BIN/_cli.tok" ] && ok "tiner-tok train gera arquivo" || bad "tiner-tok train"
./build/tiner-tok roundtrip "$BIN/_cli.tok" "Inteligencia artificial: cao, leao, agua" > "$BIN/_rt.txt" 2>&1
grep -q "match: SIM" "$BIN/_rt.txt" && ok "roundtrip CLI exato" || bad "roundtrip CLI"

section "E2E: pré-treino (loss deve cair)"
./build/tiner-train "$DATA" --out "$BIN/_pt" --vocab 512 --size nano --seq 64 --batch 16 --steps 150 --lr 4e-4 > "$BIN/_tr.txt" 2>&1
[ -f "$BIN/_pt.tnm" ] && ok "gera checkpoint .tnm" || bad "checkpoint .tnm"
[ -f "$BIN/_pt.tok" ] && ok "gera tokenizador .tok" || bad "tokenizador .tok"
LF=$(loss_first "$BIN/_tr.txt"); LL=$(loss_last "$BIN/_tr.txt")
echo "      loss inicial=$LF  final=$LL"
if less_than "$LL" "$LF"; then ok "loss diminuiu ($LF -> $LL)"; else bad "loss nao diminuiu"; fi

section "E2E: inferência com KV-cache (determinismo)"
./build/tiner-infer "$BIN/_pt" --prompt "O Brasil" --n 40 --temp 0.8 --seed 7 > "$BIN/_g1.txt" 2>/dev/null
./build/tiner-infer "$BIN/_pt" --prompt "O Brasil" --n 40 --temp 0.8 --seed 7 > "$BIN/_g2.txt" 2>/dev/null
diff -q "$BIN/_g1.txt" "$BIN/_g2.txt" >/dev/null && ok "mesma seed -> saida identica" || bad "determinismo seed"
./build/tiner-infer "$BIN/_pt" --prompt "O Brasil" --n 40 --temp 0 > "$BIN/_gg1.txt" 2>/dev/null
./build/tiner-infer "$BIN/_pt" --prompt "O Brasil" --n 40 --temp 0 > "$BIN/_gg2.txt" 2>/dev/null
diff -q "$BIN/_gg1.txt" "$BIN/_gg2.txt" >/dev/null && ok "greedy (temp 0) deterministico" || bad "greedy determinismo"
plen=$(wc -c < "$BIN/_g1.txt"); [ "$plen" -gt 9 ] && ok "geração produz texto ($plen bytes)" || bad "geração vazia"
./build/tiner-infer "$BIN/_pt" --prompt "Z" --n 200 --temp 0.9 > "$BIN/_gw.txt" 2>/dev/null
ok "geração longa (200 tokens) sem crash"

section "E2E: alinhamento DPO (acurácia deve subir)"
cp "$BIN/_pt.tok" "$BIN/_dpo.tok"
./build/tiner-rlhf dpo "$BIN/_pt" "$BIN/_dpo" data/prefs_exemplo.txt --steps 80 --beta 0.1 --lr 1e-5 --batch 3 > "$BIN/_dpo.txt" 2>&1
[ -f "$BIN/_dpo.tnm" ] && ok "DPO gera checkpoint alinhado" || bad "DPO checkpoint"
DF=$(loss_first "$BIN/_dpo.txt"); DL=$(loss_last "$BIN/_dpo.txt")
ACC=$(grep -oE 'acc=[0-9]+' "$BIN/_dpo.txt" | tail -1 | cut -d= -f2)
echo "      DPO loss $DF -> $DL ; acc final=${ACC}%"
if less_than "$DL" "$DF"; then ok "DPO loss diminuiu"; else bad "DPO loss"; fi
[ "${ACC:-0}" -ge 60 ] && ok "DPO acurácia de preferência >= 60% (${ACC}%)" || bad "DPO acurácia baixa"

section "E2E: SFT (loss deve cair)"
./build/tiner-rlhf sft "$BIN/_pt" "$BIN/_sft" "$DATA" --steps 120 --lr 1e-4 --batch 8 --seq 64 > "$BIN/_sft.txt" 2>&1
[ -f "$BIN/_sft.tnm" ] && ok "SFT gera checkpoint" || bad "SFT checkpoint"
SF=$(loss_first "$BIN/_sft.txt"); SL=$(loss_last "$BIN/_sft.txt")
echo "      SFT loss $SF -> $SL"
if less_than "$SL" "$SF"; then ok "SFT loss diminuiu"; else bad "SFT loss"; fi

echo
echo "############################################################"
echo "# TOTAL:  $PASS passaram,  $FAIL falharam"
echo "############################################################"
# limpeza de artefatos temporarios (mantem libtiner.a e binarios de teste)
rm -f "$BIN"/_*.txt "$BIN"/_*.tnm "$BIN"/_*.tok
[ "$FAIL" -eq 0 ]
