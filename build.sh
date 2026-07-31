#!/usr/bin/env bash
# Build sem CMake (CPU). Uso: ./build.sh
set -e
mkdir -p build
CC=${CC:-gcc}
FLAGS="-O2 -ffast-math -std=c11 -Iinclude -DTN_BACKEND_CPU -fopenmp -DTN_OPENMP"
echo "compilando lib..."
$CC $FLAGS -c src/util.c src/backend.c src/backend_cpu.c src/tokenizer.c src/model.c \
           src/optim.c src/rlhf.c src/sample.c
echo "compilando ferramentas..."
$CC $FLAGS -o build/tiner-train tools/train_main.c     *.o -lm
$CC $FLAGS -o build/tiner-infer tools/infer_main.c     *.o -lm
$CC $FLAGS -o build/tiner-chat  tools/chat_main.c      *.o -lm
$CC $FLAGS -o build/tiner-tok   tools/tokenizer_main.c *.o -lm
$CC $FLAGS -o build/tiner-rlhf  tools/rlhf_main.c      *.o -lm
$CC $FLAGS -o build/tiner-probe tools/probe.c          *.o -lm
$CC $FLAGS -o build/q8-demo     tools/q8_demo.c        *.o -lm
rm -f *.o
echo "pronto: build/tiner-{train,infer,chat,tok,rlhf}"
