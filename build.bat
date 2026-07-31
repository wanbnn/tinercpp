@echo off
REM Build sem CMake (CPU) com MinGW gcc. Uso: build.bat
if not exist build mkdir build
set FLAGS=-O2 -ffast-math -std=c11 -Iinclude -DTN_BACKEND_CPU -fopenmp -DTN_OPENMP
echo compilando lib...
gcc %FLAGS% -c src\util.c src\backend.c src\backend_cpu.c src\tokenizer.c src\model.c src\optim.c src\rlhf.c src\sample.c
echo compilando ferramentas...
gcc %FLAGS% -o build\tiner-train tools\train_main.c *.o -lm
gcc %FLAGS% -o build\tiner-infer tools\infer_main.c *.o -lm
gcc %FLAGS% -o build\tiner-tok   tools\tokenizer_main.c *.o -lm
gcc %FLAGS% -o build\tiner-rlhf  tools\rlhf_main.c *.o -lm
del *.o
echo pronto: build\tiner-{train,infer,tok,rlhf}.exe
