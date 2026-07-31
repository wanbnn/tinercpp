@echo off
REM Re-treino do v4 com o modelo de 1.5B (xl15) no backend ROCm (RX 9060 XT).
setlocal
set "ROCM=C:\Program Files\AMD\ROCm\6.4"
set "PATH=%ROCM%\bin;%PATH%"
set "HIP_PATH=%ROCM%"
cd /d "%~dp0"
build-rocm\tiner-train.exe data\train_v4.txt ^
  --tok build\v4.tok ^
  --size xl15 --precision fp16w ^
  --max-bytes 40000000 ^
  --seq 128 --batch 32 --microbatch 32 --log-every 5 --steps 600 --lr 3e-4 ^
  --save-every 250 ^
  --out build\v4-1.5b
echo TRAIN_DONE exit=%ERRORLEVEL%
