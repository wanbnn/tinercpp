@echo off
REM Benchmark sustentado da receita que mira >=1000 tokens/s na RX 9060 XT.
setlocal
set "ROCM=C:\Program Files\AMD\ROCm\6.4"
set "PATH=%ROCM%\bin;%PATH%"
set "HIP_PATH=%ROCM%"
cd /d "%~dp0"
build-rocm\tiner-train.exe data\train_v4.txt ^
  --tok build\v4.tok ^
  --size xl15 --precision fp16w ^
  --max-bytes 4000000 ^
  --seq 128 --batch 32 --microbatch 32 ^
  --steps 10 --log-every 1 --no-save ^
  --out build\benchmark-rx9060xt-1.5b
exit /b %ERRORLEVEL%
