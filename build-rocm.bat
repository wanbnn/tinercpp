@echo off
REM build-rocm.bat — configura e compila o backend ROCm no Windows.
REM Requer: AMD HIP SDK (ROCm 6.4+) e um toolset MSVC (VS 2022/2026) p/ os
REM headers da STL. Usa o clang do HIP SDK + Ninja (empacotado com o VS).
setlocal
set "ROCM=C:\Program Files\AMD\ROCm\6.4"
set "VCVARS=C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
set "NINJA=C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
set "SRC=%~dp0"

call "%VCVARS%" >nul 2>&1
cd /d "%SRC%"
set "HIP_PATH=%ROCM%"
set "PATH=%ROCM%\bin;%NINJA%;%PATH%"

if /I "%1"=="clean" rmdir /s /q build-rocm 2>nul

cmake -S . -B build-rocm -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DTINER_BACKEND=rocm ^
  -DTINER_OPENMP=OFF ^
  -DCMAKE_C_COMPILER="%ROCM%\bin\clang.exe" ^
  -DCMAKE_CXX_COMPILER="%ROCM%\bin\clang++.exe" ^
  -DTINER_HIP_ARCH=gfx1200 || exit /b 1

cmake --build build-rocm -j || exit /b 1
echo BUILD_OK
