#!/usr/bin/env bash
# Receita de 3 estágios do LargeX-1.1 (57M, preset large, vocab 16k).
#   estágio-1  fluência/morfologia  (pretrain PT reduzido + Q&A + R1 math)
#   estágio-2  SFT chat             (alpaca PT + R1 math + resumos XLSum)
#   estágio-3  DPO suave            (alinhamento sem colapsar diversidade)
# Roda na GPU (motor on-device CUDA). Logs em build/largeX11_*.log.
set -e
cd "$(dirname "$0")/.."
export PATH="$PATH:/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/bin/x64:/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/bin"
TRAIN=./build-cuda/Release/tiner-train.exe
RLHF=./build-cuda/Release/tiner-rlhf.exe
TOK=build/largex11.tok

S1_STEPS=${1:-2500}
S2_STEPS=${2:-1500}

echo "############ ESTÁGIO 1 — pretrain (fluência) $S1_STEPS passos ############"
$TRAIN data/largex11_pretrain.txt --tok $TOK --size large \
  --seq 512 --batch 8 --steps $S1_STEPS --lr 3e-4 --max-bytes 100000000 \
  --save-every 800 --out build/largex11_s1 2>&1 | tee build/largeX11_s1.log

echo "############ ESTÁGIO 2 — SFT chat $S2_STEPS passos ############"
$TRAIN data/largex11_sft.txt --init build/largex11_s1 --size large \
  --seq 512 --batch 8 --steps $S2_STEPS --lr 1.5e-4 --max-bytes 60000000 \
  --save-every 600 --out build/largex11_s2 2>&1 | tee build/largeX11_s2.log

echo "############ ESTÁGIO 3 — DPO suave ############"
$RLHF dpo build/largex11_s2 build/largeX11 data/prefs.txt \
  --steps 35 --beta 0.5 --lr 5e-6 --batch 4 2>&1 | tee build/largeX11_dpo.log

echo "############ PRONTO -> build/largeX11.{tnm,tok} ############"
ls -la build/largeX11.tnm build/largeX11.tok
