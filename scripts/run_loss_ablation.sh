#!/bin/bash
set -u
ROOT="${LCPA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="${PYTHON:-python3}"
DATA_ROOT="${LCPA_DATA_ROOT:-$ROOT/dataset}"
cd "$ROOT" || exit 1
for spec in "no_scd:0:0.2:0.3:0.5" "no_ssim:1:0:0.3:0.5" "no_grad:1:0.2:0:0.5" "no_std:1:0.2:0.3:0"; do
  IFS=: read name wscd wssim wgrad wstd <<< "$spec"
  echo "[$(date +%T)] train $name"
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" scripts/rgcpf.py --mode train --out /tmp/abl_$name --seed 1234 --epochs 20 --batch 8 --crop 384 --exclude 00000,00016 --w_scd $wscd --w_ssim $wssim --w_grad $wgrad --w_std $wstd
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" scripts/rgcpf.py --mode fuse --ckpt /tmp/abl_$name/rgcpf.pth --split test --out /tmp/det/fused/test/abl_$name
done
for name in no_scd no_ssim no_grad no_std; do
  "$PY" scripts/eval_six_metrics.py --fused /tmp/det/fused/test/abl_$name --dataset "$DATA_ROOT/test/M3FD" --normalize > /tmp/eval_abl_$name.log 2>&1 &
done
wait
echo ABL_DONE
