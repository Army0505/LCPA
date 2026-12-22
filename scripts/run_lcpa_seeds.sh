#!/bin/bash
set -u
ROOT="${LCPA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="${PYTHON:-python3}"
DATA_ROOT="${LCPA_DATA_ROOT:-$ROOT/dataset}"
cd "$ROOT" || exit 1
for s in 0 1 2; do
  echo "[$(date +%T)] train seed $s"
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" scripts/rgcpf.py --mode train --out /tmp/lcpa_seed$s --seed $s --epochs 20 --batch 8 --crop 384 --exclude 00000,00016
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" scripts/rgcpf.py --mode fuse --ckpt /tmp/lcpa_seed$s/rgcpf.pth --split test --out /tmp/det/fused/test/lcpa_seed$s
done
for s in 0 1 2; do
  "$PY" scripts/eval_six_metrics.py --fused /tmp/det/fused/test/lcpa_seed$s --dataset "$DATA_ROOT/test/M3FD" --normalize > /tmp/eval_lcpa_seed$s.log 2>&1 &
done
wait
echo SEEDS_DONE
