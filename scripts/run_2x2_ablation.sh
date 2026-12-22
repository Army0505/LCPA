#!/bin/bash
set -u
ROOT="${LCPA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="${PYTHON:-python3}"
DATA_ROOT="${LCPA_DATA_ROOT:-$ROOT/dataset}"
LCPA_CKPT="${LCPA_CKPT:-$ROOT/ckpts/lcpa_clean.pth}"
cd "$ROOT" || exit 1
FIX_LO=0.35; FIX_HI=1.40
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" scripts/rgcpf.py --mode train --out /tmp/abl_2x2_UL --seed 1234 --epochs 20 --batch 8 --crop 384 --exclude 00000,00016 --ablate_gains
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" scripts/rgcpf.py --mode fuse --ckpt /tmp/abl_2x2_UL/rgcpf.pth --split test --out /tmp/det/fused/test/abl_2x2_UL
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" scripts/rgcpf.py --mode train --out /tmp/abl_2x2_LF --seed 1234 --epochs 20 --batch 8 --crop 384 --exclude 00000,00016 --fix_lo $FIX_LO --fix_hi $FIX_HI
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" scripts/rgcpf.py --mode fuse --ckpt /tmp/abl_2x2_LF/rgcpf.pth --split test --out /tmp/det/fused/test/abl_2x2_LF
mkdir -p /tmp/abl_2x2_UF && cp "$LCPA_CKPT" /tmp/abl_2x2_UF/rgcpf.pth
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" scripts/rgcpf.py --mode fuse --ckpt /tmp/abl_2x2_UF/rgcpf.pth --split test --out /tmp/det/fused/test/abl_2x2_UF --ablate_gains --fix_lo $FIX_LO --fix_hi $FIX_HI
for m in abl_2x2_UL abl_2x2_LF abl_2x2_UF; do
  "$PY" scripts/eval_six_metrics.py --fused /tmp/det/fused/test/$m --dataset "$DATA_ROOT/test/M3FD" --normalize > /tmp/eval_2x2_${m#abl_2x2_}.log 2>&1 &
done
wait
echo 2X2_DONE
