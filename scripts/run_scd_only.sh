#!/bin/bash
set -u
ROOT="${LCPA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="${PYTHON:-python3}"
DATA_ROOT="${LCPA_DATA_ROOT:-$ROOT/dataset}"
WHU_CROP_DIR="${WHU_CROP_DIR:-/tmp/whu_crop_clean}"
POTSDAM_CROP_DIR="${POTSDAM_CROP_DIR:-/tmp/potsdam_crop}"
cd "$ROOT" || exit 1
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" scripts/rgcpf.py --mode train --out /tmp/abl_scdonly_m3fd --seed 1234 --epochs 20 --batch 8 --crop 384 --exclude 00000,00016 --w_scd 1 --w_ssim 0 --w_grad 0 --w_std 0
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" scripts/rgcpf.py --mode fuse --ckpt /tmp/abl_scdonly_m3fd/rgcpf.pth --split test --out /tmp/det/fused/test/abl_scdonly_m3fd
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" scripts/rgcpf.py --mode train --out /tmp/abl_scdonly_whu --epochs 20 --batch 8 --crop 320 --ir_dir "$WHU_CROP_DIR/ir" --vis_dir "$WHU_CROP_DIR/vis" --w_scd 1 --w_ssim 0 --w_grad 0 --w_std 0
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" scripts/rgcpf.py --mode fuse --ckpt /tmp/abl_scdonly_whu/rgcpf.pth --out /tmp/det/fused/test/abl_scdonly_whu --ir_dir "$DATA_ROOT/test/whu/ir" --vis_dir "$DATA_ROOT/test/whu/rgb"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" scripts/rgcpf.py --mode train --out /tmp/abl_scdonly_pots --epochs 20 --batch 8 --crop 320 --ir_dir "$POTSDAM_CROP_DIR/train/ir" --vis_dir "$POTSDAM_CROP_DIR/train/vis" --w_scd 1 --w_ssim 0 --w_grad 0 --w_std 0
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" scripts/rgcpf.py --mode fuse --ckpt /tmp/abl_scdonly_pots/rgcpf.pth --out /tmp/det/fused/test/abl_scdonly_pots --ir_dir "$POTSDAM_CROP_DIR/test/ir" --vis_dir "$POTSDAM_CROP_DIR/test/vis"
"$PY" scripts/eval_six_metrics.py --fused /tmp/det/fused/test/abl_scdonly_m3fd --dataset "$DATA_ROOT/test/M3FD" --normalize > /tmp/eval_scdonly_m3fd.log 2>&1 &
"$PY" scripts/eval_six_metrics.py --fused /tmp/det/fused/test/abl_scdonly_whu --dataset "$DATA_ROOT/test/whu" --normalize > /tmp/eval_scdonly_whu.log 2>&1 &
"$PY" scripts/eval_six_metrics.py --fused /tmp/det/fused/test/abl_scdonly_pots --dataset "$POTSDAM_CROP_DIR/test" --normalize > /tmp/eval_scdonly_pots.log 2>&1 &
wait
echo SCDONLY_DONE
