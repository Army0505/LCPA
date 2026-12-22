#!/usr/bin/env bash
# Driver for the main commands of the LCPA reproducibility package.
# Usage: bash scripts/run_all.sh [stage]
# Stages: train | fuse | grouped | controls | bootstrap | latency | paired | all (default: all)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python3}"
DATA="${LCPA_DATA_ROOT:-$ROOT/dataset}"
OUT="${LCPA_OUT:-/tmp/lcpa_repro_out}"
STAGE="${1:-all}"

run_stage() {
case "$1" in
train)
  "$PY" scripts/rgcpf.py --mode train --out /tmp/lcpa_clean --seed 1234 --epochs 20 --batch 8 --crop 384 --exclude 00000,00016
  "$PY" scripts/rgcpf.py --mode train --out /tmp/lcpa_whu_clean --epochs 20 --batch 8 --crop 320 --ir_dir /tmp/whu_crop_clean/ir --vis_dir /tmp/whu_crop_clean/vis
  "$PY" scripts/rgcpf.py --mode train --out /tmp/lcpa_potsdam --epochs 20 --batch 8 --crop 320 --ir_dir /tmp/potsdam_crop/train/ir --vis_dir /tmp/potsdam_crop/train/vis
  bash scripts/run_2x2_ablation.sh
  ;;
fuse)
  "$PY" scripts/rgcpf.py --mode fuse --ckpt ckpts/lcpa_clean.pth --split test --out "$OUT/fused/test/lcpa_clean"
  "$PY" scripts/eval_six_metrics.py --fused "$OUT/fused/test/lcpa_clean" --dataset "$DATA/test/M3FD" --normalize
  ;;
grouped)
  "$PY" scripts/rgcpf.py --mode train --stems_file splits/m3fd_grouped_train.txt --out "$OUT/grouped/global"
  "$PY" scripts/rgcpf.py --mode fuse --split train --ckpt next_round/ckpts/global.pth --stems_file splits/m3fd_grouped_val.txt --out "$OUT/grouped/fused"
  "$PY" scripts/eval_grouped.py --fused "$OUT/grouped/fused" --csv "$OUT/grouped/global_metrics.csv"
  ;;
controls)
  "$PY" scripts/fuse_convex_sum.py --ir_dir "$DATA/test/M3FD/ir" --vis_dir "$DATA/test/M3FD/rgb" --out "$OUT/fused/test/sumnorm_clean"
  "$PY" scripts/fuse_sum_variants.py --rule p98 --split test --out "$OUT/fused/test/p98"
  "$PY" scripts/select_fixed_thresholds.py --n 120 --seed 0 --exclude 00000,00016
  "$PY" scripts/eval_six_metrics.py --fused "$OUT/fused/test/sumnorm_clean" --dataset "$DATA/test/M3FD" --normalize
  ;;
bootstrap)
  "$PY" scripts/motivation_sweep.py --dataset "$DATA/test/M3FD" --out "$OUT/metrics/sweep_m3fd.json"
  "$PY" scripts/grouped_bootstrap.py --dataset "$DATA/test/whu" --fused "$OUT/fused/test/lcpa_whu_clean" --fused2 "$OUT/fused/test/FreeFusion" --group scene --n-boot 5000
  ;;
latency)
  for m in lcpa fixed pia ff cdd ydtr up pcd; do
    "$PY" scripts/bench_unified.py --method "$m" --out "$OUT/metrics/bench_unified_${m}.json"
  done
  ;;
paired)
  "$PY" scripts/rgcpf.py --mode fuse --ckpt ckpts/lcpa_clean.pth --split test --out "$OUT/fused/test/lcpa_spatial_orig"
  "$PY" scripts/rgcpf.py --mode fuse --ckpt ckpts/lcpa_clean.pth --split test --spatial_mean --out "$OUT/fused/test/lcpa_spatial_mean"
  "$PY" scripts/eval_pair_full.py --fused "$OUT/fused/test/lcpa_spatial_orig" --dataset "$DATA/test/M3FD" --csv "$OUT/metrics/spatial_orig.csv"
  "$PY" scripts/eval_pair_full.py --fused "$OUT/fused/test/lcpa_spatial_mean" --dataset "$DATA/test/M3FD" --csv "$OUT/metrics/spatial_mean.csv"
  "$PY" scripts/analyze_paired_diff.py --base "$OUT/metrics/spatial_orig.csv" --variant "$OUT/metrics/spatial_mean.csv" --out "$OUT/metrics/spatial_mean_paired.json"
  ;;
all)
  for s in train fuse grouped controls bootstrap latency paired; do
    echo "== $s =="
    run_stage "$s"
  done
  ;;
*)
  echo "Unknown stage: $1" >&2
  echo "Stages: train fuse grouped controls bootstrap latency paired all" >&2
  exit 2
  ;;
esac
}

run_stage "$STAGE"
