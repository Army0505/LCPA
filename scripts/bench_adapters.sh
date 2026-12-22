#!/bin/bash
set -u
ROOT="${LCPA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="${PYTHON:-python3}"
DATA_ROOT="${LCPA_DATA_ROOT:-$ROOT/dataset}"
IR="${LCPA_M3FD_IR:-$DATA_ROOT/test/M3FD/ir}"
RGB="${LCPA_M3FD_RGB:-$DATA_ROOT/test/M3FD/rgb}"
OUT="${LCPA_BENCH_OUT:-/tmp/bench_adapters_out}"
ADAPTER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/adapters"
cd "$ROOT" || exit 1
for m in piafusion freefusion cddfuse ydtr; do
  rm -rf "$OUT/$m" && mkdir -p "$OUT/$m"
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" "$ADAPTER_DIR/fuse_${m}.py" --ir "$IR" --rgb "$RGB" --out "$OUT/$m" --limit 20 2>&1 | grep -E "done in|\[.*\] [0-9]+ images"
done
