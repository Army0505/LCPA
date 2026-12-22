#!/usr/bin/env python3
import argparse
import os
import sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from test_metric.Evaluator import Evaluator, image_read_cv2
from fmi import fmi_pixel
IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp')

def _index(d):
    return {os.path.splitext(f)[0]: f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in IMG_EXT}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fused', required=True, help='Folder of fused images')
    ap.add_argument('--dataset', required=True, help='Dataset root containing ir/ and rgb/')
    ap.add_argument('--n', type=int, default=None, help='Evaluate first N images (default: all)')
    ap.add_argument('--normalize', action='store_true', help='Per-image min-max normalisation (applied to all methods equally)')
    ap.add_argument('--full', action='store_true', help='Also compute fidelity metrics MI / Qabf / FMI_pixel (slower)')
    ap.add_argument('--csv', default=None, help='Write per-image metric rows to this CSV (for metric↔downstream analysis)')
    ap.add_argument('--exclude', default='', help='Comma-separated stems to exclude (e.g. 00000,00016)')
    a = ap.parse_args()
    ir_dir = os.path.join(a.dataset, 'ir')
    vi_dir = os.path.join(a.dataset, 'rgb')
    (ir_idx, vi_idx) = (_index(ir_dir), _index(vi_dir))
    files = sorted((os.path.join(a.fused, f) for f in os.listdir(a.fused) if os.path.splitext(f)[1].lower() in IMG_EXT))
    if a.n:
        files = files[:a.n]
    keys = ['EN', 'SD', 'SF', 'AG', 'SCD', 'VIF']
    if a.full:
        keys += ['MI', 'Qabf', 'FMI']
    acc = {k: [] for k in keys}
    rows = [] if a.csv else None
    excl = {s.strip() for s in a.exclude.split(',') if s.strip()}
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        if stem in excl or stem not in ir_idx or stem not in vi_idx:
            continue
        ir = image_read_cv2(os.path.join(ir_dir, ir_idx[stem]), 'GRAY')
        vi = image_read_cv2(os.path.join(vi_dir, vi_idx[stem]), 'GRAY')
        fi = image_read_cv2(f, 'GRAY')
        if a.normalize:
            (lo, hi) = (float(fi.min()), float(fi.max()))
            if hi > lo:
                fi = (fi - lo) / (hi - lo) * 255.0
        row = {'image': stem}
        row['EN'] = Evaluator.EN(fi)
        row['SD'] = Evaluator.SD(fi)
        row['SF'] = Evaluator.SF(fi)
        row['AG'] = Evaluator.AG(fi)
        row['SCD'] = Evaluator.SCD(fi, ir, vi)
        row['VIF'] = Evaluator.VIFF(fi, ir, vi)
        if a.full:
            row['MI'] = Evaluator.MI(fi, ir, vi)
            row['Qabf'] = Evaluator.Qabf(fi, ir, vi)
            row['FMI'] = fmi_pixel(fi / 255.0, ir / 255.0, vi / 255.0)
        for k in keys:
            acc[k].append(row[k])
        if rows is not None:
            rows.append(row)
            if len(rows) % 50 == 0:
                print(f'  metrics {len(rows)}/{len(files)}', flush=True)
    if not acc['EN']:
        print('ERROR: no overlapping images', file=sys.stderr)
        return 1
    r = {k: float(np.mean(v)) for (k, v) in acc.items()}
    print(f"{'n':>5}" + ''.join((f'{k:>8}' for k in keys)))
    print(f"{len(acc['EN']):>5}" + ''.join((f'{r[k]:>8.3f}' for k in keys)))
    if rows is not None:
        import csv
        with open(a.csv, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=['image'] + keys)
            w.writeheader()
            w.writerows(rows)
        print(f'CSV {a.csv} ({len(rows)} rows)', flush=True)
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
