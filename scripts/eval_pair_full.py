#!/usr/bin/env python3
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

import argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from test_metric.Evaluator import Evaluator, image_read_cv2
from fmi import fmi_pixel


def work(args):
    fused, dataset, stem = args
    ir_path = os.path.join(dataset, 'ir', stem + '.png')
    vi_path = os.path.join(dataset, 'rgb', stem + '.png')
    if not (os.path.exists(ir_path) and os.path.exists(vi_path)):
        for ext in ('.jpg', '.jpeg', '.bmp'):
            if os.path.exists(os.path.join(dataset, 'ir', stem + ext)):
                ir_path = os.path.join(dataset, 'ir', stem + ext)
            if os.path.exists(os.path.join(dataset, 'rgb', stem + ext)):
                vi_path = os.path.join(dataset, 'rgb', stem + ext)
    ir = image_read_cv2(ir_path, 'GRAY')
    vi = image_read_cv2(vi_path, 'GRAY')
    fi = image_read_cv2(fused, 'GRAY')
    lo = float(fi.min())
    hi = float(fi.max())
    if hi > lo:
        fi = (fi - lo) / (hi - lo) * 255.0
    row = {'image': stem}
    row['EN'] = Evaluator.EN(fi)
    row['SD'] = Evaluator.SD(fi)
    row['SF'] = Evaluator.SF(fi)
    row['AG'] = Evaluator.AG(fi)
    row['SCD'] = Evaluator.SCD(fi, ir, vi)
    row['VIF'] = Evaluator.VIFF(fi, ir, vi)
    row['MI'] = Evaluator.MI(fi, ir, vi)
    row['Qabf'] = Evaluator.Qabf(fi, ir, vi)
    row['FMI'] = fmi_pixel(fi / 255.0, ir / 255.0, vi / 255.0)
    return row


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--fused', required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--csv', required=True)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    (fused_dir, dataset, out_csv) = (a.fused, a.dataset, a.csv)
    ext = ('.png', '.jpg', '.jpeg', '.bmp')
    stems = sorted(os.path.splitext(f)[0] for f in os.listdir(fused_dir)
                   if os.path.splitext(f)[1].lower() in ext)
    tasks = [(os.path.join(fused_dir, stem + '.png'), dataset, stem) for stem in stems]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(work, tasks, chunksize=2), 1):
            rows.append(r)
            if i % 100 == 0:
                print(f'metrics {i}/{len(tasks)}', flush=True)
    keys = ['image', 'EN', 'SD', 'SF', 'AG', 'SCD', 'VIF', 'MI', 'Qabf', 'FMI']
    with open(out_csv, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print('wrote', out_csv, len(rows), flush=True)
