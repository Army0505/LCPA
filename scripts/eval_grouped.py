#!/usr/bin/env python3
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
KEYS = ['EN', 'SD', 'SF', 'AG', 'SCD', 'VIF', 'MI', 'Qabf', 'FMI']

def init_worker():
    import cv2
    cv2.setNumThreads(1)

def attenuation(src_i, src_v, fused_gray):
    import cv2
    import numpy as np
    from test_metric.Evaluator import Evaluator as E

    def comp(x):
        (g, a) = E.Qabf_getArray(x)
        return (g, a)
    (gi, ai) = comp(src_i)
    (gv, av) = comp(src_v)
    g = np.maximum(gi, gv)
    inner = np.zeros(g.shape, bool)
    inner[2:-2, 2:-2] = True
    mask = inner & (g >= np.percentile(g[inner], 90)) & (g > 0)

    def dot(x, y):
        dx = cv2.Sobel(x, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(x, cv2.CV_32F, 0, 1)
        ex = cv2.Sobel(y, cv2.CV_32F, 1, 0)
        ey = cv2.Sobel(y, cv2.CV_32F, 0, 1)
        return (dx * ex + dy * ey) / np.maximum(gi * gv, 1e-06)
    opp = mask & (np.minimum(gi, gv) >= 0.5 * g) & (dot(src_i, src_v) < -0.8660254)
    (h, _) = comp(fused_gray)
    n_opp = int(opp.sum())
    n_weak = int((opp & (h < 0.5 * g)).sum())
    return (n_opp, n_weak)

def one(task):
    (tag, fused_dir, stem, ir_dir, vis_dir) = task
    from test_metric.Evaluator import Evaluator, image_read_cv2
    from fmi import fmi_pixel
    ir = image_read_cv2(f'{ir_dir}/{stem}.png', 'GRAY')
    vi = image_read_cv2(f'{vis_dir}/{stem}.png', 'GRAY')
    fi = image_read_cv2(f'{fused_dir}/{stem}.png', 'GRAY')
    (lo, hi) = (float(fi.min()), float(fi.max()))
    if hi > lo:
        fi = (fi - lo) / (hi - lo) * 255.0
    row = {'EN': float(Evaluator.EN(fi)), 'SD': float(Evaluator.SD(fi)), 'SF': float(Evaluator.SF(fi)), 'AG': float(Evaluator.AG(fi)), 'SCD': float(Evaluator.SCD(fi, ir, vi)), 'VIF': float(Evaluator.VIFF(fi, ir, vi)), 'MI': float(Evaluator.MI(fi, ir, vi)), 'Qabf': float(Evaluator.Qabf(fi, ir, vi)), 'FMI': float(fmi_pixel(fi / 255.0, ir / 255.0, vi / 255.0))}
    (n_opp, n_weak) = attenuation(ir, vi, fi)
    return (tag, stem, row, n_opp, n_weak)

def main():
    parser = argparse.ArgumentParser(description='Evaluate saved PNG pairs at 224 x 224')
    parser.add_argument('--ir_dir', default='dataset/train/M3FD/ir/target')
    parser.add_argument('--vis_dir', default='dataset/train/M3FD/rgb/target')
    parser.add_argument('--stems_file', default=ROOT / 'splits/m3fd_grouped_val.txt')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--fused', required=True)
    parser.add_argument('--csv', required=True)
    a = parser.parse_args()
    stems = Path(a.stems_file).read_text().split()
    if not stems or len(set(stems)) != len(stems):
        parser.error('Expected a non-empty list of unique image identifiers')
    tasks = [('fusion', a.fused, s, a.ir_dir, a.vis_dir) for s in stems]
    totals = dict.fromkeys(KEYS, 0.0)
    opp = weak = 0
    with ProcessPoolExecutor(a.workers, initializer=init_worker) as pool, open(a.csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['stem', *KEYS, 'opposing', 'attenuated'])
        for (_, name, metrics, n, k) in pool.map(one, tasks):
            writer.writerow([name, *[metrics[key] for key in KEYS], n, k])
            for key in KEYS:
                totals[key] += metrics[key]
            opp += n
            weak += k
    means = {k: v / len(stems) for (k, v) in totals.items()}
    means.update(n=len(stems), attenuation224=weak / opp if opp else None)
    print(json.dumps(means, indent=2))
if __name__ == '__main__':
    main()
