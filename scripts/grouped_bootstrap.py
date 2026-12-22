#!/usr/bin/env python3
import argparse
import os
import sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from test_metric.Evaluator import Evaluator, image_read_cv2
IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp')

def idx(d):
    return {os.path.splitext(f)[0]: f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in IMG_EXT}

def group_of(stem, mode):
    if mode == 'scene':
        return stem.split('_')[0]
    return '_'.join(stem.split('_')[:4])

def eval_one(path):
    fi = image_read_cv2(path, 'GRAY')
    (lo, hi) = (float(fi.min()), float(fi.max()))
    if hi > lo:
        fi = (fi - lo) / (hi - lo) * 255.0
    return fi

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--fused', required=True)
    ap.add_argument('--fused2', default=None, help='optional second method for paired difference CI')
    ap.add_argument('--group', choices=['scene', 'tile'], default='scene')
    ap.add_argument('--n-boot', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    (ir_dir, vi_dir) = (os.path.join(a.dataset, 'ir'), os.path.join(a.dataset, 'rgb'))
    (ix, vx, fx) = (idx(ir_dir), idx(vi_dir), idx(a.fused))
    f2 = idx(a.fused2) if a.fused2 else None
    stems = sorted(set(ix) & set(vx) & set(fx))
    (g1, g2) = ({}, {})
    (all1, all2) = ([], [])
    for s in stems:
        ir = image_read_cv2(os.path.join(ir_dir, ix[s]), 'GRAY')
        vi = image_read_cv2(os.path.join(vi_dir, vx[s]), 'GRAY')
        fi = eval_one(os.path.join(a.fused, fx[s]))
        v1 = Evaluator.SCD(fi, ir, vi)
        g = group_of(s, a.group)
        g1.setdefault(g, []).append(v1)
        all1.append(v1)
        if f2 is not None and s in f2:
            vj = Evaluator.SCD(eval_one(os.path.join(a.fused2, f2[s])), ir, vi)
            g2.setdefault(g, []).append(v1 - vj)
            all2.append(v1 - vj)
    gnames = sorted(g1)
    m1 = np.array([np.mean(g1[g]) for g in gnames])
    c1 = np.array([len(g1[g]) for g in gnames])
    rng = np.random.default_rng(a.seed)
    boots = []
    for _ in range(a.n_boot):
        pick = rng.integers(0, len(gnames), len(gnames))
        boots.append(np.sum(m1[pick] * c1[pick]) / np.sum(c1[pick]))
    boots = np.array(boots)
    print(f'n={len(all1)} groups={len(gnames)} mean={np.mean(all1):.4f} grouped_boot_95%=[{np.percentile(boots, 2.5):.4f},{np.percentile(boots, 97.5):.4f}]')
    if all2:
        gnames2 = sorted(g2)
        m2 = np.array([np.mean(g2[g]) for g in gnames2])
        c2 = np.array([len(g2[g]) for g in gnames2])
        b2 = []
        for _ in range(a.n_boot):
            pick = rng.integers(0, len(gnames2), len(gnames2))
            b2.append(np.sum(m2[pick] * c2[pick]) / np.sum(c2[pick]))
        b2 = np.array(b2)
        print(f'paired diff (fused - fused2): n={len(all2)} mean={np.mean(all2):.4f} grouped_boot_95%=[{np.percentile(b2, 2.5):.4f},{np.percentile(b2, 97.5):.4f}]')
if __name__ == '__main__':
    main()
