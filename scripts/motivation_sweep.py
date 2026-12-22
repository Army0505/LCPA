#!/usr/bin/env python3
import argparse
import json
import os
import sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from test_metric.Evaluator import Evaluator, image_read_cv2
IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp')

def idx(d):
    return {os.path.splitext(f)[0]: f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in IMG_EXT}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--ir_sub', default='ir')
    ap.add_argument('--vis_sub', default='rgb')
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()
    (ir_dir, vi_dir) = (os.path.join(a.dataset, a.ir_sub), os.path.join(a.dataset, a.vis_sub))
    (ix, vx) = (idx(ir_dir), idx(vi_dir))
    stems = sorted(set(ix) & set(vx))
    if a.limit:
        stems = stems[:a.limit]
    alphas = [0.1 * k for k in range(1, 10)]
    raw = {al: [] for al in alphas}
    norm = {al: [] for al in alphas}
    (add_raw, add_norm) = ([], [])
    (rho, sI, sV) = ([], [], [])
    for (n, s) in enumerate(stems):
        I = image_read_cv2(os.path.join(ir_dir, ix[s]), 'GRAY').astype(np.float32)
        V = image_read_cv2(os.path.join(vi_dir, vx[s]), 'GRAY').astype(np.float32)
        rho.append(np.corrcoef(I.ravel(), V.ravel())[0, 1])
        sI.append(I.std())
        sV.append(V.std())
        for al in alphas:
            F = al * I + (1 - al) * V
            raw[al].append(Evaluator.SCD(F, I, V))
            (lo, hi) = (float(F.min()), float(F.max()))
            Fn = (F - lo) / (hi - lo) * 255.0 if hi > lo else F
            norm[al].append(Evaluator.SCD(Fn, I, V))
        S = I + V
        add_raw.append(Evaluator.SCD(S, I, V))
        (lo, hi) = (float(S.min()), float(S.max()))
        Sn = (S - lo) / (hi - lo) * 255.0 if hi > lo else S
        add_norm.append(Evaluator.SCD(Sn, I, V))
        if (n + 1) % 500 == 0:
            print(f'  {n + 1}/{len(stems)}', flush=True)
    out = {'n': len(stems), 'alphas': alphas, 'raw_mean': [float(np.mean(raw[al])) for al in alphas], 'norm_mean': [float(np.mean(norm[al])) for al in alphas], 'add_raw_mean': float(np.mean(add_raw)), 'add_norm_mean': float(np.mean(add_norm)), 'mean_rho': float(np.mean(rho)), 'mean_sigma_I': float(np.mean(sI)), 'mean_sigma_V': float(np.mean(sV))}
    (sI_a, sV_a, rho_a) = (np.array(sI), np.array(sV), np.array(rho))
    den = np.sqrt(sI_a ** 2 + sV_a ** 2 - 2 * rho_a * sI_a * sV_a)
    out['formula_mean'] = float(np.mean((1 - rho_a) * (sI_a + sV_a) / den))
    with open(a.out, 'w') as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
if __name__ == '__main__':
    main()
