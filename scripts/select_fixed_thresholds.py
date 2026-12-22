#!/usr/bin/env python3
import argparse
import os
import sys
import cv2
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from test_metric.Evaluator import Evaluator
IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp')

def idx(d):
    return {os.path.splitext(f)[0]: f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in IMG_EXT}

def read224(path):
    im = cv2.imread(path)
    g = np.round(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)).astype(np.float32)
    return cv2.resize(g, (224, 224))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ir_dir', default='dataset/train/M3FD/ir/target')
    ap.add_argument('--vis_dir', default='dataset/train/M3FD/rgb/target')
    ap.add_argument('--exclude', default='00000,00016')
    ap.add_argument('--n', type=int, default=120)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    (ix, vx) = (idx(a.ir_dir), idx(a.vis_dir))
    excl = {s for s in a.exclude.split(',') if s}
    stems = sorted((set(ix) & set(vx)) - excl)
    rng = np.random.default_rng(a.seed)
    stems = rng.choice(stems, size=min(a.n, len(stems)), replace=False)
    imgs = []
    for s in stems:
        ir_u8 = cv2.imread(os.path.join(a.ir_dir, ix[s]), cv2.IMREAD_GRAYSCALE)
        bgr = cv2.imread(os.path.join(a.vis_dir, vx[s]))
        ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        I = ir_u8.astype(np.float32) / 255.0
        V = ycc[:, :, 0].astype(np.float32) / 255.0
        G = I + V
        ir224 = cv2.resize(ir_u8.astype(np.float32), (224, 224))
        vi224 = read224(os.path.join(a.vis_dir, vx[s]))
        imgs.append((ycc, G, ir224, vi224))
    best = None
    for lo in [0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55]:
        for hi in [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]:
            vals = []
            for (ycc, G, ir224, vi224) in imgs:
                F = np.clip((G - lo) / (hi - lo), 0.0, 1.0)
                (mn, mx) = (float(F.min()), float(F.max()))
                F = (F - mn) / (mx - mn + 1e-06) * 255.0
                y = ycc.copy()
                y[:, :, 0] = np.clip(F, 0, 255).astype(np.uint8)
                g = np.round(cv2.cvtColor(cv2.cvtColor(y, cv2.COLOR_YCrCb2BGR), cv2.COLOR_BGR2GRAY)).astype(np.float32)
                fi = cv2.resize(g, (224, 224))
                (l2, h2) = (float(fi.min()), float(fi.max()))
                if h2 > l2:
                    fi = (fi - l2) / (h2 - l2) * 255.0
                vals.append(Evaluator.SCD(fi, ir224, vi224))
            m = float(np.mean(vals))
            if best is None or m > best[0]:
                best = (m, lo, hi)
    print(f'best train SCD={best[0]:.4f} l={best[1]} h={best[2]}', flush=True)
if __name__ == '__main__':
    main()
