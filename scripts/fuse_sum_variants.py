#!/usr/bin/env python3
"""Generate additive-complementary fusion with percentile dynamic-range allocation.

F_Y = minmax(clip(IR + Y(VIS), lo, hi)), chroma taken from VIS.  Fusing the
luminance channel keeps the additive (complementarity-preserving) structure
while the percentile knee removes only the extreme tail, so the image keeps a
near-unit scale after the standard per-image min-max normalisation.

Rules:
  pXX        hi = pXX of (IR+Y), lo = min
  pXXboth    hi = pXX, lo = p(100-XX)
  pXXsharp   pXX then unsharp mask on Y

Usage:
  python scripts/fuse_sum_variants.py --split test --rule p98 --out results/det/fused_test/p98
"""
import argparse
import os

import cv2
import numpy as np

IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp')


def idx(d):
    return {os.path.splitext(f)[0]: f for f in os.listdir(d)
            if os.path.splitext(f)[1].lower() in IMG_EXT}


def fuse_one(ir_path, rgb_path, rule, sharp=0.0):
    ir = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    bgr = cv2.imread(rgb_path)
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y = ycc[:, :, 0].astype(np.float32)
    x = ir + y

    if rule.endswith('both'):
        p = float(rule[1:-4])
        hi, lo = np.percentile(x, p), np.percentile(x, 100 - p)
    else:
        p = float(rule[1:])
        hi, lo = np.percentile(x, p), float(x.min())
    x = np.clip(x, lo, hi)
    if hi > lo:
        x = (x - lo) / (hi - lo) * 255.0
    if sharp > 0:
        blur = cv2.GaussianBlur(x, (0, 0), 1.0)
        x = np.clip(x + sharp * (x - blur), 0.0, 255.0)
    ycc[:, :, 0] = np.clip(x, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, choices=['train', 'test'])
    ap.add_argument('--rule', required=True, help='p90 | p95 | p98 | p98both | p98sharp')
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()

    root = os.path.join('dataset', a.split, 'M3FD')
    if a.split == 'train':
        ir_dir = os.path.join(root, 'ir', 'target')
        rgb_dir = os.path.join(root, 'rgb', 'target')
    else:
        ir_dir, rgb_dir = os.path.join(root, 'ir'), os.path.join(root, 'rgb')
    irx, vix = idx(ir_dir), idx(rgb_dir)
    stems = sorted(set(irx) & set(vix))
    if a.limit:
        stems = stems[:a.limit]
    os.makedirs(a.out, exist_ok=True)

    sharp = 0.5 if a.rule.endswith('sharp') else 0.0
    base = a.rule[:-5] if a.rule.endswith('sharp') else a.rule
    for n, s in enumerate(stems):
        im = fuse_one(os.path.join(ir_dir, irx[s]), os.path.join(rgb_dir, vix[s]), base, sharp)
        cv2.imwrite(os.path.join(a.out, s + '.png'), im)
        if (n + 1) % 500 == 0:
            print(f'  {n + 1}/{len(stems)}', flush=True)
    print(f'wrote {len(stems)} -> {a.out}', flush=True)


if __name__ == '__main__':
    main()
