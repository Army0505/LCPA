#!/usr/bin/env python3
"""Prepare DroneVehicle train/val images: crop the 100-px border and pair RGB/IR.

Output:
  <out>/<split>/rgb/<stem>.jpg   640x512
  <out>/<split>/ir/<stem>.jpg    640x512

Labels are not written here. run_dv.py prepare converts the original XML
annotations (extracted/<split>/<split>labelr) for train, val and test with one
routine, so every split uses the same conversion from the infrared-side labels.
"""
import argparse
import os

import cv2


def idx(d):
    return {os.path.splitext(f)[0]: f for f in os.listdir(d)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.environ.get('DRONEVEHICLE_ROOT','') + '/extracted' if os.environ.get('DRONEVEHICLE_ROOT') else None)
    ap.add_argument('--out', default=os.environ.get('DRONEVEHICLE_ROOT','') + '/dv' if os.environ.get('DRONEVEHICLE_ROOT') else None)
    ap.add_argument('--splits', default='train,val')
    ap.add_argument('--border', type=int, default=100)
    a = ap.parse_args()
    if not a.root or not a.out:
        ap.error('Provide --root and --out or set DRONEVEHICLE_ROOT')
    W, H = 640, 512
    for split in a.splits.split(','):
        base = os.path.join(a.root, split)
        rgb_dir = os.path.join(base, f'{split}img')
        ir_dir = os.path.join(base, f'{split}imgr')
        rgbx, irx = idx(rgb_dir), idx(ir_dir)
        stems = sorted(set(rgbx) & set(irx))
        for sub in ('rgb', 'ir'):
            os.makedirs(os.path.join(a.out, split, sub), exist_ok=True)
        n_pairs = 0
        for i, s in enumerate(stems):
            rgb = cv2.imread(os.path.join(rgb_dir, rgbx[s]))
            ir = cv2.imread(os.path.join(ir_dir, irx[s]), cv2.IMREAD_GRAYSCALE)
            if rgb is None or ir is None:
                continue
            rgb = rgb[a.border:a.border + H, a.border:a.border + W]
            ir = ir[a.border:a.border + H, a.border:a.border + W]
            cv2.imwrite(os.path.join(a.out, split, 'rgb', s + '.jpg'), rgb)
            cv2.imwrite(os.path.join(a.out, split, 'ir', s + '.jpg'), ir)
            n_pairs += 1
            if (i + 1) % 500 == 0:
                print(f'  {split} {i + 1}/{len(stems)} pairs={n_pairs}', flush=True)
        print(f'{split}: {n_pairs} pairs -> {a.out}/{split}', flush=True)


if __name__ == '__main__':
    main()
