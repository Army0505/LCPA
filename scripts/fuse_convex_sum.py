#!/usr/bin/env python3
import argparse
import os
import cv2
import numpy as np
IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp')

def idx(d):
    return {os.path.splitext(f)[0]: f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in IMG_EXT}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ir_dir', required=True)
    ap.add_argument('--vis_dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--exclude', default='')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    excl = {s.strip() for s in a.exclude.split(',') if s.strip()}
    (ix, vx) = (idx(a.ir_dir), idx(a.vis_dir))
    stems = sorted((set(ix) & set(vx)) - excl)
    for s in stems:
        ir = cv2.imread(os.path.join(a.ir_dir, ix[s]), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        bgr = cv2.imread(os.path.join(a.vis_dir, vx[s]))
        ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        y = ycc[:, :, 0].astype(np.float32)
        x = ir + y
        (lo, hi) = (float(x.min()), float(x.max()))
        if hi > lo:
            x = (x - lo) / (hi - lo) * 255.0
        ycc[:, :, 0] = np.clip(x, 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(a.out, s + '.png'), cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR))
    print(f'wrote {len(stems)} -> {a.out}', flush=True)
if __name__ == '__main__':
    main()
