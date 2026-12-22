#!/usr/bin/env python3
import argparse
import os
import sys
import cv2
import numpy as np
import torch
import torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from rgcpf import LCPA, _load_compat, imread_gray_y
IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp')

def idx(d):
    return {os.path.splitext(f)[0]: f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in IMG_EXT}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--ir_dir', required=True)
    ap.add_argument('--vis_dir', required=True)
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck = torch.load(a.ckpt, map_location=dev)
    model = LCPA().to(dev).eval()
    _load_compat(model, ck['model'])
    (ix, vx) = (idx(a.ir_dir), idx(a.vis_dir))
    stems = sorted(set(ix) & set(vx))
    lo = float(torch.sigmoid(model.lo_raw) * 0.8)
    hi = float(1 + torch.sigmoid(model.hi_raw) * 1.5)
    if ck.get('fixed_lo') is not None:
        (lo, hi) = (ck['fixed_lo'], ck['fixed_hi'])
    (low, high) = ([], [])
    with torch.no_grad():
        for s in stems:
            (ir, y, _) = imread_gray_y(os.path.join(a.ir_dir, ix[s]), os.path.join(a.vis_dir, vx[s]))
            I = torch.from_numpy(ir[None, None].astype(np.float32) / 255.0).to(dev)
            V = torch.from_numpy(y[None, None].astype(np.float32) / 255.0).to(dev)
            x = torch.cat([I, V], dim=1)
            f = model.trunk(F.avg_pool2d(x, model.scale))
            out = model.head(f)
            out = F.interpolate(out, size=I.shape[-2:], mode='bilinear', align_corners=False)
            (da, db, dd) = out.chunk(3, dim=1)
            if model.ablate_gains or ck.get('ablate_gains'):
                da = torch.zeros_like(da)
                db = torch.zeros_like(db)
                dd = torch.zeros_like(dd)
            G = (1.0 + 0.6 * torch.tanh(da)) * I + (1.0 + 0.6 * torch.tanh(db)) * V + 0.2 * torch.tanh(dd)
            low.append(float((G < lo).float().mean()))
            high.append(float((G > hi).float().mean()))
    print(f'n={len(stems)} lo={lo:.3f} hi={hi:.3f} low_clip={100 * np.mean(low):.2f}% high_clip={100 * np.mean(high):.2f}%')
if __name__ == '__main__':
    main()
