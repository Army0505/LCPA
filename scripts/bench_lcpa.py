#!/usr/bin/env python3
import argparse
import json
import os
import sys
import time
import cv2
import numpy as np
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from cph import per_image_minmax
from rgcpf import LCPA, _load_compat, imread_gray_y

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.path.join(ROOT, 'ckpts', 'lcpa_clean.pth'))
    ap.add_argument('--width', type=int, default=1024)
    ap.add_argument('--height', type=int, default=768)
    ap.add_argument('--warmup', type=int, default=50)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--e2e-n', type=int, default=20)
    ap.add_argument('--ir_dir', default='dataset/test/M3FD/ir')
    ap.add_argument('--vis_dir', default='dataset/test/M3FD/rgb')
    ap.add_argument('--out_dir', default='/tmp/bench_lcpa_out')
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck = torch.load(a.ckpt, map_location=dev)
    model = LCPA().to(dev).eval()
    _load_compat(model, ck['model'])
    model.fixed_lo = ck.get('fixed_lo')
    model.fixed_hi = ck.get('fixed_hi')
    model.ablate_gains = bool(ck.get('ablate_gains'))
    I = torch.rand(1, 1, a.height, a.width, device=dev)
    V = torch.rand(1, 1, a.height, a.width, device=dev)
    with torch.no_grad():
        for _ in range(a.warmup):
            per_image_minmax(model(I, V))
        torch.cuda.synchronize()
        (s, e) = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        s.record()
        for _ in range(a.iters):
            per_image_minmax(model(I, V))
        e.record()
        torch.cuda.synchronize()
        fwd_ms = s.elapsed_time(e) / a.iters
    idx = lambda d: {os.path.splitext(f)[0]: f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in ('.png', '.jpg', '.bmp')}
    (ix, vx) = (idx(a.ir_dir), idx(a.vis_dir))
    stems = sorted(set(ix) & set(vx))[:a.e2e_n]
    os.makedirs(a.out_dir, exist_ok=True)
    for s in stems[:2]:
        (ir, y, bgr) = imread_gray_y(os.path.join(a.ir_dir, ix[s]), os.path.join(a.vis_dir, vx[s]))
        with torch.no_grad():
            It = torch.from_numpy(ir[None, None].astype(np.float32) / 255.0).to(dev)
            Vt = torch.from_numpy(y[None, None].astype(np.float32) / 255.0).to(dev)
            Fn = per_image_minmax(model(It, Vt))
            torch.cuda.synchronize()
    times = []
    for s in stems:
        t0 = time.perf_counter()
        (ir, y, bgr) = imread_gray_y(os.path.join(a.ir_dir, ix[s]), os.path.join(a.vis_dir, vx[s]))
        It = torch.from_numpy(ir[None, None].astype(np.float32) / 255.0).to(dev)
        Vt = torch.from_numpy(y[None, None].astype(np.float32) / 255.0).to(dev)
        with torch.no_grad():
            Fn = per_image_minmax(model(It, Vt))
        ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        ycc[:, :, 0] = np.clip(Fn[0, 0].cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(a.out_dir, s + '.png'), cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR))
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    res = {'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', 'size': [a.width, a.height], 'dtype': 'float32', 'batch': 1, 'forward_ms_mean': float(fwd_ms), 'e2e_ms_mean': float(np.mean(times)), 'e2e_ms_median': float(np.median(times)), 'e2e_n': len(times)}
    print(json.dumps(res, indent=2))
if __name__ == '__main__':
    main()
