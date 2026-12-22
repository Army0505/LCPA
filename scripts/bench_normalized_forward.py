#!/usr/bin/env python3
"""Forward timing for normalized luminance output of LCPA and fixed clipping."""
import argparse
import json
import os
import statistics
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from cph import per_image_minmax
from rgcpf import LCPA, _load_compat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.path.join(ROOT, 'ckpts', 'lcpa_clean.pth'))
    ap.add_argument('--width', type=int, default=1024)
    ap.add_argument('--height', type=int, default=768)
    ap.add_argument('--warmup', type=int, default=50)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--runs', type=int, default=5)
    ap.add_argument('--lo', type=float, default=0.35)
    ap.add_argument('--hi', type=float, default=1.40)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit('CUDA device required')
    dev = torch.device('cuda')
    ckpt = torch.load(a.ckpt, map_location=dev)
    model = LCPA().to(dev).eval()
    _load_compat(model, ckpt['model'])
    model.fixed_lo = ckpt.get('fixed_lo')
    model.fixed_hi = ckpt.get('fixed_hi')
    model.ablate_gains = bool(ckpt.get('ablate_gains'))

    def fixed(i, v):
        g = i + v
        f = torch.clamp((g - a.lo) / (a.hi - a.lo + 1e-06), 0.0, 1.0)
        return per_image_minmax(f)

    def lcpa(i, v):
        return per_image_minmax(model(i, v))

    def measure(fn, x1, x2):
        with torch.no_grad():
            for _ in range(a.warmup):
                fn(x1, x2)
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(a.iters):
                fn(x1, x2)
            e.record()
            torch.cuda.synchronize()
        return s.elapsed_time(e) / a.iters

    torch.manual_seed(1234)
    x1 = torch.rand(1, 1, a.height, a.width, device=dev)
    x2 = torch.rand(1, 1, a.height, a.width, device=dev)
    funcs = [('lcpa_normalized', lcpa), ('fixed_normalized', fixed)]
    times = {name: [] for name, _ in funcs}
    for run in range(a.runs):
        order = funcs if run % 2 == 0 else list(reversed(funcs))
        for name, fn in order:
            times[name].append(measure(fn, x1, x2))
    res = {
        'device': torch.cuda.get_device_name(0),
        'torch': str(torch.__version__),
        'dtype': 'float32',
        'size': [a.width, a.height],
        'batch': 1,
        'warmup': a.warmup,
        'iterations': a.iters,
        'runs': a.runs,
        'lo': a.lo,
        'hi': a.hi,
        'lcpa_normalized_ms': times['lcpa_normalized'],
        'fixed_normalized_ms': times['fixed_normalized'],
        'lcpa_normalized_median_ms': statistics.median(times['lcpa_normalized']),
        'fixed_normalized_median_ms': statistics.median(times['fixed_normalized']),
    }
    print(json.dumps(res, indent=2))
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(res, fh, indent=2)
            fh.write('\n')


if __name__ == '__main__':
    main()
