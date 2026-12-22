#!/usr/bin/env python3
import argparse
import json
import torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lo', type=float, default=0.35)
    ap.add_argument('--hi', type=float, default=1.4)
    ap.add_argument('--width', type=int, default=1024)
    ap.add_argument('--height', type=int, default=768)
    ap.add_argument('--warmup', type=int, default=50)
    ap.add_argument('--iters', type=int, default=200)
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    I = torch.rand(1, 1, a.height, a.width, device=dev)
    V = torch.rand(1, 1, a.height, a.width, device=dev)

    def fixed(i, v):
        g = i + v
        return torch.clamp((g - a.lo) / (a.hi - a.lo + 1e-06), 0.0, 1.0)
    with torch.no_grad():
        for _ in range(a.warmup):
            fixed(I, V)
        torch.cuda.synchronize()
        (s, e) = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        s.record()
        for _ in range(a.iters):
            fixed(I, V)
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e) / a.iters
    print(json.dumps({'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', 'size': [a.width, a.height], 'dtype': 'float32', 'batch': 1, 'lo': a.lo, 'hi': a.hi, 'forward_ms_mean': float(ms)}, indent=2))
if __name__ == '__main__':
    main()
