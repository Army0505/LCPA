#!/usr/bin/env python3
import argparse
import json
import os
import sys
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
(H, W) = (768, 1024)

def time_model(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    (s, e) = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['pia', 'ff', 'cdd', 'ydtr'])
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--iters', type=int, default=20)
    a = ap.parse_args()
    dev = torch.device('cuda')
    if a.method == 'pia':
        d = os.path.join(ROOT, 'paper', 'PIAFusion_pytorch')
        sys.path.insert(0, d)
        from models.fusion_model import PIAFusion
        m = PIAFusion().to(dev).eval()
        m.load_state_dict(torch.load(os.path.join(d, 'pretrained', 'fusion_model_epoch_29.pth'), map_location='cpu'))
        x1 = torch.rand(1, 1, H, W, device=dev)
        x2 = torch.rand(1, 1, H, W, device=dev)
        fn = lambda : m(x1, x2)
    elif a.method == 'ff':
        d = os.environ.get('FREEFUSION_DIR', os.path.join(ROOT, 'external', 'FreeFusion'))
        sys.path.insert(0, d)
        from MMFNet import MMFNet
        m = MMFNet(8).to(dev).eval()
        ck = torch.load(os.path.join(d, 'checkpoints', 'whu', 'model_whu.pth'), map_location='cpu')
        if 'state_dict' in ck:
            ck = ck['state_dict']
        ck = {k[7:] if k.startswith('module.') else k: v for (k, v) in ck.items()}
        m.load_state_dict(ck, strict=True)
        x1 = torch.rand(1, 1, H, W, device=dev)
        x2 = torch.rand(1, 1, H, W, device=dev)
        fn = lambda : m(x1, x2)
    elif a.method == 'cdd':
        d = os.path.join(ROOT, 'paper', 'MMIF-CDDFuse')
        sys.path.insert(0, d)
        import torch.nn as nn
        from net import Restormer_Encoder, Restormer_Decoder, BaseFeatureExtraction, DetailFeatureExtraction
        Enc = nn.DataParallel(Restormer_Encoder()).to(dev)
        Dec = nn.DataParallel(Restormer_Decoder()).to(dev)
        BF = nn.DataParallel(BaseFeatureExtraction(dim=64, num_heads=8)).to(dev)
        DF = nn.DataParallel(DetailFeatureExtraction(num_layers=1)).to(dev)
        ck = torch.load(os.path.join(d, 'models', 'CDDFuse_IVF.pth'), map_location='cpu')
        Enc.load_state_dict(ck['DIDF_Encoder'])
        Dec.load_state_dict(ck['DIDF_Decoder'])
        BF.load_state_dict(ck['BaseFuseLayer'])
        DF.load_state_dict(ck['DetailFuseLayer'])
        for x in (Enc, Dec, BF, DF):
            x.eval()
        x1 = torch.rand(1, 1, H, W, device=dev)
        x2 = torch.rand(1, 1, H, W, device=dev)

        def fn():
            (vB, vD, _) = Enc(x2)
            (iB, iD, _) = Enc(x1)
            fB = BF(vB + iB)
            fD = DF(vD + iD)
            (fus, _) = Dec(x2, fB, fD)
            return fus
        j = (Enc, Dec, BF, DF)
        m = None
    else:
        d = os.path.join(ROOT, 'paper', 'YDTR')
        sys.path.insert(0, d)
        from Networks.net import MODEL as net
        m = net(in_channel=1).to(dev).eval()
        m.load_state_dict(torch.load(os.path.join(d, 'models', 'model_10.pth'), map_location='cpu'))
        x1 = torch.rand(1, 1, H, W, device=dev)
        x2 = torch.rand(1, 1, H, W, device=dev)
        fn = lambda : m(x1, x2)
    with torch.no_grad():
        ms = time_model(fn, a.warmup, a.iters)
    print(json.dumps({'method': a.method, 'size': [W, H], 'dtype': 'float32', 'batch': 1, 'forward_ms_mean': float(ms)}))
if __name__ == '__main__':
    main()
