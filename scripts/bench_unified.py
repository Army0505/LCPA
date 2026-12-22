#!/usr/bin/env python3
"""Unified latency benchmark for all methods in Table 11.

One protocol for every method:
- one RTX A6000, FP32, batch size 1, 1024x768 input pair
- forward: synthetic GPU inputs; each of 5 runs = 50 warm-up + 200 timed
  iterations measured with CUDA events; report per-run means, median and range
- end-to-end: read a fixed 1024x768 M3FD test pair from disk, preprocess, fuse,
  reconstruct the output image and write a PNG per iteration, with
  torch.cuda.synchronize() included in every timed iteration; same 50/200/5
  run structure; report per-run means, median and range
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import cv2
import imageio
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get('LCPA_DATA_ROOT', str(ROOT / 'dataset')))
H, W = 768, 1024


def find_file(d, stem):
    for ext in ('.png', '.jpg', '.jpeg', '.bmp'):
        p = Path(d) / (stem + ext)
        if p.is_file():
            return str(p)
    raise FileNotFoundError(str(d) + '/' + stem)


def measure_forward(fn, warmup, iters, runs):
    per_run = []
    for _ in range(runs):
        with torch.no_grad():
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                fn()
            e.record()
            torch.cuda.synchronize()
        per_run.append(s.elapsed_time(e) / iters)
    return per_run


def measure_e2e(fn, warmup, iters, runs):
    per_run = []
    for _ in range(runs):
        with torch.no_grad():
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            ts = []
            for _ in range(iters):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
        per_run.append(statistics.mean(ts))
    return per_run


def summarize(per_run):
    return {'runs_ms': per_run, 'median_ms': statistics.median(per_run),
            'range_ms': [min(per_run), max(per_run)]}


def build(method, dev, stem, out_dir):
    torch.manual_seed(1234)
    ir_path = find_file(DATA_ROOT / 'test' / 'M3FD' / 'ir', stem)
    rgb_path = find_file(DATA_ROOT / 'test' / 'M3FD' / 'rgb', stem)
    out_path = str(Path(out_dir) / (stem + '.png'))

    if method in ('lcpa', 'fixed'):
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / 'scripts'))
        from cph import per_image_minmax
        from rgcpf import LCPA, _load_compat, imread_gray_y
        I = torch.rand(1, 1, H, W, device=dev)
        V = torch.rand(1, 1, H, W, device=dev)
        if method == 'lcpa':
            ck = torch.load(str(ROOT / 'ckpts' / 'lcpa_clean.pth'), map_location=dev)
            model = LCPA().to(dev).eval()
            _load_compat(model, ck['model'])
            model.fixed_lo = ck.get('fixed_lo')
            model.fixed_hi = ck.get('fixed_hi')
            model.ablate_gains = bool(ck.get('ablate_gains'))

            def run(i, v):
                return per_image_minmax(model(i, v))
        else:
            lo, hi = 0.35, 1.40

            def run(i, v):
                f = torch.clamp((i + v - lo) / (hi - lo + 1e-06), 0.0, 1.0)
                return per_image_minmax(f)

        def fwd():
            return run(I, V)

        def e2e():
            ir, y, bgr = imread_gray_y(ir_path, rgb_path)
            It = torch.from_numpy(ir[None, None].astype(np.float32) / 255.0).to(dev)
            Vt = torch.from_numpy(y[None, None].astype(np.float32) / 255.0).to(dev)
            Fn = run(It, Vt)
            ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
            ycc[:, :, 0] = np.clip(Fn[0, 0].cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            cv2.imwrite(out_path, cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR))

    elif method == 'pia':
        pia_dir = os.environ.get('PIAFUSION_DIR', str(ROOT / 'paper' / 'PIAFusion_pytorch'))
        sys.path.insert(0, pia_dir)
        from models.common import YCrCb2RGB, RGB2YCrCb, clamp
        from models.fusion_model import PIAFusion
        from PIL import Image
        from torchvision import transforms
        to_tensor = transforms.ToTensor()
        model = PIAFusion().to(dev)
        model.load_state_dict(torch.load(os.path.join(pia_dir, 'pretrained', 'fusion_model_epoch_29.pth'), map_location='cpu'))
        model.eval()
        x1 = torch.rand(1, 1, H, W, device=dev)
        x2 = torch.rand(1, 1, H, W, device=dev)

        def fwd():
            return model(x1, x2)

        def e2e():
            inf = to_tensor(Image.open(ir_path).convert('L')).unsqueeze(0).to(dev)
            vis = to_tensor(Image.open(rgb_path)).to(dev)
            vis_y, vis_cb, vis_cr = RGB2YCrCb(vis)
            fused = clamp(model(vis_y.unsqueeze(0), inf))
            rgb_out = YCrCb2RGB(fused[0], vis_cb, vis_cr)
            arr = (rgb_out.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            imageio.imwrite(out_path, arr)

    elif method == 'ff':
        ff_dir = os.environ.get('FREEFUSION_DIR', str(ROOT / 'paper' / 'FreeFusion'))
        sys.path.insert(0, ff_dir)
        import kornia
        from MMFNet import MMFNet
        from PIL import Image
        import torchvision.transforms.functional as TF
        weights = os.environ.get('FREEFUSION_WEIGHTS', os.path.join(ff_dir, 'checkpoints', 'whu', 'model_whu.pth'))
        model = MMFNet(8)
        ck = torch.load(weights, map_location='cpu')
        if isinstance(ck, dict) and 'state_dict' in ck:
            ck = ck['state_dict']
        ck = {k[7:] if k.startswith('module.') else k: v for k, v in ck.items()}
        model.load_state_dict(ck, strict=True)
        model = nn.DataParallel(model).to(dev).eval()
        x1 = torch.rand(1, 1, H, W, device=dev)
        x2 = torch.rand(1, 1, H, W, device=dev)

        def fwd():
            return model(x1, x2)

        def e2e():
            ir = TF.to_tensor(Image.open(ir_path).convert('RGB')).unsqueeze(0).to(dev)
            rgb = TF.to_tensor(Image.open(rgb_path).convert('RGB')).unsqueeze(0).to(dev)
            hsv = kornia.color.rgb_to_hsv(rgb)
            _, _, _, _, _, fus = model(ir[:, :1], hsv[:, 2:])
            fus_hsv = torch.cat((hsv[:, 0:1], hsv[:, 1:2], torch.clamp(fus, 0, 1)), dim=1)
            fus_rgb = torch.clamp(kornia.color.hsv_to_rgb(fus_hsv), 0, 1)
            arr = fus_rgb.permute(0, 2, 3, 1)[0].cpu().numpy()
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
            imageio.imwrite(out_path, np.uint8(255.0 * arr))

    elif method == 'cdd':
        cdd_dir = os.environ.get('CDDFUSE_DIR', str(ROOT / 'paper' / 'MMIF-CDDFuse'))
        sys.path.insert(0, cdd_dir)
        from net import Restormer_Encoder, Restormer_Decoder, BaseFeatureExtraction, DetailFeatureExtraction

        def image_read_cv2(path, mode='RGB'):
            img = imageio.v2.imread(path)
            if mode == 'GRAY':
                if img.ndim == 3:
                    img = np.dot(img[..., :3], [0.299, 0.587, 0.114])
                return img.astype(np.float32) / 255.0
            return img

        Encoder = nn.DataParallel(Restormer_Encoder()).to(dev)
        Decoder = nn.DataParallel(Restormer_Decoder()).to(dev)
        BaseFuse = nn.DataParallel(BaseFeatureExtraction(dim=64, num_heads=8)).to(dev)
        DetailFuse = nn.DataParallel(DetailFeatureExtraction(num_layers=1)).to(dev)
        ck = torch.load(os.path.join(cdd_dir, 'models', 'CDDFuse_IVF.pth'), map_location='cpu')
        ck['DIDF_Encoder'] = ck['DIDF_Encoder']
        Encoder.load_state_dict(ck['DIDF_Encoder'])
        Decoder.load_state_dict(ck['DIDF_Decoder'])
        BaseFuse.load_state_dict(ck['BaseFuseLayer'])
        DetailFuse.load_state_dict(ck['DetailFuseLayer'])
        for m in (Encoder, Decoder, BaseFuse, DetailFuse):
            m.eval()
        x1 = torch.rand(1, 1, H, W, device=dev)
        x2 = torch.rand(1, 1, H, W, device=dev)

        def fuse(vi_t, ir_t):
            vB, vD, _ = Encoder(vi_t)
            iB, iD, _ = Encoder(ir_t)
            fB = BaseFuse(vB + iB)
            fD = DetailFuse(vD + iD)
            fus, _ = Decoder(vi_t, fB, fD)
            return fus

        def fwd():
            return fuse(x2, x1)

        def e2e():
            ir = image_read_cv2(ir_path, 'GRAY')[None, None]
            vi = image_read_cv2(rgb_path, 'GRAY')[None, None]
            fus = fuse(torch.FloatTensor(vi).to(dev), torch.FloatTensor(ir).to(dev))
            fus = (fus - fus.min()) / (fus.max() - fus.min() + 1e-8)
            out = (fus.squeeze().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            imageio.imwrite(out_path, out)

    elif method == 'ydtr':
        ydtr_dir = os.environ.get('YDTR_DIR', str(ROOT / 'paper' / 'YDTR'))
        sys.path.insert(0, ydtr_dir)
        from Networks.net import MODEL as net
        from PIL import Image
        from torchvision import transforms
        model = net(in_channel=1).to(dev)
        model.load_state_dict(torch.load(os.path.join(ydtr_dir, 'models', 'model_10.pth'), map_location='cpu'))
        model.eval()
        tran = transforms.ToTensor()
        x1 = torch.rand(1, 1, H, W, device=dev)
        x2 = torch.rand(1, 1, H, W, device=dev)

        def fwd():
            return model(x1, x2)

        def e2e():
            ir_t = tran(Image.open(ir_path).convert('L')).unsqueeze(0).to(dev)
            vi_t = tran(Image.open(rgb_path).convert('L')).unsqueeze(0).to(dev)
            out = model(ir_t, vi_t)
            arr = (np.squeeze(out.detach().cpu().numpy()) * 255).clip(0, 255).astype(np.uint8)
            imageio.imwrite(out_path, arr)

    elif method == 'up':
        up_dir = os.environ.get('UPFUSION_DIR', str(ROOT / 'external' / 'UP-Fusion'))
        up_weights = os.environ.get('UPFUSION_WEIGHTS', os.path.join(up_dir, 'up_weights.pth'))
        sys.path.insert(0, up_dir)
        import clip
        from model.framework import UPFusion
        from skimage import img_as_ubyte
        import torch.nn.functional as F
        cm, _ = clip.load('ViT-B/32', device=dev)
        cm.eval()
        model = nn.DataParallel(UPFusion().to(dev))
        model.load_state_dict(torch.load(up_weights, map_location=dev)['AWF'], strict=False)
        model.eval()
        prompt = ['The image contains multiple views of the same scene captured from different modalities, '
                  'each providing complementary information. Focus on preserving fine details, semantic '
                  'structures, and key regions that contribute to understanding the scene.']
        with torch.no_grad():
            tc = cm.encode_text(clip.tokenize(prompt).to(dev)).to(torch.float32)
        vi = torch.rand(1, 3, H, W, device=dev)
        ir = torch.rand(1, 1, H, W, device=dev)

        def fwd():
            return model(vi, ir, tc, epoch=None)

        def e2e():
            v_img = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
            v_t = torch.from_numpy(cv2.cvtColor(v_img, cv2.COLOR_BGR2RGB)).float().div(255.).permute(2, 0, 1).unsqueeze(0).to(dev)
            i_img = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)
            i_t = torch.from_numpy(i_img).float().div(255.).unsqueeze(0).unsqueeze(0).to(dev)
            _, _, h, w = v_t.shape
            mlt = 8
            Hp = (h + mlt - 1) // mlt * mlt
            Wp = (w + mlt - 1) // mlt * mlt
            v_t = F.pad(v_t, (0, Wp - w, 0, Hp - h), 'reflect')
            i_t = F.pad(i_t, (0, Wp - w, 0, Hp - h), 'reflect')
            o = torch.clamp(model(v_t, i_t, tc, epoch=None), 0, 1)
            o = o[:, :, :h, :w].permute(0, 2, 3, 1).cpu().numpy()[0]
            rgb = img_as_ubyte(o)
            cv2.imwrite(out_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    elif method == 'pcd':
        pcd_dir = os.environ.get('PCDFUSION_DIR', str(ROOT / 'external' / 'PCDFusion'))
        sys.path.insert(0, pcd_dir)
        from dataclasses import fields
        from models.fusion_model import FusionModelConfig, build_model
        from data.transforms import get_paired_transforms, remove_padding
        from utils.utils import load_yaml
        from PIL import Image
        cfg = load_yaml(os.path.join(pcd_dir, 'weights', 'train_config.yaml'))
        mc = cfg.get('model', {})
        names = {f.name for f in fields(FusionModelConfig)}
        model = build_model(FusionModelConfig(**{k: v for k, v in mc.items() if k in names})).to(dev)
        ck = torch.load(os.path.join(pcd_dir, 'weights', 'best.pth'), map_location=dev, weights_only=True)
        model.load_state_dict(ck.get('model', ck.get('student', ck)), strict=True)
        model.eval()
        tf = get_paired_transforms('test', pad_multiple=32)
        xv = torch.rand(1, 3, H, W, device=dev)
        xi = torch.rand(1, 1, H, W, device=dev)

        def fwd():
            return model(xv, xi)

        def e2e():
            img_ir = Image.open(ir_path).convert('L')
            img_vis = Image.open(rgb_path).convert('RGB')
            o = tf(img_ir, img_vis)
            x_ir = o['ir'].unsqueeze(0).to(dev)
            x_vis = o['vis'].unsqueeze(0).to(dev)
            y_hat = model(x_vis, x_ir)
            fused_rgb = model.compose_rgb(x_vis, y_hat, clamp=True)[0]
            fused = remove_padding(fused_rgb.cpu(), o['pad_hw'])
            Image.fromarray((fused.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)).save(out_path)

    else:
        raise SystemExit('unknown method ' + method)

    return fwd, e2e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['lcpa', 'fixed', 'pia', 'ff', 'cdd', 'ydtr', 'up', 'pcd'])
    ap.add_argument('--stem', default='00008', help='fixed 1024x768 M3FD test pair for the end-to-end loop')
    ap.add_argument('--warmup', type=int, default=50)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--runs', type=int, default=5)
    ap.add_argument('--out-dir', default='/tmp/bench_unified_out')
    ap.add_argument('--out', default=None)
    ap.add_argument('--forward-only', action='store_true')
    ap.add_argument('--e2e-only', action='store_true')
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA device required')
    dev = torch.device('cuda')
    out_dir = Path(a.out_dir) / a.method
    out_dir.mkdir(parents=True, exist_ok=True)
    fwd, e2e = build(a.method, dev, a.stem, str(out_dir))
    res = {
        'method': a.method,
        'device': torch.cuda.get_device_name(0),
        'torch': str(torch.__version__),
        'dtype': 'float32',
        'batch': 1,
        'size': [W, H],
        'warmup': a.warmup,
        'iterations': a.iters,
        'runs': a.runs,
        'stem': a.stem,
    }
    if not a.e2e_only:
        per = measure_forward(fwd, a.warmup, a.iters, a.runs)
        res['forward'] = summarize(per)
        print('forward', json.dumps(res['forward']), flush=True)
    if not a.forward_only:
        per = measure_e2e(e2e, a.warmup, a.iters, a.runs)
        res['e2e'] = summarize(per)
        print('e2e', json.dumps(res['e2e']), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2) + '\n')
        print('wrote', a.out, flush=True)


if __name__ == '__main__':
    main()
