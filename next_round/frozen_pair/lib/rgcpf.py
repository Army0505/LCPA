#!/usr/bin/env python3
import argparse
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from cph import per_image_minmax, scd_surrogate
IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp')

class LCPA(nn.Module):

    def __init__(self, ch=24, scale=4, local=False, eps=0.25):
        super().__init__()
        self.scale = int(scale)
        self.trunk = nn.Sequential(nn.Conv2d(2, ch, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(ch, ch, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(ch, ch, 3, 1, 1), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(ch, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.lo_raw = nn.Parameter(torch.tensor(-1.2))
        self.hi_raw = nn.Parameter(torch.tensor(0.4))
        self.local_thresh = bool(local)
        self.thr_eps = float(eps)
        if self.local_thresh:
            self.thr_head = nn.Conv2d(ch, 2, 1)
            nn.init.zeros_(self.thr_head.weight)
            nn.init.zeros_(self.thr_head.bias)
        self.ablate_gains = False
        self.fixed_lo = None
        self.fixed_hi = None
        self.thr_mean = False

    def forward(self, I, V):
        x = torch.cat([I, V], dim=1)
        f = self.trunk(F.avg_pool2d(x, self.scale))
        out = self.head(f)
        out = F.interpolate(out, size=I.shape[-2:], mode='bilinear', align_corners=False)
        (da, db, dd) = out.chunk(3, dim=1)
        if self.ablate_gains:
            da = torch.zeros_like(da)
            db = torch.zeros_like(db)
            dd = torch.zeros_like(dd)
        G = (1.0 + torch.tanh(da) * 0.6) * I + (1.0 + torch.tanh(db) * 0.6) * V + torch.tanh(dd) * 0.2
        if self.fixed_lo is None:
            if self.local_thresh:
                t = self.thr_head(f)
                t = F.interpolate(t, size=I.shape[-2:], mode='bilinear', align_corners=False)
                if self.thr_mean:
                    t = t.mean(dim=(2, 3), keepdim=True)
                t = self.thr_eps * torch.tanh(t)
                (dl, dh) = t.chunk(2, dim=1)
                lo = 0.8 * torch.sigmoid(self.lo_raw + dl)
                hi = 1.0 + 1.5 * torch.sigmoid(self.hi_raw + dh)
            else:
                lo = torch.sigmoid(self.lo_raw) * 0.8
                hi = 1.0 + torch.sigmoid(self.hi_raw) * 1.5
        else:
            (lo, hi) = (self.fixed_lo, self.fixed_hi)
        return torch.clamp((G - lo) / (hi - lo + 1e-06), 0.0, 1.0)
RGCPF = LCPA

def _filter_stems(stems, path):
    if not path:
        return stems
    with open(path) as fh:
        keep = {line.strip() for line in fh if line.strip()}
    return [s for s in stems if s in keep]

def _load_compat(model, state):
    sd = dict(state)
    sd.pop('knee.k', None)
    sd.pop('knee.s', None)
    if 'head.weight' in sd and sd['head.weight'].shape[0] == 4:
        sd['head.weight'] = sd['head.weight'][:3]
    if 'head.bias' in sd and sd['head.bias'].shape[0] == 4:
        sd['head.bias'] = sd['head.bias'][:3]
    (missing, unexpected) = model.load_state_dict(sd, strict=False)
    if missing:
        raise RuntimeError(f'missing keys: {missing}')
    if unexpected:
        raise RuntimeError(f'unexpected keys: {unexpected}')

def imread_gray_y(ir_path, rgb_path):
    ir = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)
    bgr = cv2.imread(rgb_path)
    y = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    return (ir, y, bgr)

def grad_magnitude(t):
    gx = (t[:, :, :, 1:] - t[:, :, :, :-1]).abs()
    gy = (t[:, :, 1:, :] - t[:, :, :-1, :]).abs()
    return gx[:, :, :-1, :] + gy[:, :, :, :-1]

def grad_loss(Fn, I, V, grad_scale=1.1, multiscale=False, levels=(1, 2, 4)):
    if not multiscale:
        return (grad_magnitude(Fn) - grad_scale * torch.maximum(grad_magnitude(I), grad_magnitude(V))).abs().mean()
    vals = []
    for k in levels:
        if k == 1:
            (a, b, c) = (Fn, I, V)
        else:
            a = F.avg_pool2d(Fn, k)
            b = F.avg_pool2d(I, k)
            c = F.avg_pool2d(V, k)
        vals.append((grad_magnitude(a) - grad_scale * torch.maximum(grad_magnitude(b), grad_magnitude(c))).abs().mean())
    return torch.stack(vals).mean()

def train(args):
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    root = 'dataset/train/M3FD'
    ir_dir = args.ir_dir or os.path.join(root, 'ir', 'target')
    rgb_dir = args.vis_dir or os.path.join(root, 'rgb', 'target')
    idx = lambda d: {os.path.splitext(f)[0]: f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in IMG_EXT}
    (irx, vix) = (idx(ir_dir), idx(rgb_dir))
    stems = sorted(set(irx) & set(vix))
    excl = {s.strip() for s in str(getattr(args, 'exclude', '')).split(',') if s.strip()}
    if excl:
        stems = [s for s in stems if s not in excl]
    stems = _filter_stems(stems, getattr(args, 'stems_file', None))
    model = LCPA(scale=int(getattr(args, 'scale', 4)), local=bool(getattr(args, 'local_thresh', False)), eps=float(getattr(args, 'thr_eps', 0.25))).to(dev)
    model.ablate_gains = bool(args.ablate_gains)
    model.fixed_lo = args.fix_lo
    model.fixed_hi = args.fix_hi
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    import kornia
    ssim_loss = kornia.losses.SSIMLoss(window_size=11, reduction='mean')
    crop = int(args.crop)
    rng = np.random.default_rng(int(args.seed))
    steps = max(1, len(stems) // args.batch)
    print(f'LCPA stems={len(stems)} steps/epoch={steps}', flush=True)
    for ep in range(args.epochs):
        perm = rng.permutation(len(stems))
        run = 0.0
        for it in range(steps):
            (bi, bv) = ([], [])
            for j in perm[it * args.batch:(it + 1) * args.batch]:
                s = stems[j]
                (ir, y, _) = imread_gray_y(os.path.join(ir_dir, irx[s]), os.path.join(rgb_dir, vix[s]))
                (h, w) = ir.shape
                if h < crop or w < crop:
                    sc = max(crop / h, crop / w)
                    (nh, nw) = (int(round(h * sc)), int(round(w * sc)))
                    ir = cv2.resize(ir, (nw, nh))
                    y = cv2.resize(y, (nw, nh))
                    (h, w) = ir.shape
                y0 = rng.integers(0, max(1, h - crop))
                x0 = rng.integers(0, max(1, w - crop))
                bi.append(ir[y0:y0 + crop, x0:x0 + crop])
                bv.append(y[y0:y0 + crop, x0:x0 + crop])
            I = torch.from_numpy(np.stack(bi)[:, None].astype(np.float32) / 255.0).to(dev)
            V = torch.from_numpy(np.stack(bv)[:, None].astype(np.float32) / 255.0).to(dev)
            Fraw = model(I, V)
            Fn = per_image_minmax(Fraw)
            l_scd = scd_surrogate(Fn, I, V)
            l_ssim = ssim_loss(Fn, I) + ssim_loss(Fn, V)
            l_grad = grad_loss(Fn, I, V, grad_scale=args.grad_scale, multiscale=bool(getattr(args, 'grad_ms', False)))
            l_std = (Fn.std(dim=(1, 2, 3)) - args.target_std).pow(2).mean()
            loss = args.w_scd * l_scd + args.w_ssim * l_ssim + args.w_grad * l_grad + args.w_std * l_std
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += float(loss)
            if (it + 1) % 50 == 0:
                print(f'  ep{ep} {it + 1}/{steps} loss={run / 50:.4f} scd={l_scd.item():.4f} ssim={l_ssim.item():.4f} grad={l_grad.item():.4f} std={l_std.item():.5f} lo={float(torch.sigmoid(model.lo_raw) * 0.8):.3f} hi={float(1 + torch.sigmoid(model.hi_raw) * 1.5):.3f}', flush=True)
                run = 0.0
        os.makedirs(args.out, exist_ok=True)
        torch.save({'model': model.state_dict(), 'epoch': ep, 'fixed_lo': args.fix_lo, 'fixed_hi': args.fix_hi, 'ablate_gains': bool(args.ablate_gains), 'scale': int(getattr(args, 'scale', 4)), 'grad_ms': bool(getattr(args, 'grad_ms', False)), 'local_thresh': bool(getattr(args, 'local_thresh', False)), 'thr_eps': float(getattr(args, 'thr_eps', 0.25))}, os.path.join(args.out, 'rgcpf.pth'))
        print(f'epoch {ep} done -> {args.out}/rgcpf.pth', flush=True)

def fuse_dir(args):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck = torch.load(args.ckpt, map_location=dev)
    scale = int(ck.get('scale', getattr(args, 'scale', 4)))
    model = LCPA(scale=scale, local=bool(ck.get('local_thresh', getattr(args, 'local_thresh', False))), eps=float(ck.get('thr_eps', getattr(args, 'thr_eps', 0.25)))).to(dev).eval()
    _load_compat(model, ck['model'])
    model.ablate_gains = bool(args.ablate_gains or ck.get('ablate_gains'))
    model.fixed_lo = args.fix_lo if args.fix_lo is not None else ck.get('fixed_lo')
    model.fixed_hi = args.fix_hi if args.fix_hi is not None else ck.get('fixed_hi')
    model.thr_mean = bool(getattr(args, 'thr_mean', False))
    if args.ir_dir and args.vis_dir:
        (ir_dir, rgb_dir) = (args.ir_dir, args.vis_dir)
    elif args.split == 'train':
        (ir_dir, rgb_dir) = ('dataset/train/M3FD/ir/target', 'dataset/train/M3FD/rgb/target')
    else:
        (ir_dir, rgb_dir) = ('dataset/test/M3FD/ir', 'dataset/test/M3FD/rgb')
    idx = lambda d: {os.path.splitext(f)[0]: f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in IMG_EXT}
    (irx, vix) = (idx(ir_dir), idx(rgb_dir))
    stems = sorted(set(irx) & set(vix))
    stems = _filter_stems(stems, getattr(args, 'stems_file', None))
    os.makedirs(args.out, exist_ok=True)
    with torch.no_grad():
        for (n, s) in enumerate(stems):
            (ir, y, bgr) = imread_gray_y(os.path.join(ir_dir, irx[s]), os.path.join(rgb_dir, vix[s]))
            I = torch.from_numpy(ir[None, None].astype(np.float32) / 255.0).to(dev)
            V = torch.from_numpy(y[None, None].astype(np.float32) / 255.0).to(dev)
            Fn = per_image_minmax(model(I, V))
            ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
            ycc[:, :, 0] = np.clip(Fn[0, 0].cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(args.out, s + '.png'), cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR))
            if (n + 1) % 500 == 0:
                print(f'  {n + 1}/{len(stems)}', flush=True)
    print(f'wrote {len(stems)} -> {args.out}', flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['train', 'fuse'], required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--split', choices=['train', 'test'], default='test')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--w_scd', type=float, default=1.0)
    ap.add_argument('--w_ssim', type=float, default=0.2)
    ap.add_argument('--w_grad', type=float, default=0.3)
    ap.add_argument('--w_std', type=float, default=0.5)
    ap.add_argument('--target_std', type=float, default=0.2)
    ap.add_argument('--grad_scale', type=float, default=1.1)
    ap.add_argument('--ablate_gains', action='store_true')
    ap.add_argument('--ir_dir', default=None)
    ap.add_argument('--vis_dir', default=None)
    ap.add_argument('--crop', type=int, default=384)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--exclude', default='', help='Comma-separated stems to exclude from training')
    ap.add_argument('--scale', type=int, default=4, help='Downsampling factor of the gain-prediction trunk (default 4)')
    ap.add_argument('--grad_ms', action='store_true', help='Use multi-scale gradient loss at scales 1,2,4')
    ap.add_argument('--fix_lo', type=float, default=None, help='Fixed floor l (disables learned l)')
    ap.add_argument('--fix_hi', type=float, default=None, help='Fixed ceiling h (disables learned h)')
    ap.add_argument('--local_thresh', action='store_true')
    ap.add_argument('--thr_eps', type=float, default=0.25)
    ap.add_argument('--thr_mean', action='store_true')
    ap.add_argument('--stems_file', default=None)
    a = ap.parse_args()
    if a.mode == 'train':
        train(a)
    else:
        fuse_dir(a)
if __name__ == '__main__':
    main()
