#!/usr/bin/env python3
import argparse
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp')

def imread_gray_y(ir_path, rgb_path):
    ir = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)
    bgr = cv2.imread(rgb_path)
    y = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    return (ir, y, bgr)

def per_image_minmax(x, eps=1e-06):
    b = x.shape[0]
    lo = x.view(b, -1).min(dim=1)[0].view(b, 1, 1, 1)
    hi = x.view(b, -1).max(dim=1)[0].view(b, 1, 1, 1)
    return (x - lo) / (hi - lo + eps)

def corr(a, b, eps=1e-06):
    a = a - a.mean(dim=(1, 2, 3), keepdim=True)
    b = b - b.mean(dim=(1, 2, 3), keepdim=True)
    num = (a * b).mean(dim=(1, 2, 3))
    den = a.std(dim=(1, 2, 3)) * b.std(dim=(1, 2, 3)) + eps
    return num / den

def scd_surrogate(Fn, I, V):
    return 2.0 - (corr(Fn - V, I) + corr(Fn - I, V)).mean()

class SoftKnee(nn.Module):

    def __init__(self, k=1.2, s=0.6):
        super().__init__()
        self.k = nn.Parameter(torch.tensor(float(k)))
        self.s = nn.Parameter(torch.tensor(float(s)))

    def forward(self, g):
        k = F.softplus(self.k) + 0.2
        s = torch.sigmoid(self.s)
        return g - (1.0 - s) * F.softplus(g - k)

class CPH(nn.Module):

    def __init__(self, ch=24, scale=4):
        super().__init__()
        self.scale = int(scale)
        self.trunk = nn.Sequential(nn.Conv2d(2, ch, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(ch, ch, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(ch, ch, 3, 1, 1), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(ch, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.knee = SoftKnee()

    def forward(self, I, V):
        x = torch.cat([I, V], dim=1)
        if self.scale > 1:
            f = self.trunk(F.avg_pool2d(x, self.scale))
            out = self.head(f)
            out = F.interpolate(out, size=I.shape[-2:], mode='bilinear', align_corners=False)
        else:
            out = self.head(self.trunk(x))
        (da, db, d) = out.chunk(3, dim=1)
        g = (1.0 + torch.tanh(da) * 0.6) * I + (1.0 + torch.tanh(db) * 0.6) * V + torch.tanh(d) * 0.2
        return self.knee(g)

def normalize_pair(I, V):
    return (I / 255.0, V / 255.0)

def train(args):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    root = 'dataset/train/M3FD'
    (ir_dir, rgb_dir) = (os.path.join(root, 'ir', 'target'), os.path.join(root, 'rgb', 'target'))
    idx = lambda d: {os.path.splitext(f)[0]: f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in IMG_EXT}
    (irx, vix) = (idx(ir_dir), idx(rgb_dir))
    stems = sorted(set(irx) & set(vix))
    model = CPH().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    crop = 384
    rng = np.random.default_rng(1234)
    import kornia
    ssim_loss = kornia.losses.SSIMLoss(window_size=11, reduction='mean')
    steps_per_epoch = max(1, len(stems) // args.batch)
    print(f'train stems={len(stems)} crop={crop} steps/epoch={steps_per_epoch}', flush=True)
    for ep in range(args.epochs):
        perm = rng.permutation(len(stems))
        run = 0.0
        for it in range(steps_per_epoch):
            (batch_I, batch_V) = ([], [])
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
                batch_I.append(ir[y0:y0 + crop, x0:x0 + crop])
                batch_V.append(y[y0:y0 + crop, x0:x0 + crop])
            I = torch.from_numpy(np.stack(batch_I)[:, None].astype(np.float32) / 255.0).to(dev)
            V = torch.from_numpy(np.stack(batch_V)[:, None].astype(np.float32) / 255.0).to(dev)
            Fraw = model(I, V)
            Fn = per_image_minmax(Fraw)
            l_scd = scd_surrogate(Fn, I, V)
            l_ssim = ssim_loss(Fn, I) + ssim_loss(Fn, V)
            gx = lambda t: t[:, :, :, 1:] - t[:, :, :, :-1]
            gy = lambda t: t[:, :, 1:, :] - t[:, :, :-1, :]
            gm = lambda t: gx(t).abs()[:, :, :-1, :] + gy(t).abs()[:, :, :, :-1]
            l_grad = (gm(Fn) - args.grad_scale * torch.maximum(gm(I), gm(V))).abs().mean()
            l_range = torch.relu(Fraw - 1.0).mean()
            l_std = (Fn.std(dim=(1, 2, 3)) - args.target_std).pow(2).mean()
            loss = l_scd + args.w_ssim * l_ssim + args.w_grad * l_grad + args.w_range * l_range + args.w_std * l_std
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += float(loss)
            if (it + 1) % 50 == 0:
                print(f'  ep{ep} {it + 1}/{steps_per_epoch} loss={run / 50:.4f} scd={l_scd.item():.4f} ssim={l_ssim.item():.4f} grad={l_grad.item():.4f} k={float(F.softplus(model.knee.k) + 0.2):.3f} s={float(torch.sigmoid(model.knee.s)):.3f}', flush=True)
                run = 0.0
        os.makedirs(args.out, exist_ok=True)
        torch.save({'model': model.state_dict(), 'epoch': ep}, os.path.join(args.out, 'cph.pth'))
        print(f'epoch {ep} done -> {args.out}/cph.pth', flush=True)

def fuse_dir(args):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck = torch.load(args.ckpt, map_location=dev)
    model = CPH().to(dev).eval()
    model.load_state_dict(ck['model'])
    if args.split == 'train':
        ir_dir = 'dataset/train/M3FD/ir/target'
        rgb_dir = 'dataset/train/M3FD/rgb/target'
    else:
        ir_dir = 'dataset/test/M3FD/ir'
        rgb_dir = 'dataset/test/M3FD/rgb'
    idx = lambda d: {os.path.splitext(f)[0]: f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in IMG_EXT}
    (irx, vix) = (idx(ir_dir), idx(rgb_dir))
    stems = sorted(set(irx) & set(vix))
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
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--w_ssim', type=float, default=0.2)
    ap.add_argument('--w_grad', type=float, default=0.2)
    ap.add_argument('--w_range', type=float, default=0.5)
    ap.add_argument('--w_std', type=float, default=0.0)
    ap.add_argument('--target_std', type=float, default=0.22)
    ap.add_argument('--grad_scale', type=float, default=1.0)
    a = ap.parse_args()
    if a.mode == 'train':
        train(a)
    else:
        fuse_dir(a)
if __name__ == '__main__':
    main()
