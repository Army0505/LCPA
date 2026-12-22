"""CDDFuse batch fusion adapter.

Usage: python fuse_cddfuse.py --ir <ir_dir> --rgb <rgb_dir> --out <out_dir> [--limit N]
"""
import os, sys, argparse, time
import numpy as np
import torch
import torch.nn as nn
import imageio

CDD_DIR = os.environ.get('CDDFUSE_DIR')
if not CDD_DIR:
    raise SystemExit('Set CDDFUSE_DIR to the CDDFuse source directory')
sys.path.insert(0, CDD_DIR)
from net import Restormer_Encoder, Restormer_Decoder, BaseFeatureExtraction, DetailFeatureExtraction


def image_read_cv2(path, mode='RGB'):
    if mode == 'GRAY':
        img = imageio.v2.imread(path)
        if img.ndim == 3:
            img = np.dot(img[..., :3], [0.299, 0.587, 0.114])
        return img.astype(np.float32) / 255.0
    return imageio.v2.imread(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ir', required=True)
    ap.add_argument('--rgb', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    ckpt_path = os.path.join(CDD_DIR, 'models', 'CDDFuse_IVF.pth')
    Encoder = nn.DataParallel(Restormer_Encoder()).to(device)
    Decoder = nn.DataParallel(Restormer_Decoder()).to(device)
    BaseFuse = nn.DataParallel(BaseFeatureExtraction(dim=64, num_heads=8)).to(device)
    DetailFuse = nn.DataParallel(DetailFeatureExtraction(num_layers=1)).to(device)

    ckpt = torch.load(ckpt_path, map_location='cpu')
    Encoder.load_state_dict(ckpt['DIDF_Encoder'])
    Decoder.load_state_dict(ckpt['DIDF_Decoder'])
    BaseFuse.load_state_dict(ckpt['BaseFuseLayer'])
    DetailFuse.load_state_dict(ckpt['DetailFuseLayer'])
    for m in (Encoder, Decoder, BaseFuse, DetailFuse):
        m.eval()

    ir_files = {os.path.splitext(f)[0]: f for f in sorted(os.listdir(args.ir))
                if f.lower().endswith(('.png', '.jpg', '.bmp', '.jpeg'))}
    rgb_files = {os.path.splitext(f)[0]: f for f in sorted(os.listdir(args.rgb))
                 if f.lower().endswith(('.png', '.jpg', '.bmp', '.jpeg'))}
    common = sorted(set(ir_files) & set(rgb_files))
    if args.limit:
        common = common[:args.limit]

    os.makedirs(args.out, exist_ok=True)
    print(f'[CDDFuse] {len(common)} images')
    t0 = time.time()
    with torch.no_grad():
        for i, stem in enumerate(common):
            ir = image_read_cv2(os.path.join(args.ir, ir_files[stem]), 'GRAY')[None, None]
            vi = image_read_cv2(os.path.join(args.rgb, rgb_files[stem]), 'GRAY')[None, None]
            ir_t = torch.FloatTensor(ir).to(device)
            vi_t = torch.FloatTensor(vi).to(device)

            vB, vD, _ = Encoder(vi_t)
            iB, iD, _ = Encoder(ir_t)
            fB = BaseFuse(vB + iB)
            fD = DetailFuse(vD + iD)
            fus, _ = Decoder(vi_t, fB, fD)

            fus = (fus - fus.min()) / (fus.max() - fus.min() + 1e-8)
            out = (fus.squeeze().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            imageio.imwrite(os.path.join(args.out, stem + '.png'), out)
            if (i + 1) % 200 == 0:
                print(f'  {i+1}/{len(common)}  ({time.time()-t0:.0f}s)')
    print(f'[CDDFuse] done in {time.time()-t0:.1f}s')


if __name__ == '__main__':
    main()
