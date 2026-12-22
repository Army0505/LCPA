"""FreeFusion batch fusion adapter."""
import os, sys, argparse, time
import numpy as np
import torch
import torch.nn as nn
import kornia
from PIL import Image
import torchvision.transforms.functional as TF
import imageio

FF_DIR = os.environ.get('FREEFUSION_DIR')
if not FF_DIR:
    raise SystemExit('Set FREEFUSION_DIR to the FreeFusion source directory')
sys.path.insert(0, FF_DIR)
from MMFNet import MMFNet
FF_WEIGHTS = os.environ.get(
    'FREEFUSION_WEIGHTS',
    os.path.join(FF_DIR, 'checkpoints', 'whu', 'model_whu.pth'))


def load_ckpt(model, path):
    ckpt = torch.load(path, map_location='cpu')
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        ckpt = ckpt['state_dict']
    new = {}
    for k, v in ckpt.items():
        new[k[7:] if k.startswith('module.') else k] = v
    model.load_state_dict(new, strict=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ir', required=True)
    ap.add_argument('--rgb', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--weights', default=FF_WEIGHTS)
    ap.add_argument('--num_classes', type=int, default=8)
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    model = MMFNet(args.num_classes)
    load_ckpt(model, args.weights)
    model = nn.DataParallel(model).to(device).eval()

    ir_files = {os.path.splitext(f)[0]: f for f in sorted(os.listdir(args.ir))
                if f.lower().endswith(('.png', '.jpg', '.bmp', '.jpeg'))}
    rgb_files = {os.path.splitext(f)[0]: f for f in sorted(os.listdir(args.rgb))
                 if f.lower().endswith(('.png', '.jpg', '.bmp', '.jpeg'))}
    common = sorted(set(ir_files) & set(rgb_files))
    if args.limit:
        common = common[:args.limit]

    os.makedirs(args.out, exist_ok=True)
    print(f'[FreeFusion] {len(common)} images')
    t0 = time.time()
    with torch.no_grad():
        for i, stem in enumerate(common):
            ir = TF.to_tensor(Image.open(os.path.join(args.ir, ir_files[stem])).convert('RGB')).unsqueeze(0).to(device)
            rgb = TF.to_tensor(Image.open(os.path.join(args.rgb, rgb_files[stem])).convert('RGB')).unsqueeze(0).to(device)

            hsv = kornia.color.rgb_to_hsv(rgb)
            _, _, _, _, _, fus = model(ir[:, :1], hsv[:, 2:])
            fus_hsv = torch.cat((hsv[:, 0:1], hsv[:, 1:2], torch.clamp(fus, 0, 1)), dim=1)
            fus_rgb = kornia.color.hsv_to_rgb(fus_hsv)
            fus_rgb = torch.clamp(fus_rgb, 0, 1)
            arr = fus_rgb.permute(0, 2, 3, 1)[0].cpu().numpy()
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
            imageio.imwrite(os.path.join(args.out, stem + '.png'), np.uint8(255.0 * arr))
            if (i + 1) % 200 == 0:
                print(f'  {i+1}/{len(common)}  ({time.time()-t0:.0f}s)')
    print(f'[FreeFusion] done in {time.time()-t0:.1f}s')


if __name__ == '__main__':
    main()
