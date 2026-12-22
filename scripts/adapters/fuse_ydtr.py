"""YDTR batch fusion adapter."""
import os, sys, argparse, time
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as transforms
import imageio

YDTR_DIR = os.environ.get('YDTR_DIR')
if not YDTR_DIR:
    raise SystemExit('Set YDTR_DIR to the YDTR source directory')
sys.path.insert(0, YDTR_DIR)
from Networks.net import MODEL as net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ir', required=True)
    ap.add_argument('--rgb', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    model = net(in_channel=1).to(device)
    model.load_state_dict(torch.load(os.path.join(YDTR_DIR, 'models', 'model_10.pth'), map_location='cpu'))
    model.eval()

    tran = transforms.ToTensor()
    ir_files = {os.path.splitext(f)[0]: f for f in sorted(os.listdir(args.ir))
                if f.lower().endswith(('.png', '.jpg', '.bmp', '.jpeg'))}
    rgb_files = {os.path.splitext(f)[0]: f for f in sorted(os.listdir(args.rgb))
                 if f.lower().endswith(('.png', '.jpg', '.bmp', '.jpeg'))}
    common = sorted(set(ir_files) & set(rgb_files))
    if args.limit:
        common = common[:args.limit]

    os.makedirs(args.out, exist_ok=True)
    print(f'[YDTR] {len(common)} images')
    t0 = time.time()
    with torch.no_grad():
        for i, stem in enumerate(common):
            ir_t = tran(Image.open(os.path.join(args.ir, ir_files[stem])).convert('L')).unsqueeze(0).to(device)
            vi_t = tran(Image.open(os.path.join(args.rgb, rgb_files[stem])).convert('L')).unsqueeze(0).to(device)
            out = model(ir_t, vi_t)
            arr = (np.squeeze(out.detach().cpu().numpy()) * 255).clip(0, 255).astype(np.uint8)
            imageio.imwrite(os.path.join(args.out, stem + '.png'), arr)
            if (i + 1) % 200 == 0:
                print(f'  {i+1}/{len(common)}  ({time.time()-t0:.0f}s)')
    print(f'[YDTR] done in {time.time()-t0:.1f}s')


if __name__ == '__main__':
    main()
