"""PIAFusion batch fusion adapter."""
import os, sys, argparse, time
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
import imageio

PIA_DIR = os.environ.get('PIAFUSION_DIR')
if not PIA_DIR:
    raise SystemExit('Set PIAFUSION_DIR to the PIAFusion source directory')
sys.path.insert(0, PIA_DIR)
from models.common import YCrCb2RGB, RGB2YCrCb, clamp
from models.fusion_model import PIAFusion

to_tensor = transforms.ToTensor()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ir', required=True)
    ap.add_argument('--rgb', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    model = PIAFusion().to(device)
    model.load_state_dict(torch.load(os.path.join(PIA_DIR, 'pretrained', 'fusion_model_epoch_29.pth'),
                                     map_location='cpu'))
    model.eval()

    ir_files = {os.path.splitext(f)[0]: f for f in sorted(os.listdir(args.ir))
                if f.lower().endswith(('.png', '.jpg', '.bmp', '.jpeg'))}
    rgb_files = {os.path.splitext(f)[0]: f for f in sorted(os.listdir(args.rgb))
                 if f.lower().endswith(('.png', '.jpg', '.bmp', '.jpeg'))}
    common = sorted(set(ir_files) & set(rgb_files))
    if args.limit:
        common = common[:args.limit]

    os.makedirs(args.out, exist_ok=True)
    print(f'[PIAFusion] {len(common)} images')
    t0 = time.time()
    with torch.no_grad():
        for i, stem in enumerate(common):
            inf = to_tensor(Image.open(os.path.join(args.ir, ir_files[stem])).convert('L')).unsqueeze(0).to(device)
            vis = to_tensor(Image.open(os.path.join(args.rgb, rgb_files[stem]))).to(device)
            vis_y, vis_cb, vis_cr = RGB2YCrCb(vis)

            fused = clamp(model(vis_y.unsqueeze(0), inf))
            rgb_out = YCrCb2RGB(fused[0], vis_cb, vis_cr)
            arr = (rgb_out.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            imageio.imwrite(os.path.join(args.out, stem + '.png'), arr)
            if (i + 1) % 200 == 0:
                print(f'  {i+1}/{len(common)}  ({time.time()-t0:.0f}s)')
    print(f'[PIAFusion] done in {time.time()-t0:.1f}s')


if __name__ == '__main__':
    main()
