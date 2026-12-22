import os, sys, time, glob, json
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
dev = torch.device('cuda')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get('LCPA_DATA_ROOT', os.path.join(ROOT, 'dataset'))
IR = os.environ.get('LCPA_M3FD_IR', os.path.join(DATA_ROOT, 'test', 'M3FD', 'ir'))
VIS = os.environ.get('LCPA_M3FD_RGB', os.path.join(DATA_ROOT, 'test', 'M3FD', 'rgb'))
UP_DIR = os.environ.get('UPFUSION_DIR', os.path.join(ROOT, 'external', 'UP-Fusion'))
UP_WEIGHTS = os.environ.get('UPFUSION_WEIGHTS', os.path.join(UP_DIR, 'up_weights.pth'))
PCD_DIR = os.environ.get('PCDFUSION_DIR', os.path.join(ROOT, 'external', 'PCDFusion'))
stems = sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(IR + '/*.png'))[:20]
res = {}

# UP-Fusion e2e
sys.path.insert(0, UP_DIR)
from model.framework import UPFusion
from skimage import img_as_ubyte
import clip
cm, _ = clip.load('ViT-B/32', device=dev); cm.eval()
m = nn.DataParallel(UPFusion().to(dev))
m.load_state_dict(torch.load(UP_WEIGHTS, map_location=dev)['AWF'], strict=False)
m.eval()
prompt = ['The image contains multiple views of the same scene captured from different modalities, '
          'each providing complementary information. Focus on preserving fine details, semantic '
          'structures, and key regions that contribute to understanding the scene.']
with torch.no_grad():
    tc = cm.encode_text(clip.tokenize(prompt).to(dev)).to(torch.float32)
out = '/tmp/bench_e2e_up'; os.makedirs(out, exist_ok=True)
def up_one(s, save=True):
    vi = cv2.imread(f'{VIS}/{s}.png', cv2.IMREAD_COLOR)
    vi = torch.from_numpy(cv2.cvtColor(vi, cv2.COLOR_BGR2RGB)).float().div(255.).permute(2, 0, 1).unsqueeze(0).to(dev)
    ir = cv2.imread(f'{IR}/{s}.png', cv2.IMREAD_GRAYSCALE)
    ir = torch.from_numpy(ir).float().div(255.).unsqueeze(0).unsqueeze(0).to(dev)
    _, _, h, w = vi.shape
    mlt = 8
    H = (h + mlt - 1) // mlt * mlt; W = (w + mlt - 1) // mlt * mlt
    vi = F.pad(vi, (0, W - w, 0, H - h), 'reflect'); ir = F.pad(ir, (0, W - w, 0, H - h), 'reflect')
    with torch.no_grad():
        o = torch.clamp(m(vi, ir, tc, epoch=None), 0, 1)
    o = o[:, :, :h, :w].permute(0, 2, 3, 1).cpu().numpy()[0]
    rgb = img_as_ubyte(o)
    if save:
        cv2.imwrite(f'{out}/{s}.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
for s in stems[:2]: up_one(s, False)
torch.cuda.synchronize()
ts = []
for s in stems:
    t0 = time.perf_counter(); up_one(s, True); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
res['UP-Fusion'] = {'e2e_mean': float(np.mean(ts)), 'e2e_median': float(np.median(ts)), 'n': len(ts)}
print('UP e2e', res['UP-Fusion'], flush=True)
del m, cm; torch.cuda.empty_cache()

# PCDFusion e2e
sys.path.insert(0, PCD_DIR)
from dataclasses import fields
from models.fusion_model import FusionModelConfig, build_model
from data.transforms import get_paired_transforms, remove_padding
from utils.utils import load_yaml
from PIL import Image
cfg = load_yaml(os.path.join(PCD_DIR, 'weights', 'train_config.yaml')); mc = cfg.get('model', {})
names = {f.name for f in fields(FusionModelConfig)}
p = build_model(FusionModelConfig(**{k: v for k, v in mc.items() if k in names})).to(dev)
ck = torch.load(os.path.join(PCD_DIR, 'weights', 'best.pth'), map_location=dev, weights_only=True)
p.load_state_dict(ck.get('model', ck.get('student', ck)), strict=True); p.eval()
tf = get_paired_transforms('test', pad_multiple=32)
out = '/tmp/bench_e2e_pcd'; os.makedirs(out, exist_ok=True)
def pcd_one(s, save=True):
    img_ir = Image.open(f'{IR}/{s}.png').convert('L')
    img_vis = Image.open(f'{VIS}/{s}.png').convert('RGB')
    o = tf(img_ir, img_vis)
    x_ir = o['ir'].unsqueeze(0).to(dev); x_vis = o['vis'].unsqueeze(0).to(dev)
    with torch.no_grad():
        y_hat = p(x_vis, x_ir)
        fused_rgb = p.compose_rgb(x_vis, y_hat, clamp=True)[0]
    fused = remove_padding(fused_rgb.cpu(), o['pad_hw'])
    if save:
        Image.fromarray((fused.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)).save(f'{out}/{s}.png')
for s in stems[:2]: pcd_one(s, False)
torch.cuda.synchronize()
ts = []
for s in stems:
    t0 = time.perf_counter(); pcd_one(s, True); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
res['PCDFusion'] = {'e2e_mean': float(np.mean(ts)), 'e2e_median': float(np.median(ts)), 'n': len(ts)}
print('PCD e2e', res['PCDFusion'], flush=True)
json.dump(res, open('/tmp/bench_up_pcd_e2e.json', 'w'), indent=2)
