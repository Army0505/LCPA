import json, os, sys, torch, torch.nn as nn
dev = torch.device('cuda')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UP_DIR = os.environ.get('UPFUSION_DIR', os.path.join(ROOT, 'external', 'UP-Fusion'))
UP_WEIGHTS = os.environ.get('UPFUSION_WEIGHTS', os.path.join(UP_DIR, 'up_weights.pth'))
PCD_DIR = os.environ.get('PCDFUSION_DIR', os.path.join(ROOT, 'external', 'PCDFusion'))
H, W = 768, 1024
def time_fn(fn, warmup=5, iters=20):
    with torch.no_grad():
        for _ in range(warmup): fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(iters): fn()
        e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters
res = {}
sys.path.insert(0, UP_DIR)
from model.framework import UPFusion
import clip
cm, _ = clip.load('ViT-B/32', device=dev); cm.eval()
m = nn.DataParallel(UPFusion().to(dev))
m.load_state_dict(torch.load(UP_WEIGHTS, map_location=dev)['AWF'], strict=False); m.eval()
prompt = ['The image contains multiple views of the same scene captured from different modalities, '
          'each providing complementary information. Focus on preserving fine details, semantic '
          'structures, and key regions that contribute to understanding the scene.']
with torch.no_grad(): tc = cm.encode_text(clip.tokenize(prompt).to(dev)).to(torch.float32)
vi = torch.rand(1, 3, H, W, device=dev); ir = torch.rand(1, 1, H, W, device=dev)
res['UP-Fusion'] = time_fn(lambda: m(vi, ir, tc, epoch=None))
print('UP', res['UP-Fusion'], flush=True)
del m, cm; torch.cuda.empty_cache()
sys.path.insert(0, PCD_DIR)
from dataclasses import fields
from models.fusion_model import FusionModelConfig, build_model
from utils.utils import load_yaml
cfg = load_yaml(os.path.join(PCD_DIR, 'weights', 'train_config.yaml')); mc = cfg.get('model', {})
names = {f.name for f in fields(FusionModelConfig)}
p = build_model(FusionModelConfig(**{k: v for k, v in mc.items() if k in names})).to(dev)
ck = torch.load(os.path.join(PCD_DIR, 'weights', 'best.pth'), map_location=dev, weights_only=True)
p.load_state_dict(ck.get('model', ck.get('student', ck)), strict=True); p.eval()
xv = torch.rand(1, 3, H, W, device=dev); xi = torch.rand(1, 1, H, W, device=dev)
res['PCDFusion'] = time_fn(lambda: p(xv, xi))
print('PCD', res['PCDFusion'], flush=True)
json.dump(res, open('/tmp/bench_up_pcd_final.json', 'w'), indent=2)
