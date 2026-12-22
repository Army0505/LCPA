import json, pathlib, yaml
from ultralytics import YOLO
out = pathlib.Path('results/lcpa_review4_20261217').resolve()
p = pathlib.Path('/tmp/det/runs_v2/lcpa_clean_w2_s0')
cfg = yaml.safe_load((p / 'args.yaml').read_text())
print(cfg['data'], cfg['seed'], cfg['workers'])
assert cfg['seed'] == 0 and cfg['workers'] == 2
for ck in ['last', 'best']:
    f = p / 'weights' / (ck + '.pt')
    if not f.is_file():
        print('missing', f)
        continue
    m = YOLO(str(f)).val(data=cfg['data'], split='val', imgsz=640, device='0', workers=1, verbose=False, plots=False, project=str(out), name='w2_seed0_' + ck, exist_ok=True)
    r = dict(protocol=ck, mAP50=100 * float(m.box.map50), mAP50_95=100 * float(m.box.map))
    print('REVIEW', r, flush=True)
    (out / ('w2_seed0_' + ck + '.json')).write_text(json.dumps(r))
