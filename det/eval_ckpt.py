#!/usr/bin/env python3
import argparse
import json
import os
import yaml
from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--which', choices=['last', 'best'], default='last')
    ap.add_argument('--split', default='val')
    ap.add_argument('--device', default='0')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--out', default=None, help='optional JSONL file to append')
    a = ap.parse_args()
    with open(os.path.join(a.run, 'args.yaml')) as f:
        args = yaml.safe_load(f)
    data = args['data']
    if isinstance(data, str) and (not os.path.isabs(data)):
        data = os.path.abspath(os.path.join(a.run, data))
    imgsz = int(args.get('imgsz', 640))
    ckpt = os.path.join(a.run, 'weights', a.which + '.pt')
    model = YOLO(ckpt)
    m = model.val(data=data, split=a.split, imgsz=imgsz, device=a.device, workers=a.workers, verbose=False, plots=False)
    rec = {'run': os.path.basename(os.path.normpath(a.run)), 'which': a.which, 'ckpt': ckpt, 'map50': float(m.box.map50), 'map50_95': float(m.box.map)}
    print(json.dumps(rec), flush=True)
    if a.out:
        with open(a.out, 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
if __name__ == '__main__':
    main()
