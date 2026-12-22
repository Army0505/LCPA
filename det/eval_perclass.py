#!/usr/bin/env python3
import argparse
import json
import os
import yaml
from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--which', default='last')
    ap.add_argument('--split', default='val')
    ap.add_argument('--device', default='0')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    args = yaml.safe_load(open(os.path.join(a.run, 'args.yaml')))
    ckpt = os.path.join(a.run, 'weights', a.which + '.pt')
    model = YOLO(ckpt)
    m = model.val(data=args['data'], split=a.split, imgsz=int(args.get('imgsz', 640)), device=a.device, workers=a.workers, verbose=False, plots=False)
    box = m.box
    names = m.names
    per_class = {}
    for i in range(len(box.all_ap)):
        cid = int(box.ap_class_index[i])
        nm = names[cid] if isinstance(names, dict) else names[cid]
        per_class[str(nm)] = {'AP50': float(box.all_ap[i][0]), 'AP75': float(box.all_ap[i][5]), 'AP50_95': float(box.all_ap[i].mean()), 'P': float(box.p[i]), 'R': float(box.r[i])}
    rec = {'run': os.path.basename(os.path.normpath(a.run)), 'which': a.which, 'mAP50': float(box.map50), 'mAP50_95': float(box.map), 'per_class': per_class}
    print(json.dumps(rec, indent=2))
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(rec, fh, indent=2)
if __name__ == '__main__':
    main()
