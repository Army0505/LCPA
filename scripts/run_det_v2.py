import argparse
import os
from ultralytics import YOLO
WEIGHTS = os.environ.get('YOLOV5_WEIGHTS', 'yolov5su.pt')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='path to data.yaml')
    ap.add_argument('--name', required=True)
    ap.add_argument('--weights', default=WEIGHTS)
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--device', default='0')
    ap.add_argument('--project', default=os.environ.get('LCPA_DET_PROJECT', '/tmp/det/runs_v2'))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    model = YOLO(a.weights)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, optimizer='SGD', lr0=0.01, lrf=0.01, warmup_epochs=3.0, seed=a.seed, project=a.project, name=a.name, exist_ok=True, workers=a.workers)
    m = model.val(data=a.data, split='val', imgsz=a.imgsz, device=a.device)
    print(f'RESULT {a.name}: mAP@0.5={float(m.box.map50):.4f}  mAP@0.5:0.95={float(m.box.map):.4f}', flush=True)
if __name__ == '__main__':
    main()
