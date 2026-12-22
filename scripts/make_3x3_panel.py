#!/usr/bin/env python3
import argparse
import os
import cv2
import numpy as np
EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

def find(d, stem):
    for f in os.listdir(d):
        if os.path.splitext(f)[0] == stem and f.lower().endswith(EXT):
            return os.path.join(d, f)
    return None

def load(p, W):
    im = cv2.imread(p)
    (h, w) = im.shape[:2]
    H = int(round(W * h / w))
    return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)

def pick_roi(ir, vis, box):
    g = cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY).astype(np.float32) + cv2.cvtColor(vis, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    gw = cv2.boxFilter(g * g, -1, (box, box)) - cv2.boxFilter(g, -1, (box, box)) ** 2
    gw[:box, :] = -1
    gw[:, :box] = -1
    (y, x) = np.unravel_index(np.argmax(gw), gw.shape)
    (H, W) = ir.shape[:2]
    x = min(max(0, x), W - box)
    y = min(max(0, y), H - box)
    return (x, y, box)

def annotate(im, roi, label):
    (x, y, b) = roi
    out = im.copy()
    cv2.rectangle(out, (x, y), (x + b, y + b), (0, 0, 255), 3)
    crop = im[y:y + b, x:x + b]
    z = max(1, int(out.shape[0] * 0.46 / b))
    crop = cv2.resize(crop, (b * z, b * z), interpolation=cv2.INTER_NEAREST)
    (H, W) = out.shape[:2]
    (ch, cw) = crop.shape[:2]
    (px, py) = (W - cw - 6, H - ch - 6)
    cv2.rectangle(out, (px - 2, py - 2), (px + cw + 1, py + ch + 1), (255, 255, 255), 2)
    out[py:py + ch, px:px + cw] = crop
    bar = 22
    cv2.rectangle(out, (0, 0), (W, bar), (0, 0, 0), -1)
    cv2.putText(out, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ir', required=True)
    ap.add_argument('--vis', required=True)
    ap.add_argument('--methods', required=True, help='Name:dir,... (7 entries)')
    ap.add_argument('--stem', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--width', type=int, default=300)
    a = ap.parse_args()
    methods = [('Infrared', '', a.ir), ('Visible', '', a.vis)]
    for item in a.methods.split(','):
        (name, d) = item.split(':', 1)
        methods.append((name, d, d))
    panels = []
    for (name, _, d) in methods:
        p = find(d, a.stem)
        panels.append((name, load(p, a.width)))
    H = panels[0][1].shape[0]
    panels = [(n, im) for (n, im) in panels]
    roi = pick_roi(panels[0][1], panels[1][1], max(24, a.width // 3))
    panels = [(n, annotate(im, roi, n)) for (n, im) in panels]
    (rows, cols) = (3, 3)
    gap = 3
    (cw, ch) = (a.width, H)
    canvas = np.full((rows * ch + (rows - 1) * gap, cols * cw + (cols - 1) * gap, 3), 255, np.uint8)
    for (i, (n, im)) in enumerate(panels):
        (r, c) = divmod(i, cols)
        (y0, x0) = (r * (ch + gap), c * (cw + gap))
        canvas[y0:y0 + ch, x0:x0 + cw] = im
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    cv2.imwrite(a.out, canvas)
    print('saved', a.out, flush=True)
if __name__ == '__main__':
    main()
