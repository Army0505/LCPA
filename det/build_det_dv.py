#!/usr/bin/env python3
import argparse
import os
import yaml
NAMES = {0: 'car', 1: 'truck', 2: 'bus', 3: 'van', 4: 'freight car'}
EXT = ('.png', '.jpg', '.jpeg', '.bmp')

def link(src, dst):
    if os.path.exists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)

def build(img_dir, lab_dir, out, sub):
    n = 0
    for f in sorted(os.listdir(img_dir)):
        (stem, ext) = os.path.splitext(f)
        if ext.lower() not in EXT:
            continue
        lab = os.path.join(lab_dir, stem + '.txt')
        if not os.path.exists(lab):
            continue
        link(os.path.join(img_dir, f), os.path.join(out, 'images', sub, stem + ext))
        link(lab, os.path.join(out, 'labels', sub, stem + '.txt'))
        n += 1
    return n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_fused', required=True)
    ap.add_argument('--val_fused', required=True)
    ap.add_argument('--train_labels', required=True)
    ap.add_argument('--val_labels', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    for sub in ('images/train', 'images/val', 'labels/train', 'labels/val'):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    ntr = build(a.train_fused, a.train_labels, a.out, 'train')
    nva = build(a.val_fused, a.val_labels, a.out, 'val')
    cfg = {'path': os.path.abspath(a.out), 'train': 'images/train', 'val': 'images/val', 'names': NAMES}
    with open(os.path.join(a.out, 'data.yaml'), 'w') as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    print(f'built {a.out}: train={ntr} val={nva} classes=5 -> data.yaml', flush=True)
if __name__ == '__main__':
    main()
