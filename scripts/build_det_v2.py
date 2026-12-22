import argparse
import os
import shutil
import yaml
GT = os.environ.get('M3FD_GT_LABELS')
REMAP = {0: 0, 2: 1, 3: 2, 5: 3, 7: 4}
NAMES = {0: 'People', 1: 'Car', 2: 'Motorcycle', 3: 'Bus', 4: 'Truck'}
OVERLAP = {'00000', '00016'}
IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp')

def _link(src, dst):
    if os.path.exists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)

def _write_label(gt_path, dst):
    kept = 0
    out_lines = []
    for line in open(gt_path, encoding='utf-8', errors='replace'):
        parts = line.split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        if cid not in REMAP:
            continue
        parts[0] = str(REMAP[cid])
        out_lines.append(' '.join(parts))
        kept += 1
    if out_lines:
        with open(dst, 'w') as f:
            f.write('\n'.join(out_lines) + '\n')
    return kept

def build(src_dir, img_sub, lab_sub, out, exclude):
    if not GT:
        raise SystemExit('Set M3FD_GT_LABELS to the directory of remapped source label files')
    n_img = n_lab = 0
    if not os.path.isdir(src_dir):
        print('WARN missing', src_dir)
        return 0
    for f in sorted(os.listdir(src_dir)):
        (stem, ext) = os.path.splitext(f)
        if ext.lower() not in IMG_EXT or stem in exclude:
            continue
        gt = os.path.join(GT, stem + '.txt')
        if not os.path.exists(gt):
            continue
        lab_dst = os.path.join(out, lab_sub, stem + '.txt')
        kept = _write_label(gt, lab_dst)
        if kept == 0:
            continue
        _link(os.path.join(src_dir, f), os.path.join(out, img_sub, stem + ext))
        n_img += 1
        n_lab += kept
    return n_img

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_fused', required=True)
    ap.add_argument('--test_fused', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    for sub in ('images/train', 'images/val', 'labels/train', 'labels/val'):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    ntr = build(a.train_fused, 'images/train', 'labels/train', a.out, OVERLAP)
    nva = build(a.test_fused, 'images/val', 'labels/val', a.out, set())
    cfg = {'path': os.path.abspath(a.out), 'train': 'images/train', 'val': 'images/val', 'names': NAMES}
    with open(os.path.join(a.out, 'data.yaml'), 'w') as fh:
        yaml.safe_dump(cfg, fh, allow_unicode=True, sort_keys=False)
    print(f'built {a.out}: train={ntr} val={nva} classes={len(NAMES)} -> data.yaml', flush=True)
if __name__ == '__main__':
    main()
