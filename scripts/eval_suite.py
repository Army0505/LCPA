#!/usr/bin/env python3
"""Re-evaluate archived YOLOv5su runs with Ultralytics val (last.pt and best.pt)."""
import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
import yaml
from ultralytics import YOLO

# Supply one or more detector run roots with --runs-dir or the LCPA_RUNS
# environment variable (comma-separated, searched in order).
DEFAULT_RUNS = ''
JOBS = [
    ('Infrared', 0, 'ir'), ('Visible', 0, 'vis'),
    ('PIAFusion', 0, 'piafusion_m3fd_s0'), ('PIAFusion', 1, 'piafusion_m3fd_s1'), ('PIAFusion', 2, 'piafusion_m3fd_s2'),
    ('YDTR', 0, 'ydtr_m3fd_s0'), ('YDTR', 1, 'ydtr_m3fd_s1'), ('YDTR', 2, 'ydtr_m3fd_s2'),
    ('CDDFuse', 0, 'cddfuse_m3fd_s0'), ('CDDFuse', 1, 'cddfuse_m3fd_s1'), ('CDDFuse', 2, 'cddfuse_m3fd_s2'),
    ('Text-IF', 0, 'textif_m3fd_s0'), ('Text-IF', 1, 'textif_m3fd_s1'), ('Text-IF', 2, 'textif_m3fd_s2'),
    ('FreeFusion', 0, 'freefusion'), ('FreeFusion', 1, 'freefusion_s1'), ('FreeFusion', 2, 'freefusion_s2'),
    ('UP-Fusion', 0, 'upfusion'), ('UP-Fusion', 1, 'upfusion_s1'), ('UP-Fusion', 2, 'upfusion_s2'),
    ('PCDFusion', 0, 'pcdfusion640'), ('PCDFusion', 1, 'pcdfusion640_s1'), ('PCDFusion', 2, 'pcdfusion640_s2'),
    ('LCPA', 0, 'lcpa_clean_sb_s0'), ('LCPA', 1, 'lcpa_clean_sb_s1'), ('LCPA', 2, 'lcpa_clean_sb_s2'),
    ('Convex sum', 0, 'sumnorm_clean_s0'), ('Convex sum', 1, 'sumnorm_clean_s1'), ('Convex sum', 2, 'sumnorm_clean_s2'),
    ('Fixed two-end clip', 0, 'p98both'), ('Fixed two-end clip', 1, 'p98both_s1'), ('Fixed two-end clip', 2, 'p98both_s2'),
    ('Top-only knee', 0, 'p98'),
    ('Fixed two-threshold', 0, 'abl2x2_UF_w8_s0'), ('Fixed two-threshold', 1, 'abl2x2_UF_w8_s1'), ('Fixed two-threshold', 2, 'abl2x2_UF_w8_s2'),
    ('SCD-only', 0, 'abl_scdonly_clean_sb_s0'), ('SCD-only', 1, 'abl_scdonly_clean_sb_s1'), ('SCD-only', 2, 'abl_scdonly_clean_sb_s2'),
    ('LCPA w/o spatial modulation', 0, 'abl_nogain_sb_s0'), ('LCPA w/o spatial modulation', 1, 'abl_nogain_sb_s1'), ('LCPA w/o spatial modulation', 2, 'abl_nogain_sb_s2'),
    ('DV-LCPA', 0, 'dv_lcpa_clean_sb_s0'), ('DV-LCPA', 1, 'dv_lcpa_clean_sb_s1'), ('DV-LCPA', 2, 'dv_lcpa_clean_sb_s2'),
    ('DV-2x2-LF', 0, 'dv_2x2_LF_s0'), ('DV-2x2-LF', 1, 'dv_2x2_LF_s1'), ('DV-2x2-LF', 2, 'dv_2x2_LF_s2'),
    ('DV-2x2-UL', 0, 'dv_2x2_UL_s0'), ('DV-2x2-UL', 1, 'dv_2x2_UL_s1'), ('DV-2x2-UL', 2, 'dv_2x2_UL_s2'),
    ('DV-PIAFusion', 0, 'dv_pia'), ('DV-FreeFusion', 0, 'dv_ff'),
    ('DV-FixedTwoThreshold', 0, 'dv_fixed_s0'), ('DV-FixedTwoThreshold', 1, 'dv_fixed_s1'), ('DV-FixedTwoThreshold', 2, 'dv_fixed_s2'),
    ('DV-NormalizedSum', 0, 'dv_normalized_sum_s0'), ('DV-NormalizedSum', 1, 'dv_normalized_sum_s1'), ('DV-NormalizedSum', 2, 'dv_normalized_sum_s2'),
    ('DV-RGB', 0, 'dv_rgb'), ('DV-IR', 0, 'dv_ir'), ('DV-FixAdd', 0, 'dv_fixadd'),
]


def eval_one(job, runs_dirs):
    method, seed, run = job
    run_dir = next((os.path.join(r, run) for r in runs_dirs
                    if os.path.exists(os.path.join(r, run, 'args.yaml'))), None)
    if run_dir is None:
        return []
    args = yaml.safe_load(open(os.path.join(run_dir, 'args.yaml')))
    data = args['data']
    imgsz = int(args.get('imgsz', 640))
    out = []
    for which in ('last', 'best'):
        ckpt = os.path.join(run_dir, 'weights', which + '.pt')
        if not os.path.exists(ckpt):
            continue
        m = YOLO(ckpt).val(data=data, split='val', imgsz=imgsz, device='0',
                           workers=1, verbose=False, plots=False)
        out.append({'method': method, 'seed': seed, 'run': run,
                    'protocol': which, 'map50': float(m.box.map50),
                    'map50_95': float(m.box.map), 'data': data, 'ckpt': ckpt})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parallel', type=int, default=3)
    ap.add_argument('--filter', default=None)
    ap.add_argument('--runs-dir', default=os.environ.get('LCPA_RUNS', DEFAULT_RUNS),
                    help='Comma-separated list of run roots searched in order')
    ap.add_argument('--out-last', default='/tmp/det_eval_last.jsonl')
    ap.add_argument('--out-best', default='/tmp/det_eval_best.jsonl')
    a = ap.parse_args()
    runs_dirs = [d for d in a.runs_dir.split(',') if d]
    if not runs_dirs:
        ap.error('Provide detector run roots with --runs-dir or LCPA_RUNS')
    jobs = [j for j in JOBS if a.filter is None or re.search(a.filter, j[2])]
    last_rows, best_rows = [], []
    with ProcessPoolExecutor(max_workers=a.parallel) as ex:
        futs = {ex.submit(eval_one, j, runs_dirs): j for j in jobs}
        for f in as_completed(futs):
            for r in f.result():
                (best_rows if r['protocol'] == 'best' else last_rows).append(r)
                print(json.dumps(r), flush=True)
    with open(a.out_last, 'w') as fh:
        for r in sorted(last_rows, key=lambda r: (r['method'], r['seed'])):
            fh.write(json.dumps(r) + '\n')
    with open(a.out_best, 'w') as fh:
        for r in sorted(best_rows, key=lambda r: (r['method'], r['seed'])):
            fh.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main()
