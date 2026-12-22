#!/usr/bin/env python3
"""Offline summary for the corrected DroneVehicle test JSONs.

Copies the archived per-run JSONs (dv_test/test/<method>_s<seed>.json) into a
temporary working copy and writes summary.csv and contrasts.csv from the copy.
The archived files are never modified. This differs from `run_dv.py summary`,
which reads <LCPA_DV_OUT>/test of a completed local run.
"""
import argparse
import csv
import json
import shutil
import statistics
import tempfile
from pathlib import Path

M = ('LCPA', 'LF', 'UL', 'UF', 'SUM', 'PIAFusion', 'FreeFusion', 'IR', 'RGB')
SEEDS = (0, 1, 2)


def main():
    d = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument('--json-dir', default=str(d / 'test'),
                    help='directory with <method>_s<seed>.json (default: dv_test/test)')
    ap.add_argument('--out-dir', default=None,
                    help='output directory (default: a new temporary directory)')
    a = ap.parse_args()
    src = Path(a.json_dir).resolve()
    out = Path(a.out_dir) if a.out_dir else Path(tempfile.mkdtemp(prefix='lcpa_dv_summary_'))
    (out / 'test').mkdir(parents=True, exist_ok=True)
    for m in M:
        for i in SEEDS:
            name = f'{m}_s{i}.json'
            shutil.copyfile(src / name, out / 'test' / name)
    rows, scores = [], {}
    for m in M:
        v = [json.loads((out / 'test' / f'{m}_s{i}.json').read_text()) for i in SEEDS]
        scores[m] = v
        row = [m]
        for k in ['map50', 'map5095']:
            x = [q[k] for q in v]
            row.extend(x + [statistics.mean(x), statistics.stdev(x)])
        rows.append(row)
    rows.sort(key=lambda r: r[9], reverse=True)
    with (out / 'summary.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method'] + [k + '_' + z for k in ['mAP50', 'mAP50-95'] for z in ['s0', 's1', 's2', 'mean', 'sample_sd']])
        w.writerows(rows)
    with (out / 'contrasts.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['LCPA_minus', 'metric', 's0', 's1', 's2', 'mean_pp', 'positive_seeds'])
        for m in M[1:]:
            for k in ['map50', 'map5095']:
                x = [u[k] - v[k] for u, v in zip(scores['LCPA'], scores[m])]
                w.writerow([m, k, *x, statistics.mean(x), sum(q > 0 for q in x)])
    print('wrote', out / 'summary.csv', 'and', out / 'contrasts.csv')
    print((out / 'summary.csv').read_text())


if __name__ == '__main__':
    main()
