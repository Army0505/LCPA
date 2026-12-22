#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
import numpy as np
from scipy import stats

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--ref', default='LCPA')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    by = defaultdict(lambda : {'map50': [], 'map50_95': []})
    with open(a.inp) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            by[r['method']]['map50'].append(r['map50'])
            by[r['method']]['map50_95'].append(r['map50_95'])
    summary = {}
    for (m, v) in sorted(by.items()):
        x50 = np.array(v['map50'], dtype=float)
        x95 = np.array(v['map50_95'], dtype=float)
        s = {'n': len(x50), 'map50_mean': float(x50.mean()), 'map50_std': float(x50.std(ddof=1)) if len(x50) > 1 else 0.0, 'map50_95_mean': float(x95.mean()), 'map50_95_std': float(x95.std(ddof=1)) if len(x95) > 1 else 0.0, 'seeds_map50': [round(float(t), 4) for t in x50], 'seeds_map50_95': [round(float(t), 4) for t in x95]}
        summary[m] = s
        print(f"{m:22s} n={s['n']} mAP50={s['map50_mean']:.3f}±{s['map50_std']:.3f} mAP50-95={s['map50_95_mean']:.3f}±{s['map50_95_std']:.3f} [{s['seeds_map50']}; {s['seeds_map50_95']}]")
    if a.ref in by:
        res = by[a.ref]
        xr50 = np.array(res['map50'], float)
        xr95 = np.array(res['map50_95'], float)
        summary['_vs_ref'] = {}
        for (m, v) in sorted(by.items()):
            if m == a.ref or len(v['map50']) < 2:
                continue
            xm50 = np.array(v['map50'], float)
            xm95 = np.array(v['map50_95'], float)
            rec = {}
            for (key, xr, xm) in [('map50', xr50, xm50), ('map50_95', xr95, xm95)]:
                t = stats.ttest_ind(xr, xm, equal_var=False)
                se2 = np.var(xr, ddof=1) / len(xr) + np.var(xm, ddof=1) / len(xm)
                df = se2 ** 2 / ((np.var(xr, ddof=1) / len(xr)) ** 2 / (len(xr) - 1) + (np.var(xm, ddof=1) / len(xm)) ** 2 / (len(xm) - 1))
                diff = float(xr.mean() - xm.mean())
                ci = float(stats.t.ppf(0.975, df) * np.sqrt(se2))
                rec[key] = {'diff_ref_minus_method': diff, 'ci95': [diff - ci, diff + ci], 'p': float(t.pvalue), 'df_welch_satterthwaite': float(df), 'df_welch_int': float(t.df)}
            summary['_vs_ref'][m] = rec
            print(f"{a.ref} - {m}: mAP50 diff={rec['map50']['diff_ref_minus_method']:+.3f} CI={rec['map50']['ci95'][0]:+.3f},{rec['map50']['ci95'][1]:+.3f} p={rec['map50']['p']:.3f} df={rec['map50']['df_welch_satterthwaite']:.2f}; mAP50-95 diff={rec['map50_95']['diff_ref_minus_method']:+.3f} CI={rec['map50_95']['ci95'][0]:+.3f},{rec['map50_95']['ci95'][1]:+.3f} p={rec['map50_95']['p']:.3f} df={rec['map50_95']['df_welch_satterthwaite']:.2f}")
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(summary, fh, indent=2)
if __name__ == '__main__':
    main()
