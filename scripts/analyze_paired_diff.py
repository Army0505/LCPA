#!/usr/bin/env python3
import argparse
import csv
import json
import numpy as np


def load(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    keys = [k for k in rows[0] if k != 'image']
    return {r['image']: {k: float(r[k]) for k in keys} for r in rows}, keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--variant', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-boot', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    (base, keys) = load(a.base)
    (var, _) = load(a.variant)
    ims = sorted(set(base) & set(var))
    rng = np.random.default_rng(a.seed)
    out = {'n': len(ims), 'metrics': {}}
    for k in keys:
        b = np.array([base[i][k] for i in ims])
        v = np.array([var[i][k] for i in ims])
        d = v - b
        boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(a.n_boot)])
        m = {
            'base_mean': float(b.mean()),
            'variant_mean': float(v.mean()),
            'diff_mean': float(d.mean()),
            'diff_median': float(np.median(d)),
            'ci_lo': float(np.percentile(boot, 2.5)),
            'ci_hi': float(np.percentile(boot, 97.5)),
            'win': int((d > 0).sum()),
            'loss': int((d < 0).sum()),
            'tie': int((d == 0).sum()),
        }
        out['metrics'][k] = m
        print(k, json.dumps(m))
    json.dump(out, open(a.out, 'w'), indent=2)


if __name__ == '__main__':
    main()
