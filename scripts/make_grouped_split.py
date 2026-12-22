#!/usr/bin/env python3
import os
import cv2
import numpy as np
from scipy.sparse import csr_matrix, lil_matrix
from scipy.sparse.csgraph import connected_components
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IR = os.path.join(ROOT, 'dataset/train/M3FD/ir/target')
VIS = os.path.join(ROOT, 'dataset/train/M3FD/rgb/target')
EXCL = {'00000', '00016'}
OUT_DIR = os.path.join(ROOT, 'results/lcpa_review6_20261218/splits')
MAX_GAP = 2
SIM_TH = 0.9
TARGET_VAL = 672
SPLIT_SEED = 1234

def main():
    stems = sorted((os.path.splitext(f)[0] for f in os.listdir(IR) if f.endswith('.png')))
    stems = [s for s in stems if s not in EXCL]
    feats = []
    for s in stems:
        a = cv2.imread(os.path.join(IR, s + '.png'), 0)
        b = cv2.imread(os.path.join(VIS, s + '.png'), 0)
        t = np.concatenate([cv2.resize(a, (48, 64)).astype(np.float32).ravel(), cv2.resize(b, (48, 64)).astype(np.float32).ravel()])
        feats.append(t)
    T = np.stack(feats)
    T = (T - T.mean(1, keepdims=True)) / (T.std(1, keepdims=True) + 1e-06)
    S = T @ T.T / T.shape[1]
    idx = np.array([int(s) for s in stems])
    A = lil_matrix((len(stems), len(stems)), dtype=bool)
    for i in range(1, len(stems)):
        if idx[i] - idx[i - 1] <= MAX_GAP:
            A[i, i - 1] = A[i - 1, i] = 1
    A = A.tocsr()
    B = csr_matrix(S >= SIM_TH)
    M = (A.astype(np.int8) + B.astype(np.int8) > 0).astype(bool).tocsr()
    (n, lab) = connected_components(M, directed=False)
    sizes = np.bincount(lab)
    rng = np.random.default_rng(SPLIT_SEED)
    order = rng.permutation(n)
    val = np.zeros(len(stems), bool)
    cnt = 0
    for c in order:
        if cnt + sizes[c] <= TARGET_VAL:
            val[lab == c] = True
            cnt += int(sizes[c])
    train = ~val
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, 'm3fd_grouped_train.txt'), 'w') as fh:
        for s in np.array(stems)[train]:
            fh.write(str(s) + '\n')
    with open(os.path.join(OUT_DIR, 'm3fd_grouped_val.txt'), 'w') as fh:
        for s in np.array(stems)[val]:
            fh.write(str(s) + '\n')
    max_sim = float(S[np.ix_(val, train)].max())
    min_gap = int(np.min(np.abs(idx[val][:, None] - idx[train][None, :])))
    print(f'stems={len(stems)} groups={n} val={int(val.sum())} train={int(train.sum())} max_cross_sim={max_sim:.3f} min_index_gap={min_gap}')
if __name__ == '__main__':
    main()
