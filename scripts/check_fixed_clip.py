from pathlib import Path
import cv2 as cv, numpy as np, csv, sys
cv.setNumThreads(1)

def files(folder):
    return {p.stem: p for p in Path(folder).iterdir() if p.suffix.lower() in ('.png', '.jpg', '.bmp', '.jpeg', '.tif', '.tiff')}
with open(sys.argv[1], 'w', newline='') as f:
    out = csv.writer(f)
    out.writerow(['dataset', 'id', 'low_count', 'high_count', 'pixels', 'state', 'Gmin', 'Gmax'])
    for (lab, root, v, n) in [('M3FD', 'dataset/test/M3FD', 'rgb', 842), ('WHU', 'dataset/test/whu', 'rgb', 3456), ('Potsdam', '/tmp/potsdam_crop/test', 'vis', 2268)]:
        (a, b) = (files(root + '/ir'), files(root + '/' + v))
        assert len(a) == n and a.keys() == b.keys(), (lab, len(a), len(b))
        counts = [0] * 4
        lo = hi = total = constant = 0
        for s in sorted(a):
            I = cv.imread(str(a[s]), 0)
            V = cv.cvtColor(cv.imread(str(b[s])), cv.COLOR_BGR2YCrCb)[:, :, 0]
            G = I.astype(np.int16) + V
            l = np.count_nonzero(G <= 89)
            h = np.count_nonzero(G > 357)
            state = int(l > 0) + 2 * int(h > 0)
            counts[state] += 1
            lo += l
            hi += h
            total += G.size
            constant += int(np.minimum(np.maximum(float(G.max()), 89.25), 357) == np.minimum(np.maximum(float(G.min()), 89.25), 357))
            out.writerow([lab, s, l, h, G.size, ['none', 'low', 'high', 'both'][state], G.min() / 255, G.max() / 255])
        print(lab, n, 'none,low,high,both', counts, 'low/high % pixels', 100 * lo / total, 100 * hi / total, 'flat', constant, flush=True)
