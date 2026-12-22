import csv, hashlib, json, sys, shutil
from pathlib import Path
import cv2
import numpy as np
from concurrent.futures import ProcessPoolExecutor
X = Path(__file__).resolve().parent
sys.path[:0] = [str(X / 'lib'), str(Path.cwd())]
out = Path(sys.argv[1]).resolve()
smoke = sys.argv[2] == 'smoke'
train = (X / 'train.txt').read_text().split()
val = (X / 'val.txt').read_text().split()
groups = dict((line.split() for line in (X / 'groups.txt').read_text().splitlines()))
assert len(set(train)) == len(train) == 2686 and len(set(val)) == len(val) == 672
assert not set(train) & set(val) and (not {'00000', '00016'} & set(val + train))
assert list(groups) == val and len(set(groups.values())) == 26
images = Path('dataset/train/M3FD')

def img(s, k):
    return str(images / k / 'target' / (s + '.png'))

def hashfile(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
for s in train + val:
    assert all((Path(img(s, k)).is_file() for k in ('ir', 'rgb'))), s
assert hashfile(X / 'global.pth') == 'c86eeb3a8de048d1a58c549553b92eac2c26ef8b295c22e7ecd010263be5fbfa'
assert hashfile(X / 'train.txt') == '330265ca2a08aee0eb131f6ea6524d9ba39fc8b54c7b6aabdf537ea4b2a279fa'
assert hashfile(X / 'val.txt') == 'bbafa8d71767ccc731fb3714c3803e12713d5be0a9c44f089758fe4771f80d76'
assert hashfile(X / 'groups.txt') == 'd90a4fd34d6887c4b0556b410a7d1bd883373d0a61b89e2dc2b4254b760746ff'
cv2.setNumThreads(1)
stems = val[::56] if smoke else val
arms = {'control': 0.0, 'edge': 0.05}
names = ['baseline', *arms]
epochs = 1 if smoke else 5
steps = 2 if smoke else len(train) // 8

def savecsv(name, rows):
    with open(out / name, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def run():
    import torch, kornia
    from rgcpf import LCPA, imread_gray_y, per_image_minmax, scd_surrogate, grad_loss
    from edge_loss import opposite_edge_loss
    torch.manual_seed(1234)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    rng = np.random.default_rng(1234)
    ck = torch.load(X / 'global.pth', map_location='cpu', weights_only=True)
    assert ck['epoch'] == 19 and ck['scale'] == 4 and (not ck['ablate_gains']) and (not ck['local_thresh'])
    assert ck['fixed_lo'] is None and ck['fixed_hi'] is None

    def model():
        m = LCPA(scale=4).cuda()
        m.load_state_dict(ck['model'], strict=True)
        for (k, p) in m.named_parameters():
            p.requires_grad_(k.startswith(('trunk.', 'head.')))
        assert sum((p.numel() for p in m.parameters() if p.requires_grad)) == 10947
        return m
    models = {n: model() for n in names}
    ref = models['baseline'].eval()

    def bounds(m):
        return [float(0.8 * m.lo_raw.sigmoid()), float(1 + 1.5 * m.hi_raw.sigmoid())]
    print('mode', sys.argv[2], 'samples', len(train), len(stems), 'steps', steps, 'epochs', epochs, 'bounds', bounds(ref))
    config = dict(seed=1234, batch=8, crop=384, epochs=epochs, steps=steps, lr=0.0002, w_opp=arms, opp_floor=0.6, bounds=bounds(ref), mode=sys.argv[2], torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0), hashes={p.name: hashfile(p) for p in [X / 'experiment.py', X / 'global.pth', X / 'train.txt', X / 'val.txt', X / 'groups.txt', *sorted((X / 'lib').glob('*.py'))]})
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    opt = {n: torch.optim.Adam([p for p in models[n].parameters() if p.requires_grad], lr=0.0002) for n in arms}
    ssim = kornia.losses.SSIMLoss(window_size=11, reduction='mean')
    history = []
    for ep in range(epochs):
        order = rng.permutation(len(train))
        totals = {n: np.zeros(4) for n in arms}
        digest = hashlib.sha256()
        for it in range(steps):
            batch = []
            for j in order[8 * it:8 * (it + 1)]:
                s = train[j]
                (i, v, _) = imread_gray_y(img(s, 'ir'), img(s, 'rgb'))
                (h, w) = i.shape
                if min(h, w) < 384:
                    sc = max(384 / h, 384 / w)
                    (h, w) = (round(h * sc), round(w * sc))
                    (i, v) = (cv2.resize(i, (w, h)), cv2.resize(v, (w, h)))
                y = rng.integers(0, max(1, h - 384))
                x = rng.integers(0, max(1, w - 384))
                digest.update(f'{s},{y},{x}\n'.encode())
                batch.append([a[y:y + 384, x:x + 384] for a in (i, v)])
            (i, v) = (torch.from_numpy(np.array(batch)).cuda().float() / 255.0).chunk(2, dim=1)
            for (n, weight) in arms.items():
                m = models[n]
                fn = per_image_minmax(m(i, v))
                if it == ep == 0:
                    if n == 'control':
                        first = fn.detach()
                    else:
                        assert torch.equal(first, fn.detach())
                base = scd_surrogate(fn, i, v) + 0.2 * (ssim(fn, i) + ssim(fn, v)) + 0.3 * grad_loss(fn, i, v, grad_scale=1.1) + 0.5 * (fn.std((1, 2, 3)) - 0.2).square().mean()
                (edge, counts) = opposite_edge_loss(fn, i, v, 0.6, return_stats=True)
                loss = base + weight * edge if weight else base
                assert torch.isfinite(loss)
                opt[n].zero_grad(set_to_none=True)
                loss.backward()
                assert m.lo_raw.grad is None and m.hi_raw.grad is None
                opt[n].step()
                totals[n] += np.array([base.item(), edge.item(), loss.item(), counts[1].item()])
            if (it + 1) % 50 == 0:
                print('epoch', ep + 1, 'batch', it + 1, '/', steps)
        for n in arms:
            m = models[n]
            assert all((torch.equal(getattr(m, k), getattr(ref, k)) for k in ['lo_raw', 'hi_raw']))
            assert all((torch.isfinite(p).all() for p in m.parameters()))
            assert any((not torch.equal(p, q) for (p, q) in zip(m.head.parameters(), ref.head.parameters())))
            assert any((not torch.equal(p, q) for (p, q) in zip(m.trunk.parameters(), ref.trunk.parameters())))
            (b, e, l, ct) = totals[n] / steps
            assert ct > 0
            row = dict(epoch=ep + 1, arm=n, base=b, edge=e, total=l, opp_pixels=ct, lo=bounds(m)[0], hi=bounds(m)[1], batch_hash=digest.hexdigest())
            print(row)
            history.append(row)
            torch.save(dict(ck, model=m.state_dict(), epoch=ep, base_epoch=19, finetune_epochs=ep + 1, w_opp=arms[n], opp_floor=0.6, frozen_thresholds=True), out / (n + '.pth'))
        savecsv('training.csv', history)
    assert any((not torch.equal(p, q) for (p, q) in zip(models['control'].parameters(), models['edge'].parameters())))
    if shutil.disk_usage(out).free < 4 * 1024 ** 3 and (not smoke):
        raise OSError('Less than 4 GiB available for evaluation images')
    with torch.inference_mode():
        for (n, m) in models.items():
            (out / n).mkdir()
            m.eval()
            if n in arms:
                m.load_state_dict(torch.load(out / (n + '.pth'), map_location='cpu', weights_only=True)['model'])
            assert bounds(m) == bounds(ref)
        native = []
        for (j, s) in enumerate(stems):
            (ir, y, bgr) = imread_gray_y(img(s, 'ir'), img(s, 'rgb'))
            (i, v) = [torch.from_numpy(a[None, None].astype('float32') / 255).cuda() for a in (ir, y)]
            for (n, m) in models.items():
                fn = per_image_minmax(m(i, v))
                assert torch.isfinite(fn).all()
                (loss, c) = opposite_edge_loss(fn, i, v, 0.6, return_stats=True)
                native.append(dict(image=s, arm=n, group=groups[s], edge_loss=loss.item(), opp=c[1].item(), weak=c[2].item()))
                ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
                ycc[:, :, 0] = np.clip(fn[0, 0].cpu().numpy() * 255.0, 0, 255).astype('uint8')
                assert cv2.imwrite(str(out / n / (s + '.png')), cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR))
            if (j + 1) % 100 == 0:
                print('fused', j + 1)
        savecsv('native.csv', native)

def measure(s):
    from test_metric.Evaluator import Evaluator as E, image_read_cv2
    from fmi import fmi_pixel
    (i, v) = [image_read_cv2(img(s, k), 'GRAY') for k in ('ir', 'rgb')]

    def sobel(a):
        return np.stack([cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1)])
    (a, b) = (sobel(i), sobel(v))
    (gi, gv) = [np.linalg.norm(g, axis=0) for g in (a, b)]
    peak = np.maximum(gi, gv)
    inner = np.zeros_like(peak, bool)
    inner[2:-2, 2:-2] = True
    strong = inner & (peak >= np.percentile(peak[inner], 90)) & (peak > 0)
    opp = strong & (np.minimum(gi, gv) >= 0.5 * peak) & ((a * b).sum(0) / np.maximum(gi * gv, 1e-06) < -0.8660254)
    rows = []
    for n in names:
        f = image_read_cv2(str(out / n / (s + '.png')), 'GRAY')
        if f.max() > f.min():
            f = (f - f.min()) / (f.max() - f.min()) * 255.0
        weak = np.linalg.norm(sobel(f), axis=0) < 0.5 * peak
        rows.append(dict(image=s, group=groups[s], arm=n, EN=E.EN(f), SD=E.SD(f), SF=E.SF(f), AG=E.AG(f), SCD=E.SCD(f, i, v), VIF=E.VIFF(f, i, v), MI=E.MI(f, i, v), Qabf=E.Qabf(f, i, v), FMI=fmi_pixel(f / 255.0, i / 255.0, v / 255.0), opp=int(opp.sum()), weak=int((opp & weak).sum())))
    return rows

def evaluate():
    with ProcessPoolExecutor(5) as pool:
        rows = []
        for (j, r) in enumerate(pool.map(measure, stems, chunksize=2)):
            rows.extend(r)
            if (j + 1) % 50 == 0:
                print('evaluated', j + 1)
    savecsv('per_image.csv', rows)
    native = list(csv.DictReader(open(out / 'native.csv')))
    idx = np.unique([groups[s] for s in stems], return_inverse=True)[1].reshape(-1)
    size = np.bincount(idx)
    assert smoke or len(size) == 26
    weights = np.random.default_rng(1234).multinomial(len(size), np.ones(len(size)) / len(size), size=20000)

    def col(src, n, k):
        subset = [q for q in src if q['arm'] == n]
        assert [q['image'] for q in subset] == stems
        x = np.array([float(q[k]) for q in subset])
        assert np.isfinite(x).all()
        return x

    def grouped(x):
        return np.bincount(idx, weights=x)
    keys = 'EN SD SF AG SCD VIF MI Qabf FMI'.split()
    old = json.loads((X / 'ref.json').read_text())
    for k in keys:
        err = np.max(abs(col(rows, 'baseline', k) - np.array([old[val.index(s)][k] for s in stems])))
        print('baseline max error', k, err)
        if err > 0.0001:
            raise RuntimeError('Baseline mismatch: ' + k)
    result = {n: {} for n in names}
    comparisons = []
    for k in keys + ['attenuation224', 'attenuation_native', 'native_penalty']:
        src = native if k in ['attenuation_native', 'native_penalty'] else rows
        if k.startswith('attenuation'):
            den = grouped(col(src, 'baseline', 'opp'))
            assert all((np.array_equal(den, grouped(col(src, n, 'opp'))) for n in arms))
            num = {n: grouped(col(src, n, 'weak')) for n in names}
        else:
            den = size
            num = {n: grouped(col(src, n, 'edge_loss' if k == 'native_penalty' else k)) for n in names}
        assert den.sum() > 0
        for n in names:
            result[n][k] = float(num[n].sum() / den.sum())
        for (u, v) in [('edge', 'control'), ('edge', 'baseline'), ('control', 'baseline')]:
            diff = num[u] - num[v]
            valid = den > 0
            bootden = weights @ den
            ci = np.quantile((weights @ diff)[bootden > 0] / bootden[bootden > 0], [0.025, 0.975])
            comparisons.append(dict(pair=u + '-' + v, metric=k, difference=diff.sum() / den.sum(), lower=ci[0], upper=ci[1], groups_up=int((diff[valid] > 0).sum()), groups=int(valid.sum())))
    savecsv('paired.csv', comparisons)
    savecsv('means.csv', [dict(arm=n, **r) for (n, r) in result.items()])
    criteria = {}
    for n in ['control', 'baseline']:
        d = {k: result['edge'][k] - result[n][k] for k in result[n]}
        criteria[n] = {'Qabf_gain': d['Qabf'] >= 0.002, 'SCD_guard': d['SCD'] >= -0.005, 'attenuation224_lower': d['attenuation224'] < 0, 'FMI_non_decrease': d['FMI'] >= 0}
    decision = 'SMOKE_ONLY' if smoke else 'VERIFY_SEEDS' if all((all(r.values()) for r in criteria.values())) else 'KEEP_BASELINE'
    record = dict(mode=sys.argv[2], means=result, criteria=None if smoke else criteria, decision=decision)
    (out / 'summary.json').write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))
    print('DONE', out)
if __name__ == '__main__':
    if sys.argv[3] == 'train':
        run()
    elif sys.argv[3] == 'evaluate':
        evaluate()
    else:
        raise ValueError(sys.argv)
