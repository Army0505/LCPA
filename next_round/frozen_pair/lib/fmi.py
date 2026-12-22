import numpy as np

def _edge(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float64)
    gx = np.gradient(img, axis=1)
    gy = np.gradient(img, axis=0)
    return np.hypot(gx, gy)

def _joint_hist(x: np.ndarray, y: np.ndarray, bins: int=256):
    (h, _, _) = np.histogram2d(x.ravel(), y.ravel(), bins=bins)
    p = h / max(h.sum(), 1.0)
    px = p.sum(axis=1)
    py = p.sum(axis=0)
    return (p, px, py)

def _entropy(prob: np.ndarray) -> float:
    prob = prob[prob > 0]
    return float(-np.sum(prob * np.log2(prob)))

def _mi(x: np.ndarray, y: np.ndarray, bins: int=256) -> float:
    (p, px, py) = _joint_hist(x, y, bins)
    joint = np.outer(px, py)
    nz = (p > 0) & (joint > 0)
    return float(np.sum(p[nz] * np.log2(p[nz] / joint[nz])))

def _fmi(x: np.ndarray, y: np.ndarray, bins: int=256) -> float:
    (ex, ey) = (_edge(x), _edge(y))
    denom = _entropy(_joint_hist(ex, ey, bins)[1]) + _entropy(_joint_hist(ex, ey, bins)[2])
    if denom <= 0:
        return 0.0
    return _mi(ex, ey, bins) / denom

def fmi_pixel(fused: np.ndarray, ir: np.ndarray, vis: np.ndarray, bins: int=256) -> float:
    return 0.5 * (_fmi(ir, fused, bins) + _fmi(vis, fused, bins))
