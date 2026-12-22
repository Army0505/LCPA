import torch
import torch.nn.functional as F

def sobel_xy(x):
    k = x.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8
    return F.conv2d(x, torch.stack((k, k.T)).unsqueeze(1))

def opposite_edge_loss(fn, ir, vis, floor=0.6, return_stats=False):
    with torch.no_grad():
        (a, b) = (sobel_xy(ir.float()), sobel_xy(vis.float()))
        (ma, mb) = (a.norm(dim=1, keepdim=True), b.norm(dim=1, keepdim=True))
        peak = torch.maximum(ma, mb)
        cutoff = torch.quantile(peak.flatten(1), 0.9, dim=1)[:, None, None, None]
        strong = (peak >= cutoff) & (peak > 1e-06)
        reverse = (a * b).sum(1, keepdim=True) < -0.8660254 * ma * mb
        mask = strong & (torch.minimum(ma, mb) >= 0.5 * peak) & reverse
        axis = torch.where(ma > mb, a, b) / peak.clamp_min(1e-06)
    gf = sobel_xy(fn.float())
    p = (gf * axis).sum(1, keepdim=True)
    mag = torch.where(p >= 0, p, -p)
    loss = (F.relu(floor * peak - mag) * mask).sum() / mask.sum().clamp_min(1)
    if not return_stats:
        return loss
    weak = gf.detach().norm(dim=1, keepdim=True) < 0.5 * peak
    return (loss, torch.stack([strong.sum(), mask.sum(), (mask & weak).sum(), (strong & weak).sum(), (mask & (mag < floor * peak)).sum()]))
