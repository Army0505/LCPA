from pathlib import Path
import cv2 as cv, numpy as np, sys
import os, csv, json, math, statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon, Circle
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from collections import defaultdict
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.3, 'pdf.fonttype': 42, 'axes.linewidth': 0.6, 'axes.labelpad': 1.2, 'axes.spines.top': False, 'axes.spines.right': False, 'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.major.pad': 1.8, 'ytick.major.pad': 1.8, 'axes.axisbelow': True, 'image.composite_image': False, 'mathtext.fontset': 'dejavusans'})
ink = '#132F43'
mid = '#3D5365'
grid = '#D4DFE4'
blue = '#196DB2'
teal = '#007866'
gold = '#AD5217'
purple = '#6641AB'
red = '#BC3C46'
plt.rcParams.update({'text.color': ink, 'axes.labelcolor': ink, 'xtick.color': mid, 'ytick.color': mid, 'axes.edgecolor': '#78909F'})
out = Path(sys.argv[1])
out.mkdir(exist_ok=True, parents=True)
metrics = Path('metrics')

def page(h):
    global fig, H
    H = h
    fig = plt.figure(figsize=(400 / 72, h / 72), dpi=160, facecolor='white')

def axis(x, y, w, h):
    return fig.add_axes([x / 400, 1 - (y + h) / H, w / 400, h / H])

def text(x, y, s, z=7.6, c=ink, b=False, align='center', **kw):
    fig.text(x / 400, 1 - y / H, s, fontsize=z, color=c, weight='bold' if b else 'normal', ha=align, va='center', **kw)

def rect(x, y, w, h, fc, ec='none', lw=0.6, z=0):
    fig.add_artist(Rectangle((x / 400, 1 - (y + h) / H), w / 400, h / H, transform=fig.transFigure, facecolor=fc, edgecolor=ec, lw=lw, zorder=z))

def line(x, y, x1, y1, c=mid, lw=0.7, style='-', z=1):
    fig.add_artist(Line2D([x / 400, x1 / 400], [1 - y / H, 1 - y1 / H], color=c, lw=lw, ls=style, transform=fig.transFigure, zorder=z))

def save(n):
    fig.savefig(out / ('lcpa_fig%d.pdf' % n), metadata={'Title': 'LCPA | Figure %d' % n}, dpi=450)
    plt.close(fig)

def photo(arr, x, y, w, h):
    ax = axis(x, y, w, h)
    ax.set_axis_off()
    ax.imshow(arr[:, :, ::-1], interpolation='none', aspect='auto')
    return ax

def detect():
    data = defaultdict(list)
    for l in (metrics / 'detection_eval_last.jsonl').read_text().splitlines():
        r = json.loads(l)
        data[r['method']].append((r['map50'] * 100, r['map50_95'] * 100))
    order = ['Infrared', 'Visible', 'Convex sum', 'Fixed two-end clip', 'Fixed two-threshold', 'Text-IF', 'YDTR', 'CDDFuse', 'FreeFusion', 'UP-Fusion', 'PCDFusion', 'PIAFusion', 'LCPA']
    page(217)
    y = 22
    step = 13.45
    for (j, m) in enumerate(order):
        pos = y + j * step
        if j == 12 or j == 4 or j % 2 == 0:
            rect(1, pos - step / 2, 398, step, '#E1F4EE' if j == 12 else '#FFF1DE' if j == 4 else '#F2F5F7')
        text(4, pos, m, 7.15, teal if j == 12 else gold if j == 4 else ink, j in (12, 4), 'left')
        if j in (2, 5):
            line(1, pos - step / 2, 399, pos - step / 2, '#B6C5CE', 0.5)
    text(4, 7, 'Input or method', 7.9, ink, True, 'left')
    for (i, (l, r, lo, hi, title)) in enumerate([(99, 211, 79, 83.5, 'mAP@0.5 (%)'), (251, 365, 54.8, 58, 'mAP@0.5:0.95 (%)')]):
        text((l + r + 13) / 2, 7, title, 7.9, ink, True)
        trans = lambda val: l + (val - lo) / (hi - lo) * (r - l)
        for v in range(math.ceil(lo), math.floor(hi) + 1):
            x = trans(v)
            line(x, y - step / 2, x, y + 12.5 * step, '#CBD6DC', 0.43)
            text(x, 199, str(v), 7.1, mid)
        for (j, m) in enumerate(order):
            pos = y + j * step
            vals = [v[i] for v in data[m]]
            mu = statistics.mean(vals)
            x = trans(mu)
            c = teal if j == 12 else gold if j == 4 else blue if j >= 5 else mid
            if len(vals) > 1:
                sd = statistics.stdev(vals)
                a = trans(mu - sd)
                b = trans(mu + sd)
                line(a, pos, b, pos, c, 0.94)
                for z in [a, b]:
                    line(z, pos - 1.8, z, pos + 1.8, c, 0.73)
            fig.add_artist(Line2D([x / 400], [1 - pos / H], transform=fig.transFigure, marker='o' if j >= 2 else 's', markersize=4.5, mfc=c, mec='white', mew=0.45, zorder=3))
            text(r + 30, pos, '%.2f' % mu, 7.1, c if j in [4, 12] else ink, j in [4, 12], 'right')
    text(4, 211, '■  One run       ●  Three-seed mean       ├─┤  ±1 sample standard deviation', 6.9, mid, False, 'left')
    save(6)
detect()
