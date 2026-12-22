#!/usr/bin/env python3
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
OUT = 'text/RemoteSensing/images'
os.makedirs(OUT, exist_ok=True)
m3 = json.load(open('/tmp/sweep_m3fd.json'))
po = json.load(open('/tmp/sweep_pots.json'))
alphas = np.array(m3['alphas'])
(fig, axes) = plt.subplots(1, 3, figsize=(14.4, 4.4))
ax = axes[0]
for (rho, c, ls) in [(-0.3, 'tab:blue', '-'), (0.0, 'tab:green', '-'), (0.5, 'tab:orange', '-'), (0.8, 'tab:red', '-')]:
    ax.axhline(np.sqrt(2 - 2 * rho), color=c, ls=ls, lw=1.8, label=f'$\\rho={rho:g}$: $\\sqrt{{2-2\\rho}}={np.sqrt(2 - 2 * rho):.2f}$')
ax.axhline(2.0, color='crimson', ls='--', lw=1.5, label='additive $F=I+V$: SCD $=2$')
ax.scatter([0.5], [m3['raw_mean'][4]], marker='o', s=45, color='k', zorder=4, label=f"M3FD measured: {m3['raw_mean'][4]:.2f}")
ax.scatter([0.5], [po['raw_mean'][4]], marker='s', s=45, color='gray', zorder=4, label=f"Potsdam measured: {po['raw_mean'][4]:.2f}")
ax.set_xlim(0, 1)
ax.set_ylim(0.4, 2.05)
ax.set_xlabel('$\\alpha$')
ax.set_ylabel('SCD')
ax.set_title('(a) unnormalized convex blend $F=\\alpha I+(1-\\alpha)V$', fontsize=9)
ax.legend(fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
ax.grid(alpha=0.25)
ax = axes[1]
ax.plot(alphas, m3['raw_mean'], 'o-', color='tab:blue', lw=1.8, ms=4, label='M3FD, no output stretch')
ax.plot(alphas, m3['norm_mean'], 's-', color='tab:orange', lw=1.8, ms=4, label='M3FD, per-image min--max')
ax.plot(alphas, po['raw_mean'], 'o--', color='tab:blue', lw=1.4, ms=3, label='Potsdam, no output stretch')
ax.plot(alphas, po['norm_mean'], 's--', color='tab:orange', lw=1.4, ms=3, label='Potsdam, per-image min--max')
ax.axhline(m3['add_norm_mean'], color='tab:orange', ls=':', lw=1)
ax.axhline(po['add_norm_mean'], color='tab:orange', ls=':', lw=1)
ax.set_xlim(0, 1)
ax.set_ylim(0.5, 1.9)
ax.set_xlabel('$\\alpha$')
ax.set_ylabel('SCD')
ax.set_title('(b) measured through the metric pipeline', fontsize=9)
ax.legend(fontsize=6.8, loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=2, frameon=False)
ax.grid(alpha=0.25)
data = [('U2Fusion', 1.653, 0.339), ('PIAFusion', 1.331, 0.756), ('YDTR', 1.741, 0.606), ('CDDFuse', 1.673, 0.657), ('Text-IF', 1.372, 0.602), ('FreeFusion', 1.92, 0.566), ('UP-Fusion', 1.419, 0.712), ('PCDFusion', 1.605, 0.653), ('LCPA', 1.962, 0.573)]
ax = axes[2]
for (n, s, v) in data:
    c = 'crimson' if n == 'LCPA' else 'steelblue'
    m = '*' if n == 'LCPA' else 'o'
    sz = 170 if n == 'LCPA' else 45
    ax.scatter(v, s, c=c, marker=m, s=sz, edgecolor='k', zorder=3)
    ax.annotate(n, (v, s), textcoords='offset points', xytext=(4, 3) if n != 'FreeFusion' else (4, -9), fontsize=7.0)
ax.set_xlabel('VIF')
ax.set_ylabel('SCD')
ax.set_title('(c) SCD--VIF trade-off on M3FD', fontsize=9)
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_motivation.png'), dpi=300, bbox_inches='tight')
print('saved fig_motivation.png')
methods = ['Infrared', 'Visible', 'PIAFusion', 'YDTR', 'CDDFuse', 'Text-IF', 'FreeFusion', 'UP-Fusion', 'PCDFusion', 'LCPA']
m50 = [80.76, 80.7, 82.59, 81.17, 81.28, 79.6, 81.78, 82.07, 82.39, 82.31]
s50 = [0, 0, 0.41, 0.08, 0.36, 0.64, 0.57, 0.07, 0.43, 0.26]
m95 = [55.11, 55.65, 57.39, 56.58, 56.37, 55.0, 56.68, 57.21, 57.07, 57.28]
s95 = [0, 0, 0.26, 0.27, 0.3, 0.06, 0.47, 0.24, 0.09, 0.31]
x = np.arange(len(methods))
w = 0.38
(fig, ax) = plt.subplots(figsize=(9.0, 3.8))
b1 = ax.bar(x - w / 2, m50, w, yerr=s50, capsize=3, label='mAP@0.5', color='steelblue')
b2 = ax.bar(x + w / 2, m95, w, yerr=s95, capsize=3, label='mAP@0.5:0.95', color='darkorange')
ax.set_xticks(x)
ax.set_xticklabels(methods, rotation=15, fontsize=8)
ax.set_ylabel('mAP (%)')
ax.set_ylim(50, 86)
ax.legend(fontsize=8, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.22), frameon=False)
ax.grid(axis='y', alpha=0.25)
for bars in (b1, b2):
    for b in bars:
        ax.annotate(f'{b.get_height():.1f}', (b.get_x() + b.get_width() / 2, b.get_height()), textcoords='offset points', xytext=(0, 2), ha='center', fontsize=6)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_detection.png'), dpi=300, bbox_inches='tight')
print('saved fig_detection.png')
