# -*- coding: utf-8 -*-
"""SI figure: SHAP beeswarms for the 6 targets not shown in main Fig 5
(c = total density, d = Chl-a are in the main figure; 2026-11-23 pair
decision, so the exceedance classifier moves here). Style = exact replica of
the submitted SI_fig4_beeswarms (szx/submission_code/fig4_shap_importance.py):
2 x 3 grid, coolwarm colouring with 5-95 percentile normalisation, per-panel
colorbar, red zoo labels. S shown as-is, no negative-control annotation
(user decision). Reads the authoritative npz; no model is fitted here."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from mpl_toolkits.axes_grid1 import make_axes_locatable
import config as C

FIGDIR = os.path.join(C.ROOT, 'figures')
RES = C.RESULTS_DIR
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
    'svg.fonttype': 'none', 'pdf.fonttype': 42, 'font.size': 9,
    'axes.spines.right': False, 'axes.spines.top': False,
    'axes.linewidth': 0.8, 'legend.frameon': False,
})
ZOO_RED = '#B64342'
ZOO = C.ZOO5
PRETTY = {'TN': 'TN', 'TP': 'TP', 'DO': 'DO', 'pH': 'pH',
          'Turbidity': 'Turbidity', 'WaterTemp': 'Water temp.',
          'TN/TP': 'TN:TP', 'Latitude': 'Latitude', 'Longitude': 'Longitude',
          'Season_code': 'Season', **{z: z.replace('Zoo_', '') for z in ZOO}}
TNAME = {'eutrophic': 'Chl-a exceedance', 'Chlorophyta': 'Chlorophyta',
         'Cryptista': 'Cryptista', 'Bacillariophyta': 'Bacillariophyta',
         'Cyanobacteriota': 'Cyanobacteriota', 'S': 'Richness'}
XLAB = {'eutrophic': 'SHAP value (log-odds)'}
SI_TARGETS = ['eutrophic', 'Chlorophyta', 'Cryptista', 'Bacillariophyta',
              'Cyanobacteriota', 'S']

npz = np.load(os.path.join(RES, 'final_shap_values.npz'), allow_pickle=True)
feats = list(npz['features'])
Xv = npz['X'].astype(float)
is_zoo = np.array([f in ZOO for f in feats])


def draw_beeswarm(ax, cax, target, xlabel, topn=12, title=None):
    sv = npz[f'{target}_shap']
    mi = np.abs(sv).mean(0); order = np.argsort(mi)[::-1][:topn][::-1]
    rng = np.random.default_rng(34)
    for row, fi in enumerate(order):
        vals = sv[:, fi]; fv = Xv[:, fi]
        lo, hi = np.nanpercentile(fv, 5), np.nanpercentile(fv, 95)
        cnorm = np.clip((fv - lo) / (hi - lo + 1e-9), 0, 1)
        jit = rng.uniform(-0.32, 0.32, size=len(vals))
        ax.scatter(vals, row + jit, c=cnorm, cmap='coolwarm', s=5, alpha=0.75,
                   edgecolors='none', vmin=0, vmax=1, rasterized=True)
    ax.axvline(0, color='#272727', lw=0.8)
    ax.set_yticks(range(len(order)))
    labs = ax.set_yticklabels([PRETTY[feats[i]] for i in order], fontsize=5.8)
    for k, fi in enumerate(order):
        labs[k].set_color(ZOO_RED if is_zoo[fi] else '#272727')
    ax.set_xlabel(xlabel, fontsize=5.8)
    ax.set_ylim(-0.6, len(order) - 0.4)
    cb = plt.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap='coolwarm'),
                      cax=cax)
    cb.set_label('Feature value', fontsize=5.8)
    cb.set_ticks([0, 1]); cb.set_ticklabels(['Low', 'High'])
    cb.ax.tick_params(labelsize=5.5)
    if title:
        ax.set_title(title, fontsize=6.6, fontweight='bold', pad=3)


fig = plt.figure(figsize=(7.5, 6.4))
gs = fig.add_gridspec(2, 3, wspace=0.72, hspace=0.62)
for k, t in enumerate(SI_TARGETS):
    ax = fig.add_subplot(gs[k // 3, k % 3])
    cax = make_axes_locatable(ax).append_axes('right', size='4%', pad=0.06)
    draw_beeswarm(ax, cax, t, XLAB.get(t, 'SHAP value'), title=TNAME[t])
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(os.path.join(FIGDIR, f'FigS_beeswarms.{ext}'),
                bbox_inches='tight', dpi=600 if ext == 'png' else None)
plt.close(fig)
print('FigS_beeswarms written')
