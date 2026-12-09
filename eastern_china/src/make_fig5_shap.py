# -*- coding: utf-8 -*-
"""New main-text Figure 5, panels a-d (Results 4: descriptive SHAP
attribution; merged former 3.4/3.5). Style = EXACT replica of the submitted
Fig 4 (szx/submission_code/fig4_shap_importance.py): same palette
(ZOO_RED #B64342 / ENV_FILL #c4c4c4), RdBu_r directional dot-heatmap WITHOUT
axes (no spines, no tick marks), coolwarm beeswarms with 5-95 percentile
colour normalisation, jitter 0.32, seed 34.

  a  zooplankton vs environment importance share per target (stacked bars)
  b  directional dot-heatmap, feature x 8 targets (size = % mean|SHAP|,
     colour = signed Spearman corr of feature value vs SHAP value)
  c  beeswarm, total phytoplankton density
  d  beeswarm, Chl-a concentration        (focal pair decision 2026-11-23;
     exceedance beeswarm moved to the SI grid)

Panels e/f (vivid interaction networks, density + Chl) are drawn by the user
in R from results/vivid_export/vivi_matrix_*.csv (export_vivi_matrices.py)
and assembled with a-d afterwards -- this script leaves them out on purpose.

Data: results/final_shap_values.npz (+ X) -- Comb5, tuned-on-full-data
XGBoost, deepchem authoritative run. No model is fitted here.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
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
ENV_FILL = '#c4c4c4'
DIR_CMAP = 'RdBu_r'

ZOO = C.ZOO5
PRETTY = {'TN': 'TN', 'TP': 'TP', 'DO': 'DO', 'pH': 'pH',
          'Turbidity': 'Turbidity', 'WaterTemp': 'Water temp.',
          'TN/TP': 'TN:TP', 'Latitude': 'Latitude', 'Longitude': 'Longitude',
          'Season_code': 'Season', **{z: z.replace('Zoo_', '') for z in ZOO}}
TNAME = {'density': 'Total density', 'Chl': 'Chlorophyll-a', 'S': 'Richness',
         'Chlorophyta': 'Chlorophyta', 'Cryptista': 'Cryptista',
         'Bacillariophyta': 'Bacillariophyta',
         'Cyanobacteriota': 'Cyanobacteriota', 'eutrophic': 'Chl-a exceedance'}
TSHORT = {**TNAME, 'Chl': 'Chl-a'}
TARGETS_ALL = ['density', 'Chl', 'Cryptista', 'Chlorophyta',
               'Bacillariophyta', 'Cyanobacteriota', 'S', 'eutrophic']

npz = np.load(os.path.join(RES, 'final_shap_values.npz'), allow_pickle=True)
feats = list(npz['features'])
Xv = npz['X'].astype(float)
P = len(feats)
is_zoo = np.array([f in ZOO for f in feats])


def signed_corr(x, s):
    """Spearman sign of the feature-value <-> SHAP-value relationship."""
    rx = pd.Series(x).rank().values
    rs = pd.Series(s).rank().values
    if np.std(rx) < 1e-9 or np.std(rs) < 1e-9:
        return 0.0
    return float(np.corrcoef(rx, rs)[0, 1])


# ---- importance (% of column) + direction matrices over all 8 targets ----
imp = np.zeros((P, len(TARGETS_ALL)))
direc = np.zeros((P, len(TARGETS_ALL)))
for j, t in enumerate(TARGETS_ALL):
    sv = npz[f'{t}_shap']
    mi = np.abs(sv).mean(0)
    imp[:, j] = 100 * mi / mi.sum()
    for i in range(P):
        direc[i, j] = signed_corr(Xv[:, i], sv[:, i])

zoo_share = imp[is_zoo].sum(0)

# row order: env block then zoo block, each by descending total importance
tot = imp.sum(1)
env_idx = sorted([i for i in range(P) if not is_zoo[i]], key=lambda i: -tot[i])
zoo_idx = sorted([i for i in range(P) if is_zoo[i]], key=lambda i: -tot[i])
row_order = env_idx + zoo_idx


# ======================= PANEL A : zoo-vs-env importance share ================
def draw_a(ax):
    order = np.argsort(zoo_share)[::-1]
    yy = np.arange(len(order))[::-1]
    for k, j in enumerate(order):
        zs = zoo_share[j]; es = 100 - zs
        y = yy[k]
        ax.barh(y, es, color=ENV_FILL, edgecolor='white', linewidth=0.5)
        ax.barh(y, zs, left=es, color=ZOO_RED, edgecolor='white', linewidth=0.5)
        ax.text(101, y, f'{zs:.0f}%', va='center', ha='left', fontsize=6,
                color=ZOO_RED, fontweight='bold')
    ax.set_yticks(yy)
    ax.set_yticklabels([TNAME[TARGETS_ALL[j]] for j in order], fontsize=6.3)
    ax.set_xlim(0, 108); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel('Share of feature importance  (% mean|SHAP|)', fontsize=6.2)
    ax.axvline(50, color='#999999', lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.legend(handles=[Patch(color=ZOO_RED, label='Zooplankton'),
                       Patch(color=ENV_FILL, label='Environment')],
              loc='lower left', bbox_to_anchor=(0.0, 1.01), ncol=2,
              fontsize=6, handlelength=1.1, columnspacing=1.2)
    ax.set_title('a', loc='left', fontweight='bold', fontsize=11, pad=14)


# ======================= PANEL B : directional dot-heatmap ====================
S_REF = [5, 15, 30]            # legend reference sizes (% importance)
AREA_PER_PCT = 5.0             # scatter area (pts^2) per 1% importance


def draw_b(ax, cax):
    M = imp[row_order]; Dr = direc[row_order]
    ncol = len(TARGETS_ALL)
    norm = TwoSlopeNorm(vmin=-0.8, vcenter=0.0, vmax=0.8)
    cmap = plt.get_cmap(DIR_CMAP)
    for r in range(M.shape[0]):
        for c in range(ncol):
            pct = M[r, c]
            if pct < 0.3:
                continue
            ax.scatter(c, r, s=pct * AREA_PER_PCT, c=[cmap(norm(Dr[r, c]))],
                       edgecolors='#3a3a3a', linewidths=0.25, zorder=3)
    ax.set_xlim(-0.6, ncol - 0.4); ax.set_ylim(-0.6, M.shape[0] - 0.4)
    ax.invert_yaxis()
    ax.set_xticks(range(ncol))
    ax.set_xticklabels([TSHORT[t] for t in TARGETS_ALL], fontsize=5.6,
                       rotation=32, ha='right', rotation_mode='anchor')
    ax.set_yticks(range(len(row_order)))
    ylabs = ax.set_yticklabels([PRETTY[feats[i]] for i in row_order], fontsize=5.8)
    for k, i in enumerate(row_order):
        ylabs[k].set_color(ZOO_RED if is_zoo[i] else '#272727')
    sep = len(env_idx) - 0.5
    ax.axhline(sep, color='#bdbdbd', lw=0.8, ls=(0, (3, 2)))
    ax.text(-3.6, (len(env_idx) - 1) / 2, 'Environment', rotation=90,
            va='center', ha='center', fontsize=5.8, color='#767676')
    ax.text(-3.6, len(env_idx) + (len(zoo_idx) - 1) / 2, 'Zooplankton',
            rotation=90, va='center', ha='center', fontsize=5.8, color=ZOO_RED)
    ax.tick_params(length=0)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_visible(False)
    cb = plt.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label('Direction (− lowers / + raises)', fontsize=5.2, labelpad=2)
    cb.set_ticks([-0.8, 0, 0.8]); cb.set_ticklabels(['−', '0', '+'])
    cb.ax.tick_params(labelsize=6)
    handles = [Line2D([0], [0], marker='o', color='none',
                      markerfacecolor='#9a9a9a', markeredgecolor='#3a3a3a',
                      markeredgewidth=0.25, markersize=np.sqrt(s * AREA_PER_PCT),
                      label=f'{s}%') for s in S_REF]
    ax.legend(handles=handles, title='% importance', loc='center left',
              bbox_to_anchor=(1.62, 0.5), fontsize=5.4, title_fontsize=5.6,
              labelspacing=1.9, handletextpad=0.9, borderpad=0.8)
    ax.set_title('b', loc='left', fontweight='bold', fontsize=11, pad=8)


# ======================= beeswarm helper ======================================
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
    if cax is not None:
        cb = plt.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap='coolwarm'),
                          cax=cax)
        cb.set_label('Feature value', fontsize=5.8)
        cb.set_ticks([0, 1]); cb.set_ticklabels(['Low', 'High'])
        cb.ax.tick_params(labelsize=5.5)
    if title:
        ax.set_title(title, fontsize=6.6, fontweight='bold', pad=3)


def draw_c(ax, cax):
    draw_beeswarm(ax, cax, 'density', 'SHAP value  (impact on ln total density)')
    ax.set_title('c', loc='left', fontweight='bold', fontsize=11, pad=8)
    ax.text(0.5, 1.02, 'Total density (regression)', transform=ax.transAxes,
            ha='center', va='bottom', fontsize=6.4, fontweight='bold')


def draw_d(ax, cax):
    draw_beeswarm(ax, cax, 'Chl', 'SHAP value  (impact on ln Chl-a)')
    ax.set_title('d', loc='left', fontweight='bold', fontsize=11, pad=8)
    ax.text(0.5, 1.02, 'Chl-a concentration (regression)',
            transform=ax.transAxes, ha='center', va='bottom', fontsize=6.4,
            fontweight='bold')


# ======================= combined a-d (e/f added by the user in R) ===========
fig = plt.figure(figsize=(7.5, 7.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.18],
                      height_ratios=[1.18, 0.95], wspace=0.7, hspace=0.6)
draw_a(fig.add_subplot(gs[0, 0]))
axB = fig.add_subplot(gs[0, 1])
caxB = make_axes_locatable(axB).append_axes('right', size='3.5%', pad=0.5)
draw_b(axB, caxB)
axC = fig.add_subplot(gs[1, 0])
caxC = make_axes_locatable(axC).append_axes('right', size='3.5%', pad=0.06)
draw_c(axC, caxC)
axD = fig.add_subplot(gs[1, 1])
caxD = make_axes_locatable(axD).append_axes('right', size='3.5%', pad=0.06)
draw_d(axD, caxD)
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(os.path.join(FIGDIR, f'Fig5_shap_abcd.{ext}'),
                bbox_inches='tight', dpi=600 if ext == 'png' else None)
plt.close(fig)
print('Fig5_shap_abcd written (e/f = vivid networks, drawn in R from '
      'results/vivid_export/)')
