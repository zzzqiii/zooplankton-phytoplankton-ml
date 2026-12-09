# -*- coding: utf-8 -*-
"""New main-text Figure 4: fold-internal ablation (Results 3). Final layout
(user decision 2026-11-24): 2 x 5 grid --
  row 1: (a) top-1 selection-frequency stacked bars (all 8 targets,
         HORIZONTAL, spanning two panel slots) + first 3 target panels
  row 2: remaining 5 target panels.
Each target panel is the three-bar comparison Env / Env + fold-selected top-1
order / Comb5: Env blue #99b7d6 and Comb5 red #bd675c tie to Fig 3; the middle
bar wears the colour of the order selected most often for that target (panel a
palette). The % of the full Comb5 gain recovered by the single order is
annotated; S (negative control, permutation p = 0.188) gets 'n.s.' instead.

Main figure is the site scheme only (alternative schemes are discussed in the
text; no SI ablation figures -- user decision 2026-11-23).

Data: phaseC_ablation_reg/clf.csv. Site repeats are fold-aligned with Phase C
(verified bit-for-bit), so Env and Comb5 bars equal Fig 3 exactly.
"""
import os, json
import numpy as np
import pandas as pd
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import config as C

FIGDIR = os.path.join(C.ROOT, 'figures')
RES = C.RESULTS_DIR
plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 8,
    'axes.edgecolor': '#0b0b0b', 'axes.linewidth': 0.8,
    'axes.labelcolor': '#0b0b0b', 'text.color': '#0b0b0b',
    'xtick.color': '#0b0b0b', 'ytick.color': '#0b0b0b',
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.titlesize': 8.5, 'axes.labelsize': 8,
    'legend.fontsize': 7, 'pdf.fonttype': 42,
})
INK, GRID = '#0b0b0b', '#e1e0d9'
ENV_BLUE, COMB_RED = '#99b7d6', '#bd675c'
ZOO_COLOR = {'Zoo_Ploima': '#2a78d6', 'Zoo_Anomopoda': '#eb6834',
             'Zoo_Cyclopoida': '#2e9aa6', 'Zoo_Calanoida': '#64ab62',
             'Zoo_Ctenopoda': '#8e5fa8'}
ZOO_LABEL = {z: z.replace('Zoo_', '') for z in ZOO_COLOR}
CONFIGS = ['Env', 'EnvTop1', 'Comb5']
CFG_LBL = {'Env': 'Env', 'EnvTop1': '+ top-1', 'Comb5': '+ all 5'}
# Fig3a order (11-23 decision): density first, exceedance last
TARGET_ORDER = ['density', 'Chl', 'Cryptista', 'Chlorophyta',
                'Bacillariophyta', 'Cyanobacteriota', 'S', 'eutrophic']
TARGET_LABEL = {'density': 'Total density', 'Chl': 'Chl-a',
                'Cryptista': 'Cryptista', 'Chlorophyta': 'Chlorophyta',
                'Bacillariophyta': 'Bacillariophyta',
                'Cyanobacteriota': 'Cyanobacteriota', 'S': 'Richness (S)',
                'eutrophic': 'Chl-a exceedance'}

ar = pd.read_csv(os.path.join(RES, 'phaseC_ablation_reg.csv'))
ac = pd.read_csv(os.path.join(RES, 'phaseC_ablation_clf.csv'))
for d in (ar, ac):
    d.query("scheme == 'site'", inplace=True)

have = [t for t in TARGET_ORDER if t in set(ar.target).union(set(ac.target))]
print('targets available:', have)


def freq(target):
    d = ac if target == 'eutrophic' else ar
    g = d[(d.target == target) & (d.config == 'EnvTop1')]
    cnt = Counter()
    for s in g['selected_top1'].dropna():
        if s:
            for x in json.loads(s):
                cnt[x] += 1
    return cnt


def dominant(target):
    cnt = freq(target)
    return cnt.most_common(1)[0][0] if cnt else 'Zoo_Ploima'


_totals = {sum(freq(t).values()) for t in have}
FOLDS_TXT = (str(_totals.pop()) if len(_totals) == 1
             else f'{min(_totals)}-{max(_totals)}')


def ladder(target):
    d, met = (ac, 'auc') if target == 'eutrophic' else (ar, 'oof_r2')
    out = {}
    for cfg in CONFIGS:
        v = d[(d.target == target) & (d.config == cfg)][met].astype(float)
        out[cfg] = (v.mean(), v.quantile(.025), v.quantile(.975))
    return out


def draw_freq(ax, targets):
    """Horizontal stacked top-1 selection-frequency bars (double slot)."""
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(axis='x', color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for i, t in enumerate(targets):
        cnt = freq(t)
        tot = sum(cnt.values())
        left = 0.0
        for z in ZOO_COLOR:
            share = 100 * cnt.get(z, 0) / tot if tot else 0
            if share == 0:
                continue
            ax.barh(i, share, left=left, height=0.68, color=ZOO_COLOR[z],
                    zorder=3, edgecolor='#ffffff', lw=0.5)
            left += share
    ax.set_yticks(range(len(targets)))
    ax.set_yticklabels([TARGET_LABEL[t] for t in targets], fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(f'Top-1 selection across {FOLDS_TXT} folds (%)',
                  fontsize=6.4)
    ax.tick_params(axis='x', labelsize=6.2)


def draw_ladder(ax, t):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    lad = ladder(t)
    dom = dominant(t)
    colors = {'Env': ENV_BLUE, 'EnvTop1': ZOO_COLOR[dom], 'Comb5': COMB_RED}
    for j, cfg in enumerate(CONFIGS):
        m, lo, hi = lad[cfg]
        ax.bar(j, m, width=0.62, color=colors[cfg], zorder=3,
               edgecolor='#ffffff', lw=0.5)
        ax.plot([j, j], [lo, hi], color=INK, lw=0.9, zorder=4)
    gain_full = lad['Comb5'][0] - lad['Env'][0]
    # S = negative control: its Comb5 gain is not significant (permutation
    # p = 0.188), so a recovery % would be misleading -- annotate n.s.
    if gain_full > 0.005 and t != 'S':
        rec = 100 * (lad['EnvTop1'][0] - lad['Env'][0]) / gain_full
        ax.text(1, max(lad['EnvTop1'][2], lad['EnvTop1'][0]),
                f'\n{rec:.0f}%', ha='center', va='bottom', fontsize=6.0,
                color=INK)
    else:
        ax.text(1, max(lad['EnvTop1'][2], lad['EnvTop1'][0]), '\nn.s.',
                ha='center', va='bottom', fontsize=6.0, color='#52514e')
    vals = [v for cfg in CONFIGS for v in lad[cfg]]
    lo_, hi_ = min(vals), max(vals)
    pad = 0.18 * (hi_ - lo_ + 1e-9)
    ax.set_ylim(max(0, lo_ - pad), hi_ + 1.9 * pad)
    ax.set_xticks(range(3))
    ax.set_xticklabels([CFG_LBL[c] for c in CONFIGS], fontsize=6.0)
    met_lab = 'AUC' if t == 'eutrophic' else r'$R^2_{\mathrm{OOF}}$'
    ax.set_title(f'{TARGET_LABEL[t]}\n({met_lab})', fontsize=7.0, pad=2)
    ax.tick_params(axis='y', labelsize=6.2)


fig = plt.figure(figsize=(7.1, 4.7))
gs = fig.add_gridspec(2, 5, left=0.125, right=0.98, top=0.835, bottom=0.095,
                      hspace=0.62, wspace=0.58)
letters = 'abcdefghi'

ax_a = fig.add_subplot(gs[0, 0:2])
draw_freq(ax_a, have)
ax_a.text(-0.30, 1.08, 'a', transform=ax_a.transAxes, fontsize=11,
          fontweight='bold')
panel_axes = ([fig.add_subplot(gs[0, 2 + k]) for k in range(3)]
              + [fig.add_subplot(gs[1, k]) for k in range(5)])
for k, t in enumerate(have):
    ax = panel_axes[k]
    draw_ladder(ax, t)
    ax.text(-0.42, 1.08, letters[1 + k], transform=ax.transAxes,
            fontsize=11, fontweight='bold')

fig.legend(handles=[Line2D([], [], color=c, marker='s', ms=6, lw=0,
                           label=ZOO_LABEL[z]) for z, c in ZOO_COLOR.items()],
           ncol=5, loc='upper center', bbox_to_anchor=(0.5, 0.975),
           frameon=False, handletextpad=0.3, columnspacing=1.1, fontsize=7)

for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(FIGDIR, f'Fig4_ablation.{ext}'), dpi=600,
                facecolor='white')
plt.close(fig)
print(f'Fig4_ablation written ({len(have)} targets)')
