# -*- coding: utf-8 -*-
"""SI figure: blocked-validation ABSOLUTE performance (old main Fig 4a, moved
to the SI when Figure 4 became ablation-only). Leave-one-campaign-out and
leave-one-region-out, Env -> Comb5 arrows, XGBoost + RF, for Chl / total
density / exceedance. Complements FigS_gain_schemes (which shows the paired
gains for all targets x 4 algorithms under the same schemes)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import config as C

FIGDIR = os.path.join(C.ROOT, 'figures')
RES = C.RESULTS_DIR
plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 8,
    'axes.edgecolor': '#c3c2b7', 'axes.linewidth': 0.8,
    'axes.labelcolor': '#0b0b0b', 'text.color': '#0b0b0b',
    'xtick.color': '#52514e', 'ytick.color': '#52514e',
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'axes.titlesize': 8.5, 'axes.labelsize': 8,
    'legend.fontsize': 7.5, 'pdf.fonttype': 42,
})
BLUE, GRAY, GRID = '#2a78d6', '#898781', '#e1e0d9'
TARGET_LABEL = {'Chl': 'Chlorophyll-a', 'density': 'Total density',
                'eutrophic': 'Eutrophication risk'}

pc = pd.read_csv(os.path.join(RES, 'phaseC_reg.csv'))
cc = pd.read_csv(os.path.join(RES, 'phaseC_clf.csv'))

fig, axa = plt.subplots(figsize=(7.1, 2.9))
for s in ('top', 'right'):
    axa.spines[s].set_visible(False)
axa.grid(axis='x', color=GRID, lw=0.5, zorder=0)
axa.set_axisbelow(True)
BLK = []
for t in ('Chl', 'density'):
    for sch in ('season', 'region'):
        BLK.append((t, sch, 'oof_r2'))
for sch in ('season', 'region'):
    BLK.append(('eutrophic', sch, 'auc'))
SCH_LBL = {'season': 'leave-season-out', 'region': 'leave-region-out'}
MK = {'XGB': 'o', 'RF': 's'}
for i, (t, sch, met) in enumerate(BLK):
    y = len(BLK) - 1 - i
    for algo, dy in (('XGB', 0.15), ('RF', -0.15)):
        g = (cc if met == 'auc' else pc)
        g = g[(g.scheme == sch) & (g.algo == algo) & (g.target == t)]
        e = g[g.feature_set == 'Env'][met].iloc[0]
        c = g[g.feature_set == 'Comb5'][met].iloc[0]
        axa.annotate('', xy=(c, y + dy), xytext=(e, y + dy),
                     arrowprops=dict(arrowstyle='-|>', color=GRID if algo == 'RF'
                                     else '#c3c2b7', lw=1.0,
                                     shrinkA=3, shrinkB=3), zorder=2)
        axa.plot(e, y + dy, MK[algo], ms=4.2, color=GRAY, zorder=4)
        axa.plot(c, y + dy, MK[algo], ms=4.2, color=BLUE, zorder=4)
axa.axvline(0, color='#c3c2b7', lw=0.8, zorder=1)
axa.set_yticks(range(len(BLK)))
axa.set_yticklabels([f'{TARGET_LABEL[t]}\n{SCH_LBL[s]}' +
                     ('  (AUC)' if m == 'auc' else '')
                     for (t, s, m) in BLK][::-1], fontsize=7.2)
axa.set_ylim(-0.6, len(BLK) - 0.4)
axa.set_xlim(-0.35, 1.0)
axa.set_xlabel(r'$R^2_{\mathrm{OOF}}$ or AUC under blocked validation')
axa.legend(handles=[
    Line2D([], [], color=GRAY, marker='o', ms=4.2, lw=0, label='Env (XGBoost)'),
    Line2D([], [], color=GRAY, marker='s', ms=4.2, lw=0, label='Env (RF)'),
    Line2D([], [], color=BLUE, marker='o', ms=4.2, lw=0, label='+Zoo (XGBoost)'),
    Line2D([], [], color=BLUE, marker='s', ms=4.2, lw=0, label='+Zoo (RF)')],
    ncol=4, loc='upper left', bbox_to_anchor=(0.0, 1.16), frameon=False,
    handletextpad=0.3, columnspacing=0.9)
fig.subplots_adjust(left=0.21, right=0.985, top=0.87, bottom=0.17)
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(FIGDIR, f'FigS_blocked.{ext}'), dpi=600,
                facecolor='white')
plt.close(fig)
print('FigS_blocked written')
