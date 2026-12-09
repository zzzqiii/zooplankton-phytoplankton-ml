# -*- coding: utf-8 -*-
"""SI figure: pairwise SHAP interaction attribution for the 6 targets not in
main Fig 5 (density + Chl are the main pair). Replaces the submitted SI
'Interaction networks for major phytoplankton phyla' -- the visual variant
(heat | network) should match whatever is chosen for main Fig 5 e/f.

Usage:
  python make_figS_interactions.py [heat|network|both]     (default both)

Requires interaction matrices for all 8 targets in final_shap_values.npz
(extended run_final_shap.py, deepchem environment). Targets whose matrix is
missing are skipped with a warning, so a partial figure can be previewed.

Output: figures/FigS_interactions_heat / FigS_interactions_network.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import LinearSegmentedColormap, Normalize
import config as C

FIGDIR = os.path.join(C.ROOT, 'figures')
RES = C.RESULTS_DIR
plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 8,
    'axes.edgecolor': '#0b0b0b', 'axes.linewidth': 0.8,
    'axes.labelcolor': '#0b0b0b', 'text.color': '#0b0b0b',
    'xtick.color': '#0b0b0b', 'ytick.color': '#0b0b0b',
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'axes.titlesize': 8, 'axes.labelsize': 7.5, 'pdf.fonttype': 42,
})
RED_ZOO, INK, ORANGE = '#b5342f', '#0b0b0b', '#eb6834'
CMAP_INT = LinearSegmentedColormap.from_list('int', ['#fcfcfb', '#b5342f'])
CMAP_VINT = LinearSegmentedColormap.from_list('vint', ['#edecf7', '#4a3f96'])
CMAP_VIMP = LinearSegmentedColormap.from_list('vimp', ['#eef6ec', '#1e5b2e'])

ZOO = C.ZOO5
ZOO_LBL = {z: z.replace('Zoo_', '') for z in ZOO}
FEAT_LBL = {'TN': 'TN', 'TP': 'TP', 'TN/TP': 'TN:TP', 'DO': 'DO', 'pH': 'pH',
            'Turbidity': 'Turbidity', 'WaterTemp': 'Water temp.',
            'Latitude': 'Latitude', 'Longitude': 'Longitude',
            'Season_code': 'Season', **ZOO_LBL}
TARGET_LABEL = {'eutrophic': 'Chl-a exceedance', 'Chlorophyta': 'Chlorophyta',
                'Cryptista': 'Cryptista', 'Bacillariophyta': 'Bacillariophyta',
                'Cyanobacteriota': 'Cyanobacteriota', 'S': 'Species richness'}
SI_TARGETS = ['eutrophic', 'Chlorophyta', 'Cryptista', 'Bacillariophyta',
              'Cyanobacteriota', 'S']

variant = sys.argv[1] if len(sys.argv) > 1 else 'both'
npz = np.load(os.path.join(RES, 'final_shap_values.npz'), allow_pickle=True)
FEATS = list(npz['features'])
ENVF = C.ENV_FEATURES

have = [t for t in SI_TARGETS if f'{t}_interaction' in npz.files]
missing = [t for t in SI_TARGETS if t not in have]
if missing:
    print(f'WARNING: no interaction matrix for {missing} -- rerun the '
          'extended run_final_shap.py (deepchem). Drawing available targets only.')
if not have:
    raise SystemExit('nothing to draw')


def draw_heat(ax, fig, tname):
    M = npz[f'{tname}_interaction']
    sub = np.array([[M[FEATS.index(e), FEATS.index(z)] for z in ZOO]
                    for e in ENVF])
    im = ax.imshow(sub, aspect='auto', cmap=CMAP_INT, interpolation='nearest')
    ax.set_xticks(range(len(ZOO)))
    ax.set_xticklabels([ZOO_LBL[z] for z in ZOO], rotation=35, ha='right',
                       rotation_mode='anchor', fontsize=6.2, color=RED_ZOO)
    ax.set_yticks(range(len(ENVF)))
    ax.set_yticklabels([FEAT_LBL[e] for e in ENVF], fontsize=6.2)
    ei, zi = np.unravel_index(np.argmax(sub), sub.shape)
    ax.add_patch(plt.Rectangle((zi - 0.5, ei - 0.5), 1, 1, fill=False,
                               edgecolor=ORANGE, lw=1.5, zorder=4))
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.ax.tick_params(labelsize=5.2)
    cb.outline.set_visible(False)
    ax.set_title(TARGET_LABEL[tname], fontsize=7.6, pad=4)
    print(f'{tname}: strongest env x zoo = {FEAT_LBL[ENVF[ei]]} x '
          f'{ZOO_LBL[ZOO[zi]]} ({sub[ei, zi]:.4f})')


def draw_network(ax, tname):
    M = npz[f'{tname}_interaction']
    vimp = np.abs(npz[f'{tname}_shap']).mean(0)
    p = len(FEATS)
    th = np.pi / 2 - 2 * np.pi * np.arange(p) / p
    xy = np.c_[np.cos(th), np.sin(th)]
    iu, ju = np.triu_indices(p, k=1)
    vint = M[iu, ju]
    vmax_i = vint.max()
    for k in np.argsort(vint):
        i, j, v = iu[k], ju[k], vint[k]
        r = v / vmax_i
        ax.plot(*zip(xy[i], xy[j]), color=CMAP_VINT(r), lw=0.4 + 3.4 * r,
                solid_capstyle='round', zorder=2)
    sizes = 35 + 300 * vimp / vimp.max()
    ax.scatter(xy[:, 0], xy[:, 1], s=sizes,
               c=[CMAP_VIMP(v / vimp.max()) for v in vimp],
               edgecolors='#2f2e2b', linewidths=0.5, zorder=4)
    for i, f in enumerate(FEATS):
        cx, sy = xy[i]
        ha = 'left' if cx > 0.12 else ('right' if cx < -0.12 else 'center')
        va = 'bottom' if sy > 0.12 else ('top' if sy < -0.12 else 'center')
        ax.text(cx * 1.14, sy * 1.14, FEAT_LBL.get(f, f), ha=ha, va=va,
                fontsize=5.6, color=RED_ZOO if f in ZOO else INK, zorder=5)
    ax.set_xlim(-1.65, 1.65)
    ax.set_ylim(-1.58, 1.40)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(TARGET_LABEL[tname], fontsize=7.6, pad=2)
    for x0, cmap, vmax, lab in ((0.06, CMAP_VINT, vmax_i, 'Vint'),
                                (0.58, CMAP_VIMP, vimp.max(), 'Vimp')):
        cax = ax.inset_axes([x0, -0.065, 0.36, 0.04])
        cb = plt.colorbar(cm.ScalarMappable(norm=Normalize(0, vmax), cmap=cmap),
                          cax=cax, orientation='horizontal')
        cb.set_ticks([0, vmax])
        cb.ax.set_xticklabels(['0', f'{vmax:.2f}'], fontsize=5.0)
        cb.outline.set_linewidth(0.5)
        cax.set_title(lab, fontsize=5.6, pad=1.2)


for ev in (['heat', 'network'] if variant == 'both' else [variant]):
    fig, axes = plt.subplots(3, 2, figsize=(7.1, 9.2 if ev == 'network' else 8.8))
    fig.subplots_adjust(left=0.13, right=0.94, top=0.965, bottom=0.05,
                        hspace=0.52 if ev == 'network' else 0.46, wspace=0.45)
    letters = 'abcdef'
    for k, ax in enumerate(axes.ravel()):
        if k >= len(have):
            ax.axis('off')
            continue
        t = have[k]
        if ev == 'heat':
            draw_heat(ax, fig, t)
        else:
            draw_network(ax, t)
        ax.text(-0.30, 1.06, letters[k], transform=ax.transAxes, fontsize=11,
                fontweight='bold')
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIGDIR, f'FigS_interactions_{ev}.{ext}'),
                    dpi=600, facecolor='white')
    plt.close(fig)
    print(f'FigS_interactions_{ev} written ({len(have)}/6 targets)')
