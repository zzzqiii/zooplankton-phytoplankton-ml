# -*- coding: utf-8 -*-
"""Export VIVI matrices (for the R `vivid` package, viviNetwork) from the
china_rerun authoritative SHAP results -- same format as the submission's
szx/code_for_submission/export_vivi_matrices.py, so the user's original R
workflow (Rcode/vivid0616.R style) renders the genuine vivid networks:

  p x p CSV, pretty feature labels as row/col names,
  diagonal      = Vimp = mean|SHAP value|
  off-diagonal  = Vint = mean|SHAP interaction value|

Reads results/final_shap_values.npz (Comb5, tuned-on-full-data XGBoost,
deepchem environment). Exports every target whose interaction matrix is in
the npz (currently Chl / density / eutrophic; all 8 once the extended
run_final_shap.py has been rerun). No model is fitted here -- this script
only reformats authoritative numbers.

Output: results/vivid_export/vivi_matrix_<target>.csv + feature_groups.csv.
R rendering: src/vivid_fig5.R (run on the machine that has R + vivid).
"""
import os
import numpy as np
import pandas as pd
import config as C

RES = C.RESULTS_DIR
OUT = os.path.join(RES, 'vivid_export')
os.makedirs(OUT, exist_ok=True)

ZOO = C.ZOO5
FEAT_LBL = {'TN': 'TN', 'TP': 'TP', 'TN/TP': 'TN:TP', 'DO': 'DO', 'pH': 'pH',
            'Turbidity': 'Turbidity', 'WaterTemp': 'Water temp.',
            'Latitude': 'Latitude', 'Longitude': 'Longitude',
            'Season_code': 'Season', **{z: z.replace('Zoo_', '') for z in ZOO}}

npz = np.load(os.path.join(RES, 'final_shap_values.npz'), allow_pickle=True)
FEATS = list(npz['features'])
labels = [FEAT_LBL.get(f, f) for f in FEATS]
env_idx = [i for i, f in enumerate(FEATS) if f not in ZOO]
zoo_idx = [i for i, f in enumerate(FEATS) if f in ZOO]

targets = sorted(k[:-len('_interaction')] for k in npz.files
                 if k.endswith('_interaction'))
print(f'interaction matrices available: {targets}')

for t in targets:
    M = npz[f'{t}_interaction'].copy()        # off-diag = mean|SHAP interaction|
    imp = np.abs(npz[f'{t}_shap']).mean(0)    # Vimp
    for i in range(len(imp)):
        M[i, i] = imp[i]
    pd.DataFrame(M, index=labels, columns=labels).to_csv(
        os.path.join(OUT, f'vivi_matrix_{t}.csv'))
    # report strongest pairs (overall + env x zoo block)
    iu, ju = np.triu_indices(len(FEATS), k=1)
    off = npz[f'{t}_interaction'][iu, ju]
    k = int(np.argmax(off))
    sub = npz[f'{t}_interaction'][np.ix_(env_idx, zoo_idx)]
    ei, zi = np.unravel_index(np.argmax(sub), sub.shape)
    print(f'  vivi_matrix_{t}.csv  top Vimp = {labels[int(np.argmax(imp))]} '
          f'({imp.max():.3f}); strongest pair overall = '
          f'{labels[iu[k]]} x {labels[ju[k]]} ({off.max():.4f}); '
          f'strongest env x zoo = {labels[env_idx[ei]]} x '
          f'{labels[zoo_idx[zi]]} ({sub[ei, zi]:.4f})')

pd.DataFrame({'feature': labels,
              'group': ['zooplankton' if f in ZOO else 'environment'
                        for f in FEATS]}
             ).to_csv(os.path.join(OUT, 'feature_groups.csv'), index=False)
print('saved vivi matrices + feature_groups.csv ->', OUT)
