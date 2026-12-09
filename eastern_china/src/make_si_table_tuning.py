# -*- coding: utf-8 -*-
"""SI table: hyperparameter search ranges (the 'mid' grid actually used in all
Phase C / ablation / permutation / final-SHAP runs; config.py is the single
source of truth). One row per (task, algorithm, hyperparameter) with the full
list of searched values and the grid size per algorithm. Per-fold selected
values are NOT reported (user decision 2026-11-23); the search ranges are.

Outputs results/tableS_tuning_grids.csv and a caption draft
results/tableS_tuning_grids_caption.txt.
"""
import os
import numpy as np
import pandas as pd
import config as C

RES = C.RESULTS_DIR

GRIDS = [
    ('Regression', 'XGBoost',            C.XGB_REG_GRID['mid']),
    ('Regression', 'Random forest',      C.RF_REG_GRID['mid']),
    ('Regression', 'SVR',                C.SVR_GRID['mid']),
    ('Regression', 'Elastic net',        C.ENET_GRID['mid']),
    ('Classification', 'XGBoost',        C.XGB_CLF_GRID['mid']),
    ('Classification', 'Random forest',  C.RF_CLF_GRID['mid']),
    ('Classification', 'SVC',            C.SVC_GRID['mid']),
    ('Classification', 'Logistic regression (elastic net)', C.LOGREG_GRID['mid']),
]

rows = []
for task, algo, grid in GRIDS:
    n_comb = int(np.prod([len(v) for v in grid.values()]))
    for param, values in grid.items():
        rows.append({
            'task': task,
            'algorithm': algo,
            'hyperparameter': param.replace('model__', ''),
            'searched_values': ', '.join(str(v) for v in values),
            'n_values': len(values),
            'grid_size': n_comb,
        })
out = pd.DataFrame(rows)
out.to_csv(os.path.join(RES, 'tableS_tuning_grids.csv'), index=False,
           encoding='utf-8-sig')
print(out.to_string(index=False))

caption = (
    "Table S_tuning. Hyperparameter search ranges used for all nested "
    "cross-validation analyses (China dataset). Within every outer training "
    "fold, hyperparameters were selected by an exhaustive grid search over "
    "the ranges listed here (GridSearchCV; inner 5-fold CV with a fixed "
    f"random seed of {C.INNER_SEED}: shuffled KFold for regression, "
    "stratified KFold for classification; scoring = R2 for regression and "
    "ROC-AUC for classification). The tuned model was then refit on the full "
    "outer training fold and evaluated once on the held-out outer fold, so "
    "tuning and evaluation never share data. The same grid was used for "
    "every target, feature set, validation scheme and repetition, and for "
    "the ablation, permutation and final SHAP models. Hyperparameters not "
    "listed were kept at library defaults, except: XGBoost n_jobs = 1, "
    "random_state = 34, classification eval_metric = logloss and "
    "scale_pos_weight = (negatives/positives of the training fold); random "
    "forest random_state = 34 (class_weight = 'balanced' for "
    "classification); elastic net max_iter = 10000; logistic regression "
    "solver = 'saga', max_iter = 5000, class_weight = 'balanced'; SVC "
    "probability = True, class_weight = 'balanced'. SVR/SVC, elastic net "
    "and logistic regression inputs were standardized inside the CV "
    "pipeline (zero mean, unit variance, fit on the training fold only)."
)
with open(os.path.join(RES, 'tableS_tuning_grids_caption.txt'), 'w',
          encoding='utf-8') as f:
    f.write(caption + '\n')
print('\ntableS_tuning_grids.csv + caption written')
