# -*- coding: utf-8 -*-
"""SI table: hyperparameters selected for the full-data descriptive SHAP
models (Fig 5 / SI beeswarms / interaction figures). One tuned XGBoost per
target: GridSearchCV over the same 'mid' grid as the nested CV (5-fold,
seed 34, scoring r2 / roc_auc) on the full Comb5 dataset.

Directly relevant to R3-5e ("max depth of 2 restricts the models to pairwise
interactions"): the selected max_depth per target is reported here -- under
the new data-driven tuning only 2 of 8 targets select depth 2; the rest
select 3-4.

Reads best_params recorded in results/final_shap_importance.csv (deepchem
run); reformatting only, no numbers are produced locally.

Output: results/tableS_shap_params.csv + tableS_shap_params_caption.txt
"""
import os, ast
import pandas as pd
import config as C

RES = C.RESULTS_DIR
imp = pd.read_csv(os.path.join(RES, 'final_shap_importance.csv'))
bp = imp.groupby('target')['best_params'].first().map(ast.literal_eval)

ORDER = ['density', 'Chl', 'Cryptista', 'Chlorophyta', 'Bacillariophyta',
         'Cyanobacteriota', 'S', 'eutrophic']
LABEL = {'density': 'Total density', 'Chl': 'Chl-a', 'Cryptista': 'Cryptista',
         'Chlorophyta': 'Chlorophyta', 'Bacillariophyta': 'Bacillariophyta',
         'Cyanobacteriota': 'Cyanobacteriota', 'S': 'Species richness',
         'eutrophic': 'Chl-a exceedance'}
PCOLS = ['n_estimators', 'learning_rate', 'max_depth', 'min_child_weight',
         'subsample', 'colsample_bytree', 'reg_alpha', 'reg_lambda']

rows = []
for t in ORDER:
    if t not in bp.index:
        continue
    d = bp[t]
    rows.append({'Target': LABEL[t],
                 'Task': 'classification' if t == 'eutrophic' else 'regression',
                 **{p: d.get(p) for p in PCOLS}})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, 'tableS_shap_params.csv'), index=False,
          encoding='utf-8-sig')
print(df.to_string(index=False))

caption = (
    'Table S_shap_params. Hyperparameters of the descriptive full-data '
    'XGBoost models used for the SHAP attribution and interaction analyses '
    '(Fig. 5 and Figs. S_beeswarms / S_interactions). For each target, one '
    'XGBoost model was tuned on the complete data set (n = 243, Comb5 '
    'feature set) by grid search over the same search ranges as the nested '
    'cross-validation (Table S_tuning; 5-fold inner CV, random seed 34, '
    'scoring R2 for regression and ROC-AUC for classification) and refitted '
    'with the selected configuration. These models serve descriptive '
    'attribution only; predictive performance is evaluated exclusively with '
    'the nested out-of-fold protocol (Sections 2.3-2.4). Note that the '
    'selected maximum tree depth is 3-4 for six of the eight targets and 2 '
    'for the remaining two, so the fitted models are not restricted to '
    'depth-2 (pairwise-only) structures by design; pairwise SHAP interaction '
    'values are nevertheless reported as descriptive, hypothesis-generating '
    'summaries.'
)
with open(os.path.join(RES, 'tableS_shap_params_caption.txt'), 'w',
          encoding='utf-8') as f:
    f.write(caption + '\n')
print('\ntableS_shap_params.csv + caption written')
