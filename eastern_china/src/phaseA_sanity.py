# -*- coding: utf-8 -*-
"""Phase A sanity check: replicate the SUBMISSION pipeline exactly on the frozen
data and compare against Table S2 / S4 as published.

Purpose: prove that (frozen data + new environment) reproduces the submitted
numbers, so that any later change comes from the evaluation redesign, not from
data drift. Expect small deviations from the xgboost 1.x -> 3.4 upgrade.

Old protocol being replicated (from szx/submission_code/model_utils.py):
  regression: y per-target log/log1p/none; train_test_split(0.2, seed 34, NO
  stratify); GridSearchCV(KFold(5, shuffle, 34), scoring=r2, FAST grid);
  CV R2 = mean of 5 folds (best_score_); test R2/RMSE on the 20% split (log scale).
  classification: stratify=y; StratifiedKFold(5, shuffle, 34); scoring=roc_auc;
  OOF AUC via cross_val_predict of the tuned model on the FULL data.
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import (GridSearchCV, KFold, StratifiedKFold,
                                     train_test_split, cross_val_predict)
from sklearn.metrics import (r2_score, mean_squared_error, roc_auc_score, f1_score,
                             balanced_accuracy_score)
import config as C
import data as D
from evaluate import get_estimator, wrap

OUT = os.path.join(C.RESULTS_DIR, 'phaseA_sanity.csv')
os.makedirs(C.RESULTS_DIR, exist_ok=True)

# ---- published Table S2 values: (target, algo) -> (env_cv, env_test, comb_cv, comb_test)
REF = {
 ('density', 'XGB'): (0.344, 0.462, 0.475, 0.592), ('density', 'RF'): (0.315, 0.430, 0.410, 0.520),
 ('density', 'SVR'): (0.294, 0.336, 0.276, 0.256), ('density', 'ElasticNet'): (0.256, 0.324, 0.239, 0.329),
 ('Chl', 'XGB'): (0.456, 0.278, 0.499, 0.563), ('Chl', 'RF'): (0.364, 0.283, 0.502, 0.599),
 ('Chl', 'SVR'): (0.252, 0.146, 0.282, 0.250), ('Chl', 'ElasticNet'): (0.187, 0.261, 0.183, 0.235),
 ('Cryptista', 'XGB'): (0.388, 0.343, 0.517, 0.573), ('Cryptista', 'RF'): (0.333, 0.344, 0.399, 0.503),
 ('Cryptista', 'SVR'): (0.171, 0.140, 0.213, 0.338), ('Cryptista', 'ElasticNet'): (0.119, 0.161, 0.076, 0.118),
 ('Chlorophyta', 'XGB'): (0.461, 0.524, 0.495, 0.541), ('Chlorophyta', 'RF'): (0.409, 0.515, 0.454, 0.530),
 ('Chlorophyta', 'SVR'): (0.310, 0.430, 0.271, 0.305), ('Chlorophyta', 'ElasticNet'): (0.302, 0.412, 0.298, 0.412),
 ('Bacillariophyta', 'XGB'): (0.337, 0.301, 0.368, 0.399), ('Bacillariophyta', 'RF'): (0.286, 0.292, 0.344, 0.366),
 ('Bacillariophyta', 'SVR'): (0.198, 0.147, 0.172, 0.108), ('Bacillariophyta', 'ElasticNet'): (0.126, 0.229, 0.110, 0.229),
 ('Cyanobacteriota', 'XGB'): (0.363, 0.284, 0.408, 0.314), ('Cyanobacteriota', 'RF'): (0.350, 0.289, 0.367, 0.294),
 ('Cyanobacteriota', 'SVR'): (0.386, 0.181, 0.364, 0.041), ('Cyanobacteriota', 'ElasticNet'): (0.275, 0.213, 0.274, 0.205),
 ('S', 'XGB'): (0.483, 0.506, 0.481, 0.482), ('S', 'RF'): (0.570, 0.511, 0.563, 0.515),
 ('S', 'SVR'): (0.388, 0.367, 0.330, 0.388), ('S', 'ElasticNet'): (0.299, 0.320, 0.194, 0.318),
}
# Table S4 (XGB row): env CV AUC .861 OOF .878 test AUC .838 F1 .429 BalAcc .651
#                     comb CV AUC .910 OOF .921 test AUC .927 F1 .750 BalAcc .851
REF_CLF = {
 'XGB': (0.861, 0.878, 0.838, 0.429, 0.651, 0.910, 0.921, 0.927, 0.750, 0.851),
 'RF': (0.797, 0.823, 0.808, 0.182, 0.538, 0.892, 0.888, 0.835, 0.615, 0.738),
 'SVR': (0.777, 0.804, 0.820, 0.000, 0.500, 0.789, 0.822, 0.921, 0.364, 0.613),
 'ElasticNet': (0.797, 0.821, 0.829, 0.571, 0.790, 0.805, 0.823, 0.842, 0.583, 0.828),
}

OLD_SETS = {'Env': C.FEATURE_SETS['Env'], 'Comb': C.FEATURE_SETS['Comb6']}
KF = KFold(5, shuffle=True, random_state=C.SEED)

df = D.load_master()
rows = []
for tname in C.MAIN_REG_TARGETS:
    col, tf = C.REG_TARGETS[tname]
    y = D.transform_y(df[col].values, tf)
    for sname, cols in OLD_SETS.items():
        X = df[cols].values.astype(float)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=C.SEED)
        for algo in C.ALGOS:
            est, grid, scale = get_estimator(algo, 'reg', 'fast')
            gs = GridSearchCV(wrap(est, scale), grid, cv=KF, scoring='r2', n_jobs=-1)
            gs.fit(Xtr, ytr)
            pred = gs.predict(Xte)
            rows.append({'target': tname, 'set': sname, 'algo': algo,
                         'cv_r2': round(gs.best_score_, 3),
                         'test_r2': round(r2_score(yte, pred), 3),
                         'test_rmse': round(float(np.sqrt(mean_squared_error(yte, pred))), 3)})
    print('done', tname, flush=True)

res = pd.DataFrame(rows)
piv = res.pivot_table(index=['target', 'algo'], columns='set', values=['cv_r2', 'test_r2'])
cmp_rows = []
for (t, a), r in piv.iterrows():
    key = ('density' if t == 'density' else t, a)
    if key in REF:
        e_cv, e_te, c_cv, c_te = REF[key]
        cmp_rows.append({'target': t, 'algo': a,
                         'env_cv_new': r[('cv_r2', 'Env')], 'env_cv_ref': e_cv,
                         'env_test_new': r[('test_r2', 'Env')], 'env_test_ref': e_te,
                         'comb_cv_new': r[('cv_r2', 'Comb')], 'comb_cv_ref': c_cv,
                         'comb_test_new': r[('test_r2', 'Comb')], 'comb_test_ref': c_te})
cmp = pd.DataFrame(cmp_rows)
for p in ['env_cv', 'env_test', 'comb_cv', 'comb_test']:
    cmp[f'{p}_diff'] = (cmp[f'{p}_new'] - cmp[f'{p}_ref']).round(3)

# -------------------------------------------------- classification
y = df['eutrophic'].values
skf = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
clf_rows = []
for sname, cols in OLD_SETS.items():
    X = df[cols].values.astype(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=C.SEED, stratify=y)
    spw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    for algo in C.ALGOS:
        est, grid, scale = get_estimator(algo, 'clf', 'fast',
                                         scale_pos_weight=spw if algo == 'XGB' else 1.0)
        gs = GridSearchCV(wrap(est, scale), grid, cv=skf, scoring='roc_auc', n_jobs=-1)
        gs.fit(Xtr, ytr)
        proba = gs.predict_proba(Xte)[:, 1]
        pred = (proba >= 0.5).astype(int)
        oof = cross_val_predict(gs.best_estimator_, X, y, cv=skf,
                                method='predict_proba', n_jobs=-1)[:, 1]
        clf_rows.append({'set': sname, 'algo': algo,
                         'cv_auc': round(gs.best_score_, 3),
                         'oof_auc': round(roc_auc_score(y, oof), 3),
                         'test_auc': round(roc_auc_score(yte, proba), 3),
                         'test_f1': round(f1_score(yte, pred), 3),
                         'test_balacc': round(balanced_accuracy_score(yte, pred), 3)})
clf = pd.DataFrame(clf_rows)
print('\n=== classification (new) vs Table S4 (ref) ===')
for algo in C.ALGOS:
    e = clf[(clf.set == 'Env') & (clf.algo == algo)].iloc[0]
    c = clf[(clf.set == 'Comb') & (clf.algo == algo)].iloc[0]
    ref = REF_CLF[algo]
    print(f'{algo:>10}: Env  cvAUC {e.cv_auc:.3f}/{ref[0]:.3f} oof {e.oof_auc:.3f}/{ref[1]:.3f} '
          f'testAUC {e.test_auc:.3f}/{ref[2]:.3f} F1 {e.test_f1:.3f}/{ref[3]:.3f} balacc {e.test_balacc:.3f}/{ref[4]:.3f}')
    print(f'{"":>10}  Comb cvAUC {c.cv_auc:.3f}/{ref[5]:.3f} oof {c.oof_auc:.3f}/{ref[6]:.3f} '
          f'testAUC {c.test_auc:.3f}/{ref[7]:.3f} F1 {c.test_f1:.3f}/{ref[8]:.3f} balacc {c.test_balacc:.3f}/{ref[9]:.3f}')

cmp.to_csv(OUT, index=False, encoding='utf-8-sig')
clf.to_csv(OUT.replace('.csv', '_clf.csv'), index=False, encoding='utf-8-sig')
pd.set_option('display.width', 250)
print('\n=== regression comparison (new vs ref) ===')
print(cmp.to_string(index=False))
md = cmp[[c for c in cmp.columns if c.endswith('_diff')]].abs()
print('\nmax |diff| per column:'); print(md.max().to_string())
print('mean |diff|:', round(float(md.values.mean()), 4))
print('\nsaved ->', OUT)
