# -*- coding: utf-8 -*-
"""Evaluation engine: estimators, outer-fold construction, nested CV, metrics.

Design (per docs/分析流程方案_v1.md + 决策记录.md):
  * outer folds: 'random' (stratified by y-quartile / class) or 'site'
    (grouped by physical site; same site never spans folds), repeated with
    different seeds; plus blocked schemes 'season' (leave-one-campaign-out)
    and 'region' (leave-one-region-out).
  * inner loop: GridSearchCV (5-fold, fixed seed) inside each outer training
    fold -> honest nested CV, no tuning leakage.
  * metrics: pooled out-of-fold per repeat (one value per repeat).
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.svm import SVR, SVC
from sklearn.metrics import (r2_score, mean_squared_error, mean_absolute_error,
                             roc_auc_score, average_precision_score, f1_score,
                             balanced_accuracy_score, matthews_corrcoef)
import xgboost as xgb
import config as C
import data as D


# ---------------------------------------------------------------- estimators
def get_estimator(algo, task, grid_kind, scale_pos_weight=1.0):
    """Return (estimator, grid, needs_scaling). XGB threads=1: parallelism lives
    in GridSearchCV(n_jobs=-1) to avoid oversubscription."""
    g = grid_kind
    if task == 'reg':
        if algo == 'XGB':
            return xgb.XGBRegressor(n_jobs=1, random_state=C.SEED), C.XGB_REG_GRID[g], False
        if algo == 'RF':
            return RandomForestRegressor(random_state=C.SEED, n_jobs=1), C.RF_REG_GRID[g], False
        if algo == 'SVR':
            return SVR(), C.SVR_GRID[g], True
        if algo == 'ElasticNet':
            return ElasticNet(random_state=C.SEED, max_iter=10000), C.ENET_GRID[g], True
    else:
        if algo == 'XGB':
            return (xgb.XGBClassifier(n_jobs=1, random_state=C.SEED, eval_metric='logloss',
                                      scale_pos_weight=scale_pos_weight),
                    C.XGB_CLF_GRID[g], False)
        if algo == 'RF':
            return (RandomForestClassifier(random_state=C.SEED, class_weight='balanced', n_jobs=1),
                    C.RF_CLF_GRID[g], False)
        if algo == 'SVR':   # SVC analog (manuscript label kept for comparability)
            return SVC(probability=True, class_weight='balanced', random_state=C.SEED), C.SVC_GRID[g], True
        if algo == 'ElasticNet':   # penalized logistic analog
            return (LogisticRegression(penalty='elasticnet', solver='saga',
                                       class_weight='balanced', max_iter=5000),
                    C.LOGREG_GRID[g], True)
    raise ValueError(algo, task)


def wrap(est, needs_scaling):
    return Pipeline([('scaler', StandardScaler()), ('model', est)]) if needs_scaling else est


# ---------------------------------------------------------------- outer folds
def _grouped_reg_folds(sites, n_splits, seed):
    """Shuffled site-grouped K-fold for regression: permute the 71 sites, deal
    them round-robin into folds (site sizes 2-4 -> sample counts stay balanced)."""
    rng = np.random.default_rng(seed)
    uniq = rng.permutation(np.unique(sites))
    fold_of = {g: i % n_splits for i, g in enumerate(uniq)}
    fold_id = np.array([fold_of[s] for s in sites])
    return [(np.where(fold_id != k)[0], np.where(fold_id == k)[0]) for k in range(n_splits)]


def outer_folds(scheme, y, sites, campaigns, regions, task, seed, n_splits=C.N_SPLITS):
    n = len(y)
    zeros = np.zeros(n)
    if scheme == 'random':
        if task == 'clf':
            skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
            return list(skf.split(zeros, y))
        bins = pd.qcut(pd.Series(y).rank(method='first'), 4, labels=False).values
        skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
        return list(skf.split(zeros, bins))
    if scheme == 'site':
        if task == 'clf':
            sgkf = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
            return list(sgkf.split(zeros, y, sites))
        return _grouped_reg_folds(sites, n_splits, seed)
    if scheme == 'season':   # leave-one-campaign-out (7 folds)
        return [(np.where(campaigns != c)[0], np.where(campaigns == c)[0])
                for c in np.unique(campaigns)]
    if scheme == 'region':   # leave-one-region-out (2 folds)
        return [(np.where(regions != r)[0], np.where(regions == r)[0])
                for r in np.unique(regions)]
    raise ValueError(scheme)


# ---------------------------------------------------------------- nested CV
def nested_oof(X, y, folds, algo, task, grid_kind, inner_seed=C.INNER_SEED):
    """Nested CV: tune inside each outer training fold, predict the outer test
    fold. Returns (oof_pred, best_params per fold). For 'clf', oof_pred holds
    P(positive)."""
    n = len(y)
    oof = np.full(n, np.nan)
    params = []
    inner = (StratifiedKFold(C.N_SPLITS, shuffle=True, random_state=inner_seed) if task == 'clf'
             else KFold(C.N_SPLITS, shuffle=True, random_state=inner_seed))
    scoring = 'roc_auc' if task == 'clf' else 'r2'
    for tr, te in folds:
        spw = 1.0
        if task == 'clf':
            spw = (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)
        est, grid, scale = get_estimator(algo, task, grid_kind,
                                         scale_pos_weight=spw if algo == 'XGB' else 1.0)
        gs = GridSearchCV(wrap(est, scale), grid, cv=inner, scoring=scoring, n_jobs=C.N_JOBS)
        gs.fit(X[tr], y[tr])
        oof[te] = gs.predict_proba(X[te])[:, 1] if task == 'clf' else gs.predict(X[te])
        params.append(gs.best_params_)
    assert not np.isnan(oof).any()
    return oof, params


# ---------------------------------------------------------------- metrics
def reg_metrics(y_log, oof_log, transform):
    """Pooled OOF metrics; errors also back-transformed to original units."""
    y_orig = D.inverse_y(y_log, transform)
    p_orig = D.inverse_y(oof_log, transform)
    smape = float(np.mean(2 * np.abs(p_orig - y_orig) /
                          (np.abs(p_orig) + np.abs(y_orig) + 1e-12)) * 100)
    return {'oof_r2': float(r2_score(y_log, oof_log)),
            'rmse_t': float(np.sqrt(mean_squared_error(y_log, oof_log))),
            'mae_orig': float(mean_absolute_error(y_orig, p_orig)),
            'smape_orig': smape}


def clf_metrics(y, oof_proba, thr=0.5):
    pred = (oof_proba >= thr).astype(int)
    return {'auc': float(roc_auc_score(y, oof_proba)),
            'pr_auc': float(average_precision_score(y, oof_proba)),
            'balacc': float(balanced_accuracy_score(y, pred)),
            'f1': float(f1_score(y, pred)),
            'mcc': float(matthews_corrcoef(y, pred))}


# ---------------------------------------------------------------- stats
def nadeau_bengio_ttest(deltas, n_train_frac=0.8):
    """Corrected paired t-test for repeated CV deltas (Nadeau & Bengio 2003).
    `deltas`: one paired difference per fold (all repeats pooled).
    Correction: var multiplier (1/J + rho) with rho = test/train ratio."""
    from scipy import stats
    d = np.asarray(deltas, float)
    J = len(d)
    rho = (1 - n_train_frac) / n_train_frac
    mean = d.mean()
    var = d.var(ddof=1)
    if var == 0:
        return mean, np.inf if mean != 0 else 0.0, 1.0
    t = mean / np.sqrt(var * (1 / J + rho))
    p = 2 * stats.t.sf(abs(t), J - 1)
    return float(mean), float(t), float(p)

