# -*- coding: utf-8 -*-
"""Nested-tuning helpers (identical protocol to revision2026/src/kasumi_tuning.py):
mid XGB grid (54 combos, same as the China main dataset), inner GroupKFold(5)
grouped by YEAR of the training rows, scoring r2 / roc_auc, no leakage."""
import os

import numpy as np
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, GroupKFold

NJOBS = int(os.environ.get("REVISION_NJOBS", "12"))
SEED = 34

GRID = {"n_estimators": [200, 300, 500],
        "learning_rate": [0.01, 0.03, 0.05],
        "max_depth": [2, 3, 4],
        "min_child_weight": [3, 5]}
BASE = dict(subsample=0.7, colsample_bytree=0.7, reg_alpha=1, reg_lambda=10,
            random_state=SEED, n_jobs=1)   # n_jobs=1: GridSearchCV parallelises


def _inner(years_tr, Xtr, ytr):
    uy = np.unique(years_tr)
    assert len(uy) >= 5, f"inner GroupKFold needs >=5 years, got {len(uy)}"
    return list(GroupKFold(5).split(Xtr, ytr, groups=years_tr))


def fit_tuned(Xtr, ytr, years_tr):
    gs = GridSearchCV(xgb.XGBRegressor(**BASE), GRID,
                      cv=_inner(years_tr, Xtr, ytr), scoring="r2",
                      n_jobs=NJOBS, refit=True)
    gs.fit(Xtr, ytr)
    return gs.best_estimator_, dict(gs.best_params_)


def fit_tuned_scored(Xtr, ytr, years_tr):
    """Like fit_tuned but also returns the inner-CV best score (train-only
    information), used by run_ablation.py for fold-internal candidate choice."""
    gs = GridSearchCV(xgb.XGBRegressor(**BASE), GRID,
                      cv=_inner(years_tr, Xtr, ytr), scoring="r2",
                      n_jobs=NJOBS, refit=True)
    gs.fit(Xtr, ytr)
    return gs.best_estimator_, dict(gs.best_params_), float(gs.best_score_)


def fit_tuned_clf(Xtr, ytr, years_tr):
    gs = GridSearchCV(xgb.XGBClassifier(**BASE, eval_metric="logloss"), GRID,
                      cv=_inner(years_tr, Xtr, ytr), scoring="roc_auc",
                      n_jobs=NJOBS, refit=True)
    gs.fit(Xtr, ytr)
    return gs.best_estimator_, dict(gs.best_params_)
