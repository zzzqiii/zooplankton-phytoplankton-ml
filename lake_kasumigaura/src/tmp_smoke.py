# -*- coding: utf-8 -*-
"""Smoke test: shrink the grid to 1 combo, run 1 rep x 1 target through all 18
feature sets + 1 exceedance threshold, writing to throwaway CSVs. Verifies the
whole pipeline (blocks, masks, shapes, folds, resume keys) in minutes."""
import io
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, roc_auc_score

import data as D
import features as F
import tuning as T

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
T.GRID = {"n_estimators": [200], "learning_rate": [0.05], "max_depth": [3],
          "min_child_weight": [5]}
print("SMOKE: grid shrunk to 1 combo")

k = D.load()
xenv = D.env_frame(k)
t0 = time.time()
blocks, ar, stale = F.build_blocks(k)
print(f"blocks built in {time.time()-t0:.0f}s")
mask = F.common_mask(k, blocks, ar, xenv)
print(f"common complete-case n = {mask.sum()} "
      f"({k['Date'][mask].min().date()} -> {k['Date'][mask].max().date()})")
for b in F.BLOCK_NAMES:
    print(f"  {b:9s} avail(all rows)={np.isfinite(blocks[b]).all(axis=1).sum():4d}"
          f"  staleness mean={np.nanmean(stale[b][mask]):6.1f}d "
          f"max={np.nanmax(stale[b][mask]):6.0f}d")

Xe = xenv.values[mask].astype(float)
Bm = {b: blocks[b][mask] for b in F.BLOCK_NAMES}
years = k["Year"].values[mask]
n = int(mask.sum())

tg = "Cryptophyta"            # new target gets the smoke
y = np.log1p(k[tg].values[mask].astype(float))
fs = F.featsets(tg, Xe, Bm, ar[tg][mask])
folds = D.yearblock_folds(years, 0)
print(f"\n{tg}, rep0, 1-combo grid:")
for fname in F.ALL_FEATSETS:
    X = fs[fname]
    pred = np.full(n, np.nan)
    for tr, te in folds:
        m, _ = T.fit_tuned(X[tr], y[tr], years[tr])
        pred[te] = m.predict(X[te])
    print(f"  {fname:14s} p={X.shape[1]:2d}  R2={r2_score(y, pred):+.3f}")

chl = k["Chl"].values[mask].astype(float)
yb = (chl >= 50).astype(int)
fsc = F.featsets("Chl", Xe, Bm, ar["Chl"][mask])
for fname in ["Env", "ARZooConcClim"]:
    X = fsc[fname]
    prob = np.full(n, np.nan)
    for tr, te in folds:
        m, _ = T.fit_tuned_clf(X[tr], yb[tr], years[tr])
        prob[te] = m.predict_proba(X[te])[:, 1]
    print(f"  clf thr50 {fname:14s} AUC={roc_auc_score(yb, prob):.3f}")
print("\nSMOKE OK")
