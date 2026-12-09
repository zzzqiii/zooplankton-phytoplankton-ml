# -*- coding: utf-8 -*-
"""Descriptive SHAP attribution for the main model ZooConcClim (Env + zoo conc
+ zoo climM), OOF protocol: per outer fold a nested-tuned model is fit on the
training rows and TreeSHAP values (xgboost pred_contribs, exact TreeSHAP) are
computed for the held-out rows only, so every sample's attribution comes from
a model that never saw it. yearblock(5), same fold seeds as run_gain.py.

Default 5 repeats (descriptive; shares reported as mean over repeats).

Usage (deepchem env, 16GB machine):
  set REVISION_NJOBS=12
  python run_shap.py [--repeats 5] [--targets Chl,...] [--smoke]

Cost ~ 1 feature set of run_gain per repeat (~2 h x 5).
Resume-safe on (target, rep). Outputs:
  results/shap_meanabs.csv        per (target, rep, feature): mean |SHAP|
  results/shap/{target}_rep{r}.npz  raw OOF SHAP matrix + feature values
                                    (for beeswarm / layer aggregation plots)
"""
import argparse
import io
import os
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb

import data as D
import features as F
import tuning as T

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
SHAP_DIR = os.path.join(RES, "shap")
os.makedirs(SHAP_DIR, exist_ok=True)
OUT = os.path.join(RES, "shap_meanabs.csv")

ap = argparse.ArgumentParser()
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--targets", default=",".join(D.TARGETS))
ap.add_argument("--smoke", action="store_true",
                help="1 target x rep 0 x first fold only; writes nothing")
args = ap.parse_args()
targets = [t for t in args.targets.split(",") if t]
assert all(t in D.TARGETS for t in targets), targets

k = D.load()
xenv = D.env_frame(k)
print("building historical feature blocks ...", flush=True)
blocks, ar, stale = F.build_blocks(k)
mask = F.common_mask(k, blocks, ar, xenv)
print(f"common complete-case n = {mask.sum()}, NJOBS={T.NJOBS}", flush=True)

Xe = xenv.values[mask].astype(float)
X = np.column_stack([Xe, blocks["conc"][mask], blocks["climM"][mask]])
FEATS = (list(xenv.columns) + [f"{z}_conc" for z in D.ZOO]
         + [f"{z}_climM" for z in D.ZOO])
assert X.shape[1] == len(FEATS)
years = k["Year"].values[mask]
n, p = X.shape

done = set()
if os.path.exists(OUT):
    prev = pd.read_csv(OUT)
    done = set(zip(prev["target"], prev["rep"]))
    print(f"resume: {len(done) // 1} (target, rep) units done", flush=True)

t0 = time.time()
reps = [0] if args.smoke else range(args.repeats)
for rep in reps:
    folds = D.yearblock_folds(years, rep)
    if args.smoke:
        folds, targets = folds[:1], targets[:1]
    for tg in targets:
        if (tg, rep) in done:
            continue
        y = np.log1p(k[tg].values[mask].astype(float))
        contrib = np.full((n, p + 1), np.nan)   # last col = bias
        for tr, te in folds:
            m, _ = T.fit_tuned(X[tr], y[tr], years[tr])
            contrib[te] = m.get_booster().predict(
                xgb.DMatrix(X[te]), pred_contribs=True)
            if args.smoke:
                pr = m.predict(X[te])
                err = np.abs(contrib[te].sum(axis=1) - pr).max()
                print(f"smoke: contrib shape {contrib[te].shape}, "
                      f"sum-vs-predict max |err| = {err:.2e}")
                sys.exit(0)
        sv = contrib[:, :p]
        pd.DataFrame({"target": tg, "rep": rep, "feature": FEATS,
                      "mean_abs_shap": np.abs(sv).mean(axis=0)}).to_csv(
            OUT, mode="a", header=not os.path.exists(OUT),
            index=False, encoding="utf-8-sig")
        np.savez_compressed(
            os.path.join(SHAP_DIR, f"{tg}_rep{rep}.npz"),
            shap=sv, bias=contrib[:, p], X=X, features=np.array(FEATS))
        print(f"[{time.time()-t0:7.0f}s] rep {rep} {tg} done", flush=True)
print(f"\nrun_shap complete in {(time.time()-t0)/3600:.1f} h")
