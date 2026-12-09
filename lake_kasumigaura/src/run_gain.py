# -*- coding: utf-8 -*-
"""Regression gain experiment: 6 targets x 19 feature sets x yearblock(5) x 20
repeats, nested-tuned XGB. One common complete-case subset -> every comparison
is row- and fold-paired. Loop order rep -> target -> featset, so each finished
rep gives a complete early picture.

Usage (deepchem env, 16GB machine):
  set REVISION_NJOBS=12
  python run_gain.py [--repeats 20] [--targets Chl,Cryptophyta]
                     [--featsets Env,EnvAR,Comb5,...] [--list]

Resume-safe on (target, rep, featset). Output: results/gain_reg.csv
"""
import argparse
import io
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

import data as D
import features as F
import tuning as T

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
OUT = os.path.join(RES, "gain_reg.csv")

ap = argparse.ArgumentParser()
ap.add_argument("--repeats", type=int, default=20)
ap.add_argument("--targets", default=",".join(D.TARGETS))
ap.add_argument("--featsets", default=",".join(F.ALL_FEATSETS))
ap.add_argument("--list", action="store_true")
args = ap.parse_args()
if args.list:
    print("targets :", D.TARGETS)
    print("featsets:", F.ALL_FEATSETS)
    sys.exit(0)
targets = [t for t in args.targets.split(",") if t]
fsets = [f for f in args.featsets.split(",") if f]
assert all(t in D.TARGETS for t in targets), targets
assert all(f in F.ALL_FEATSETS for f in fsets), fsets

k = D.load()
xenv = D.env_frame(k)
print("building historical feature blocks ...", flush=True)
blocks, ar, stale = F.build_blocks(k)
mask = F.common_mask(k, blocks, ar, xenv)
print(f"common complete-case n = {mask.sum()} "
      f"({k['Date'][mask].min().date()} -> {k['Date'][mask].max().date()}), "
      f"NJOBS={T.NJOBS}", flush=True)

# persist staleness audit once (model-independent)
srows = [{"block": b, "mean_staleness_days": float(np.nanmean(stale[b][mask])),
          "max_staleness_days": float(np.nanmax(stale[b][mask]))}
         for b in F.BLOCK_NAMES]
pd.DataFrame(srows).to_csv(os.path.join(RES, "staleness.csv"), index=False,
                           encoding="utf-8-sig")

Xe = xenv.values[mask].astype(float)
Bm = {b: blocks[b][mask] for b in F.BLOCK_NAMES}
years = k["Year"].values[mask]
n = int(mask.sum())

done = set()
if os.path.exists(OUT):
    prev = pd.read_csv(OUT)
    done = set(zip(prev["target"], prev["rep"], prev["featset"]))
    print(f"resume: {len(done)} rows done", flush=True)

t0 = time.time()
for rep in range(args.repeats):
    folds = D.yearblock_folds(years, rep)
    for tg in targets:
        y = np.log1p(k[tg].values[mask].astype(float))
        fs = F.featsets(tg, Xe, Bm, ar[tg][mask])
        for fname in fsets:
            if (tg, rep, fname) in done:
                continue
            X = fs[fname]
            pred = np.full(n, np.nan)
            for tr, te in folds:
                m, _ = T.fit_tuned(X[tr], y[tr], years[tr])
                pred[te] = m.predict(X[te])
            pd.DataFrame([{"target": tg, "rep": rep, "featset": fname,
                           "oof_r2": r2_score(y, pred), "n": n}]).to_csv(
                OUT, mode="a", header=not os.path.exists(OUT), index=False,
                encoding="utf-8-sig")
        print(f"[{time.time()-t0:7.0f}s] rep {rep} {tg} done", flush=True)
print(f"\nrun_gain complete in {(time.time()-t0)/3600:.1f} h -> {OUT}")
