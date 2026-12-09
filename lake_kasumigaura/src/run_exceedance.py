# -*- coding: utf-8 -*-
"""Chl exceedance classification, nested-tuned XGB, yearblock x 20,
pooled-OOF AUC per repeat.

Thresholds (2026-11-24, user decision). Japan uses the modified Carlson index
TSIm = 10 x (2.46 + ln(Chl)/ln 2.5) (Aizaki et al. 1981); its class boundaries
TSIm = 30/50/60/70 correspond to Chl = 1.6 / 10.2 / 26.3 / 64.2 ug/L. At
hypereutrophic Kasumigaura the first three are unusable (100% / 99.1% / ~90%
positive), so the main threshold is 64.2 ug/L (TSIm > 70, heavy/hyper-
eutrophication; ~38% positive). Quantile thresholds are kept as a sensitivity
check (default q50 and q75 of the complete-case Chl). Multi-class is NOT run:
with three of four TSIm classes degenerate it would carry no information.

AR features use the CONTINUOUS Chl history (lag1 + same-month expanding mean),
never the exceedance label. Same common subset and fold seeds as run_gain.

Usage: python run_exceedance.py [--repeats 20] [--thresholds 64.2,q50,q75]
                                [--featsets Env,EnvAR,Comb5,ZooConcClim,ARZooConcClim]
Threshold tokens: plain numbers are ug/L; qNN = NN-th percentile of Chl on the
common subset (resolved value is stored in the thr_ugL column).
Resume-safe. Output: results/exceed_clf.csv
"""
import argparse
import io
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import data as D
import features as F
import tuning as T

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
OUT = os.path.join(RES, "exceed_clf.csv")

DEFAULT_SETS = "Env,EnvAR,Comb5,ZooConcClim,ARZooConcClim"
ap = argparse.ArgumentParser()
ap.add_argument("--repeats", type=int, default=20)
ap.add_argument("--thresholds", default="64.2,q50,q75")
ap.add_argument("--featsets", default=DEFAULT_SETS)
args = ap.parse_args()
thr_tokens = [t.strip() for t in args.thresholds.split(",") if t.strip()]
fsets = [f for f in args.featsets.split(",") if f]
assert all(f in F.ALL_FEATSETS for f in fsets), fsets

k = D.load()
xenv = D.env_frame(k)
print("building historical feature blocks ...", flush=True)
blocks, ar, _ = F.build_blocks(k)
mask = F.common_mask(k, blocks, ar, xenv)
print(f"common complete-case n = {mask.sum()}, NJOBS={T.NJOBS}", flush=True)

Xe = xenv.values[mask].astype(float)
Bm = {b: blocks[b][mask] for b in F.BLOCK_NAMES}
years = k["Year"].values[mask]
n = int(mask.sum())
chl_raw = k["Chl"].values[mask].astype(float)
fs_chl = F.featsets("Chl", Xe, Bm, ar["Chl"][mask])

# resolve threshold tokens -> (label, value in ug/L)
thresholds = []
for tok in thr_tokens:
    if tok.lower().startswith("q"):
        pct = float(tok[1:])
        val = float(np.percentile(chl_raw, pct))
        thresholds.append((f"Chl_exceedQ{pct:g}", val))
    else:
        val = float(tok)
        thresholds.append((f"Chl_exceed{val:g}", val))
for name, val in thresholds:
    npos = int((chl_raw >= val).sum())
    print(f"  {name}: thr = {val:.1f} ug/L, pos {npos}/{n} ({100*npos/n:.1f}%)",
          flush=True)

done = set()
if os.path.exists(OUT):
    prev = pd.read_csv(OUT)
    done = set(zip(prev["target"], prev["rep"], prev["featset"]))
    print(f"resume: {len(done)} rows done", flush=True)

t0 = time.time()
for rep in range(args.repeats):
    folds = D.yearblock_folds(years, rep)
    for tgname, thr in thresholds:
        yb = (chl_raw >= thr).astype(int)
        for fname in fsets:
            if (tgname, rep, fname) in done:
                continue
            X = fs_chl[fname]
            prob = np.full(n, np.nan)
            for tr, te in folds:
                if len(np.unique(yb[tr])) < 2:
                    break      # degenerate training fold -> skip cell
                m, _ = T.fit_tuned_clf(X[tr], yb[tr], years[tr])
                prob[te] = m.predict_proba(X[te])[:, 1]
            if np.isnan(prob).any():
                continue
            pd.DataFrame([{"target": tgname, "rep": rep, "featset": fname,
                           "thr_ugL": round(thr, 2),
                           "oof_auc": roc_auc_score(yb, prob),
                           "n_pos": int(yb.sum()), "n": n}]).to_csv(
                OUT, mode="a", header=not os.path.exists(OUT), index=False,
                encoding="utf-8-sig")
        print(f"[{time.time()-t0:7.0f}s] rep {rep} {tgname} done", flush=True)
print(f"\nrun_exceedance complete in {(time.time()-t0)/3600:.1f} h -> {OUT}")
