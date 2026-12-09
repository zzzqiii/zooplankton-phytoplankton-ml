# -*- coding: utf-8 -*-
"""Order-level ablation of the main model ZooConcClim (Env + zoo conc + zoo
climM): which single zooplankton order carries the gain?

Candidate unit = one order's PAIRED columns (conc_j + climM_j), i.e. the two
columns a monitoring programme obtains by counting that order. Per outer fold
the top-1 candidate is chosen by inner-CV best score on the TRAINING rows only
(fold-internal selection, no test leakage; answers R3's selection-leakage
concern), then evaluated on the held-out fold. yearblock(5) x 20 repeats with
the same fold seeds as run_gain.py, so results pair row- and fold-wise with
the Env / Comb5 / ZooConcClim rows already in results/gain_reg.csv (Env and
full-model bars are NOT recomputed here).

Usage (deepchem env, 16GB machine):
  set REVISION_NJOBS=12
  python run_ablation.py [--repeats 20] [--targets Chl,...] [--smoke]

Cost ~ 5x one feature set of run_gain (5 candidates per fold), ~10 h.
Resume-safe on (target, rep). Outputs:
  results/ablation_oof.csv   per (target, rep): OOF R2 of Env+top-1 order
  results/ablation_sel.csv   per (target, rep, fold): selected order + scores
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
OOF_OUT = os.path.join(RES, "ablation_oof.csv")
SEL_OUT = os.path.join(RES, "ablation_sel.csv")

ap = argparse.ArgumentParser()
ap.add_argument("--repeats", type=int, default=20)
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
conc = blocks["conc"][mask]
climM = blocks["climM"][mask]
years = k["Year"].values[mask]
n = int(mask.sum())

done = set()
if os.path.exists(OOF_OUT):
    prev = pd.read_csv(OOF_OUT)
    done = set(zip(prev["target"], prev["rep"]))
    print(f"resume: {len(done)} (target, rep) units done", flush=True)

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
        pred = np.full(n, np.nan)
        sel_rows = []
        for fi, (tr, te) in enumerate(folds):
            best = None
            scores = {}
            for j, zname in enumerate(D.ZOO):
                X = np.column_stack([Xe, conc[:, j], climM[:, j]])
                m, _, sc = T.fit_tuned_scored(X[tr], y[tr], years[tr])
                scores[zname] = sc
                if best is None or sc > best[0]:
                    best = (sc, zname, m, X)
            pred[te] = best[2].predict(best[3][te])
            sel_rows.append({"target": tg, "rep": rep, "fold": fi,
                             "selected": best[1],
                             **{f"score_{z}": scores[z] for z in D.ZOO}})
            print(f"[{time.time()-t0:7.0f}s] rep {rep} {tg} fold {fi} "
                  f"-> {best[1]} (inner r2 {best[0]:.3f})", flush=True)
        if args.smoke:
            te = folds[0][1]
            print(f"smoke: fold-0 test R2 = {r2_score(y[te], pred[te]):.3f}, "
                  f"finite preds = {np.isfinite(pred[te]).all()}")
            sys.exit(0)
        pd.DataFrame(sel_rows).to_csv(
            SEL_OUT, mode="a", header=not os.path.exists(SEL_OUT),
            index=False, encoding="utf-8-sig")
        pd.DataFrame([{"target": tg, "rep": rep, "featset": "ZooTop1",
                       "oof_r2": r2_score(y, pred), "n": n}]).to_csv(
            OOF_OUT, mode="a", header=not os.path.exists(OOF_OUT),
            index=False, encoding="utf-8-sig")
        print(f"[{time.time()-t0:7.0f}s] rep {rep} {tg} done", flush=True)
print(f"\nrun_ablation complete in {(time.time()-t0)/3600:.1f} h")
