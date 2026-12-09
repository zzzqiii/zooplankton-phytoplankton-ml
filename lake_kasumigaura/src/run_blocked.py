# -*- coding: utf-8 -*-
"""Stricter deterministic validation schemes for the Kasumigaura case study,
answering R3-6's request that chronological and leave-one-station-out results
be reported in the main text under the SAME protocol as the primary analysis
(nested-tuned XGBoost, identical grid and inner year-grouped CV).

Schemes (both deterministic, no repeats):
  temporal  chronological TimeSeriesSplit(5) on the ordered unique sampling
            dates (training strictly precedes testing; splitting on dates, not
            rows, so the two stations of one date never straddle a boundary).
            The first chronological block is never tested; pooled R2 covers
            the tested rows only.
  station   leave-one-station-out (2 folds: train on one station, test on the
            other). Pooled R2 over all rows, per-fold (= per-station) R2 also
            reported because pooling across stations mixes between-station
            level differences.

Feature sets: Env / Comb5 (+concurrent zoo) / ZooConcClim (main model,
+concurrent & same-calendar-month archive zoo). All historical features are
strictly past by construction (features.py), so they remain leakage-free under
both schemes.

Usage (deepchem env, 16GB machine):
  set REVISION_NJOBS=12
  python run_blocked.py [--targets Chl,...] [--smoke]

Cost: 3 feature sets x 6 targets x 7 tuned fits = 126 fits, well under 1 h.
Resume-safe on (scheme, featset, target). Output:
  results/blocked_reg.csv  per (scheme, featset, target): pooled OOF R2
                           (fold = "pooled") plus one row per fold.
"""
import argparse
import io
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import TimeSeriesSplit

import data as D
import features as F
import tuning as T

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
os.makedirs(RES, exist_ok=True)
OUT = os.path.join(RES, "blocked_reg.csv")

ap = argparse.ArgumentParser()
ap.add_argument("--targets", default=",".join(D.TARGETS))
ap.add_argument("--smoke", action="store_true",
                help="first target x temporal fold 0 only; writes nothing")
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
dates = k["Date"].values[mask]
stations = k["Station"].values[mask]
n = int(mask.sum())
assert np.all(np.diff(dates.astype("datetime64[D]")) >= np.timedelta64(0, "D")), \
    "rows must be date-ordered for TimeSeriesSplit"

FEATSETS = {
    "Env": Xe,
    "Comb5": np.column_stack([Xe, conc]),
    "ZooConcClim": np.column_stack([Xe, conc, climM]),
}

# temporal folds: split the ordered unique dates, map back to rows
ud = np.unique(dates)
date_pos = {d: i for i, d in enumerate(ud)}
dpos = np.array([date_pos[d] for d in dates])
temporal_folds = []
for tr_d, te_d in TimeSeriesSplit(5).split(ud):
    tr = np.where(np.isin(dpos, tr_d))[0]
    te = np.where(np.isin(dpos, te_d))[0]
    temporal_folds.append((tr, te))

# station folds: leave one station out
us = np.unique(stations)
assert len(us) == 2, us
station_folds = [(np.where(stations != s)[0], np.where(stations == s)[0])
                 for s in us]
station_lab = {i: f"test_station_{s}" for i, s in enumerate(us)}

SCHEMES = {"temporal": temporal_folds, "station": station_folds}

done = set()
if os.path.exists(OUT):
    prev = pd.read_csv(OUT)
    done = set(zip(prev["scheme"], prev["featset"], prev["target"]))
    print(f"resume: {len(done)} (scheme, featset, target) units done", flush=True)

t0 = time.time()
for scheme, folds in SCHEMES.items():
    for fs, X in FEATSETS.items():
        for tg in targets:
            if (scheme, fs, tg) in done:
                continue
            y = np.log1p(k[tg].values[mask].astype(float))
            pred = np.full(n, np.nan)
            rows = []
            for fi, (tr, te) in enumerate(folds):
                assert len(set(years[tr])) >= 5, \
                    f"{scheme} fold {fi}: inner CV needs >=5 training years"
                m, _ = T.fit_tuned(X[tr], y[tr], years[tr])
                pred[te] = m.predict(X[te])
                flab = (station_lab[fi] if scheme == "station" else str(fi))
                rows.append({"scheme": scheme, "featset": fs, "target": tg,
                             "fold": flab, "r2": r2_score(y[te], pred[te]),
                             "n_test": len(te)})
                print(f"[{time.time()-t0:6.0f}s] {scheme} {fs} {tg} "
                      f"fold {flab}: R2 {rows[-1]['r2']:.3f}", flush=True)
                if args.smoke:
                    print("smoke ok"); sys.exit(0)
            tested = np.isfinite(pred)
            rows.append({"scheme": scheme, "featset": fs, "target": tg,
                         "fold": "pooled", "r2": r2_score(y[tested], pred[tested]),
                         "n_test": int(tested.sum())})
            pd.DataFrame(rows).to_csv(
                OUT, mode="a", header=not os.path.exists(OUT),
                index=False, encoding="utf-8-sig")
print(f"\nrun_blocked complete in {(time.time()-t0)/60:.0f} min")
