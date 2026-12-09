# -*- coding: utf-8 -*-
"""Feature engineering for the Kasumigaura rerun.

All historical blocks are built per (date d, station s) using ONLY information
available at time d (strictly before d unless stated). Blocks (each n x 5,
order = data.ZOO):

  conc     zoo at (d, s)                                  concurrent snapshot
  lag1     most recent zoo obs strictly before d          R1: "most recent"
  every2/3/6  latest obs at/before d among calendar-retained months
              (month_index % k == 0 since 1980-01)        R1: reduced frequency
  climM    expanding same-calendar-month mean, < d        R1: "monthly means"
  climS    expanding same-season mean, < d                R1: "seasonal means"
  sitemean expanding all-past mean at s, < d              R1: "site means"
  roll12   mean of obs within (d-370 d, d), strictly < d  recent-level, denoised
  anom     conc - climM                                   seasonal-anomaly: the
           part of today's zoo NOT already carried by season

plus composition features from conc:
  tot      sum of the 5 orders (n x 1)
  share    conc / tot (0 where tot == 0) (n x 5)

and per-target autoregressive blocks (n x 2): [target lag1, target climM]
— the stronger baseline R3 asks for when the use case assumes same-site history.

Feature sets (registry FEATSETS; Env = 7 env + 4 season dummies, identical to
phaseKB3 so numbers are cross-checkable):

  baselines:   Env | EnvAR = Env + AR(target)
  reviewer:    ZooLag1, ZooEvery2/3/6, ZooClimM, ZooClimS, ZooSite
  submission:  Comb5 = Env + conc
  engineering: ZooAnom, ZooRoll12, ZooRatio, ZooConcClim, ZooAll
  vs-EnvAR:    ARComb5, ARZooClimM (archive-only, no concurrent zoo),
               ARZooConcClim, ARZooAll
"""
import numpy as np
import pandas as pd

import data as D

ZOO = D.ZOO
BLOCK_NAMES = ["conc", "lag1", "every2", "every3", "every6",
               "climM", "climS", "sitemean", "roll12"]


def month_index(dates):
    return (dates.dt.year - 1980) * 12 + (dates.dt.month - 1)


def build_blocks(k):
    """Return (blocks, ar, stale): dicts of row-aligned arrays."""
    n = len(k)
    blocks = {b: np.full((n, len(ZOO)), np.nan) for b in BLOCK_NAMES}
    stale = {b: np.full(n, np.nan) for b in BLOCK_NAMES}

    # per-station zoo history (rows with complete zoo), with Season attached
    zhist = {}
    for s, g in k[k[ZOO].notna().all(axis=1)].groupby("Station"):
        h = g.sort_values("Date").set_index("Date")[ZOO + ["Season"]]
        zhist[s] = h

    retained = {}
    for kk in (2, 3, 6):
        for s, h in zhist.items():
            mi = month_index(h.index.to_series())
            retained[(kk, s)] = h.index[(mi % kk == 0).values]

    for i, row in k.iterrows():
        d, s = row["Date"], row["Station"]
        if s not in zhist:
            continue
        h = zhist[s]
        z = h[ZOO]
        if row[ZOO].notna().all():
            blocks["conc"][i] = row[ZOO].values.astype(float)
            stale["conc"][i] = 0.0
        past = z[z.index < d]
        if len(past):
            blocks["lag1"][i] = past.iloc[-1].values.astype(float)
            stale["lag1"][i] = (d - past.index[-1]).days
        for kk in (2, 3, 6):
            idx = retained[(kk, s)]
            idx = idx[idx <= d]
            if len(idx):
                du = idx.max()
                blocks[f"every{kk}"][i] = z.loc[du].values.astype(float)
                stale[f"every{kk}"][i] = (d - du).days
        pm = z[(z.index < d) & (z.index.month == d.month)]
        if len(pm):
            blocks["climM"][i] = pm.mean().values.astype(float)
            stale["climM"][i] = (d - pm.index.max()).days
        ps = z[(z.index < d) & (h["Season"].values == row["Season"])]
        if len(ps):
            blocks["climS"][i] = ps.mean().values.astype(float)
            stale["climS"][i] = (d - ps.index.max()).days
        if len(past):
            blocks["sitemean"][i] = past.mean().values.astype(float)
            stale["sitemean"][i] = (d - past.index.max()).days
        pr = z[(z.index < d) & (z.index > d - pd.Timedelta(days=370))]
        if len(pr):
            blocks["roll12"][i] = pr.mean().values.astype(float)
            stale["roll12"][i] = (d - pr.index.max()).days

    # per-target AR blocks
    ar = {tg: np.full((n, 2), np.nan) for tg in D.TARGETS}
    for tg in D.TARGETS:
        for s, g in k[k[tg].notna()].groupby("Station"):
            th = g.sort_values("Date").set_index("Date")[tg]
            for i in g.index:
                d = k.at[i, "Date"]
                past = th[th.index < d]
                pm = th[(th.index < d) & (th.index.month == d.month)]
                if len(past) and len(pm):
                    ar[tg][i] = [float(past.iloc[-1]), float(pm.mean())]
    return blocks, ar, stale


def common_mask(k, blocks, ar, xenv):
    """Rows usable by EVERY feature set -> all comparisons row-paired."""
    m = xenv.notna().all(axis=1).values.copy()
    m &= k[D.TARGETS].notna().all(axis=1).values
    for b in BLOCK_NAMES:
        m &= np.isfinite(blocks[b]).all(axis=1)
    for tg in D.TARGETS:
        m &= np.isfinite(ar[tg]).all(axis=1)
    return m


def _ratio(zc):
    tot = zc.sum(axis=1, keepdims=True)
    share = np.divide(zc, tot, out=np.zeros_like(zc), where=tot > 0)
    return np.column_stack([tot, share])


def featsets(tg, Xe, B, ar_tg):
    """All candidate feature matrices for one target (masked arrays in B)."""
    zc = B["conc"]
    return {
        "Env":           Xe,
        "EnvAR":         np.column_stack([Xe, ar_tg]),
        "Comb5":         np.column_stack([Xe, zc]),
        "ZooLag1":       np.column_stack([Xe, B["lag1"]]),
        "ZooEvery2":     np.column_stack([Xe, B["every2"]]),
        "ZooEvery3":     np.column_stack([Xe, B["every3"]]),
        "ZooEvery6":     np.column_stack([Xe, B["every6"]]),
        "ZooClimM":      np.column_stack([Xe, B["climM"]]),
        "ZooClimS":      np.column_stack([Xe, B["climS"]]),
        "ZooSite":       np.column_stack([Xe, B["sitemean"]]),
        "ZooAnom":       np.column_stack([Xe, zc - B["climM"]]),
        "ZooRoll12":     np.column_stack([Xe, B["roll12"]]),
        "ZooRatio":      np.column_stack([Xe, _ratio(zc)]),
        "ZooConcClim":   np.column_stack([Xe, zc, B["climM"]]),
        "ZooAll":        np.column_stack([Xe, zc, B["climM"], B["lag1"],
                                          B["roll12"]]),
        "ARComb5":       np.column_stack([Xe, ar_tg, zc]),
        "ARZooClimM":    np.column_stack([Xe, ar_tg, B["climM"]]),
        "ARZooConcClim": np.column_stack([Xe, ar_tg, zc, B["climM"]]),
        "ARZooAll":      np.column_stack([Xe, ar_tg, zc, B["climM"], B["lag1"],
                                          B["roll12"]]),
    }


ALL_FEATSETS = ["Env", "EnvAR", "Comb5", "ZooLag1", "ZooEvery2", "ZooEvery3",
                "ZooEvery6", "ZooClimM", "ZooClimS", "ZooSite", "ZooAnom",
                "ZooRoll12", "ZooRatio", "ZooConcClim", "ZooAll",
                "ARComb5", "ARZooClimM", "ARZooConcClim", "ARZooAll"]
