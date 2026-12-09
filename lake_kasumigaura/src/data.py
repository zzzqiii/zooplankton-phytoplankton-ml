# -*- coding: utf-8 -*-
"""Loader for the kasumi_rerun master (v3 = audited v2 + Cryptophyta)."""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
MASTER = os.path.join(PKG, "data", "kasumi_master_v3.csv")

ENV = ["TN", "TP", "TN_TP", "WaterTemp", "pH", "DO", "Secchi"]
ZOO = ["Zoo_Ploima", "Zoo_Cyclopoida", "Zoo_Calanoida", "Zoo_Diplostraca",
       "Zoo_nauplii"]
TARGETS = ["Chl", "Total_Phyto", "Cyanobacteriota", "Bacillariophyta",
           "Chlorophyta", "Cryptophyta"]
SEED = 34


def load():
    k = pd.read_csv(MASTER)
    k["Date"] = pd.to_datetime(k["Date"])
    return k.sort_values(["Date", "Station"]).reset_index(drop=True)


def env_frame(k):
    """7 env vars + 4 season dummies (concurrent), aligned to k rows."""
    seas = pd.get_dummies(k["Season"], prefix="S").astype(float)
    return pd.concat([k[ENV], seas], axis=1)


def yearblock_folds(years, rep, seed=SEED, n_folds=5):
    """Year-blocked folds, identical generator to phaseKB3/KE3/KF."""
    rng = np.random.default_rng(seed + rep)
    uy = np.array(sorted(set(years)))
    grp_of_year = dict(zip(uy, rng.permutation(np.arange(len(uy)) % n_folds)))
    g = np.array([grp_of_year[v] for v in years])
    return [(np.where(g != f)[0], np.where(g == f)[0]) for f in range(n_folds)]
