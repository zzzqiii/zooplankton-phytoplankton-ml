# -*- coding: utf-8 -*-
"""Frozen-data loader. Reads ONLY data_frozen/master_dataset_243.csv.
No fallbacks, no placeholders: any missing file or unexpected shape raises."""
import numpy as np
import pandas as pd
import config as C


def load_master():
    df = pd.read_csv(C.MASTER_CSV)
    assert len(df) == 243, f'frozen master must have 243 rows, got {len(df)}'
    needed = set(C.ENV_FEATURES) | set(C.ZOO6) | \
        {col for col, _ in C.REG_TARGETS.values()} | {'Site', 'Region', 'Campaign', 'Chl'}
    missing = needed - set(df.columns)
    assert not missing, f'frozen master missing columns: {missing}'
    assert df[list(needed)].isna().sum().sum() == 0, 'NaN in modelling columns'
    df['eutrophic'] = (df['Chl'] >= C.EUTROPHIC_CHL).astype(int)
    assert df['eutrophic'].sum() == 38, 'expected 38 eutrophic site-visits'
    return df


def transform_y(y, how):
    y = np.asarray(y, float)
    if how == 'log':
        assert (y > 0).all(), 'log transform requires strictly positive values'
        return np.log(y)
    if how == 'log1p':
        return np.log1p(y)
    return y


def inverse_y(y, how):
    if how == 'log':
        return np.exp(y)
    if how == 'log1p':
        return np.expm1(y)
    return np.asarray(y, float)
