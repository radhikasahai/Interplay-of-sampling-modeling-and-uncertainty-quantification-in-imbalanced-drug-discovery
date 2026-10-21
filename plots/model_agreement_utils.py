"""Shared loading / model selection for the model-agreement scripts.

The best RF and best GP are chosen PER NEK from the k-fold out-of-fold
balanced accuracy at the CV-selected threshold (pooled folds, mean over the
repeats), among the configurations run_prod_* also fits. Holdout and external
results are never used for selection.
"""
import numpy as np
import pandas as pd

RES = "results"
FEAT = "MFP"
NEKS = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding',
        'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
SPLITS = ['holdout', 'external']
KEY = ['NEK', 'split', 'compound_id']


def load_preds(feat=FEAT):
    parts = []
    for fam in ('RF', 'GP'):
        for split in SPLITS:
            d = pd.read_csv(f"{RES}/all_{fam}_prod_{split}_preds.csv")
            d['split'] = split
            d['family'] = fam
            parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d = d[d.feat_type == feat].copy()
    d['config'] = d.model_spec + '-' + d.strategy
    return d


def best_configs_per_nek(preds, feat=FEAT, verbose=True):
    """{family: {NEK: config}} plus the full table of k-fold balanced accuracy."""
    out, tables = {}, {}
    for fam in ('RF', 'GP'):
        prod = set(preds.loc[preds.family == fam, 'config'])
        th = pd.read_csv(f"{RES}/all_{fam}_kfold_val_results_thresholded.csv")
        th = th[(th.aggregation == 'oof_pooled') & (th.feat_type == feat)
                & (th.threshold_source == 'cv_balanced_accuracy')].copy()
        th['config'] = th.model_spec + '-' + th.strategy
        th = th[th.config.isin(prod)]
        tab = th.groupby(['NEK', 'config']).balanced_accuracy.mean().unstack()
        out[fam] = tab.idxmax(axis=1).to_dict()
        tables[fam] = tab
        if verbose:
            print(f"{fam} k-fold balanced accuracy by NEK (prod configs); best per NEK in the last column")
            t = tab.round(3).copy()
            t['BEST'] = tab.idxmax(axis=1)
            print(t.to_string(), "\n")
    return out, tables


def wide(preds, col):
    """compounds x configs matrix of `col`."""
    return preds.pivot_table(index=KEY, columns='config', values=col, aggfunc='first')
