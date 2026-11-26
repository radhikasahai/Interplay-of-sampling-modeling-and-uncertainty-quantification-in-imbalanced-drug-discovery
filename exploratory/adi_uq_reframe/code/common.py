"""Shared loaders for the ADI / UQ exploratory scripts. Run the scripts from anywhere; paths are relative to the repo root.

Inputs: paper_results/all_{RF,GP}_prod_{holdout,external}_preds.csv (tracked) for predictions, SD
(pred_prob_std_class1) and the ADI (column ADdist); datasets/{ORIG,SMOTE,UNDER}/ and datasets/0_external/ (git-ignored
data files) for the feature matrices. Python: the repo .venv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'plots'))
from distance_distributions import ad_dist_metric, calc_AD_kmean_dist_new  # noqa: E402,F401
from recompute_adi import features  # noqa: E402,F401

OUT = Path(__file__).resolve().parents[1] / 'outputs'
OUT.mkdir(exist_ok=True)
NEKS = ['NEK2_binding', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK2_inhibition', 'NEK9_inhibition']
LAB = {'GP_M': 'GP-M', 'RF': 'RF', 'RF_W': 'RF-W', 'BRF': 'BRF', 'BRF_W': 'BRF-W'}
KEEP = ['ORIG RF', 'ORIG RF-W', 'ORIG GP-M', 'SMOTE RF', 'SMOTE GP-M', 'ORIG BRF', 'ORIG BRF-W', 'UNDER RF', 'UNDER GP-M']
STRATEGIES = ['ORIG', 'SMOTE', 'UNDER']


def load_preds(split):
    """Predictions of the 9 final MFP models on the holdout or external set (long format, one row per compound x model)."""
    d = pd.concat([pd.read_csv(REPO / f'paper_results/all_{m}_prod_{split}_preds.csv') for m in ['RF', 'GP']],
                  ignore_index=True)
    d = d[(d.feat_type == 'MFP') & d.model_spec.isin(LAB)].copy()
    d['model'] = d.strategy + ' ' + d.model_spec.map(LAB)
    return d[d.model.isin(KEEP)].copy()


def auc(y, score, min_per_class=3):
    """AUROC, NaN when either class has fewer than min_per_class members."""
    y = np.asarray(y).astype(int)
    if y.sum() < min_per_class or (1 - y).sum() < min_per_class:
        return np.nan
    return roc_auc_score(y, score)
