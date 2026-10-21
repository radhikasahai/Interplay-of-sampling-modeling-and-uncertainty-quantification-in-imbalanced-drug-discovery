"""UQ metrics per model / sampling strategy next to performance at the CV threshold.

For each prod model (MFP) on holdout and external, per NEK, then averaged:
  * performance at the CV-selected threshold (prediction_cv): balanced accuracy, MCC
  * error detection: AUROC for telling the model's mistakes (prediction_cv != truth)
    from its correct calls using (a) the model's own uncertainty
    (pred_prob_std_class1: std over GP posterior draws / over RF trees),
    (b) predictive entropy, (c) a no-UQ baseline: closeness of the score to the
    threshold, -|p - t|.  AUROC 0.5 = no information about errors.
  * median uncertainty (scale differs between GP and RF; compare within a family).
Run from the repo root:  .venv/bin/python plots/uq_vs_performance.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, matthews_corrcoef

NEKS = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
cols = ['NEK', 'feat_type', 'strategy', 'model_spec', 'true_label', 'pred_prob_class1', 'pred_prob_std_class1',
        'pred_entropy', 'prediction_cv', 'threshold_cv']
rows = []
for split in ('holdout', 'external'):
    d = pd.concat([pd.read_csv(f"results/all_{f}_prod_{split}_preds.csv", usecols=cols) for f in ('RF', 'GP')])
    d = d[d.feat_type == 'MFP']
    d['model'] = d.model_spec + '-' + d.strategy
    for (nek, m), g in d.groupby(['NEK', 'model']):
        y, pred, t = g.true_label.values, g.prediction_cv.values, g.threshold_cv.iloc[0]
        err = (pred != y).astype(int)
        r = dict(split=split, NEK=nek, model=m, BA=balanced_accuracy_score(y, pred), MCC=matthews_corrcoef(y, pred),
                 err_rate=err.mean(), std_median=g.pred_prob_std_class1.median(),
                 ED_std=roc_auc_score(err, g.pred_prob_std_class1), ED_entropy=roc_auc_score(err, g.pred_entropy),
                 ED_margin=roc_auc_score(err, -np.abs(g.pred_prob_class1.values - t)))
        rows.append(r)
r = pd.DataFrame(rows)
r.to_csv("plots/model_agreement/uq_vs_performance.csv", index=False)
order = ['RF-ORIG', 'RF_W-ORIG', 'BRF-ORIG', 'BRF_W-ORIG', 'RF-UNDER', 'RF-SMOTE', 'GP_M-ORIG', 'GP_M-UNDER', 'GP_M-SMOTE']
pd.set_option('display.width', 200)
for split in ('holdout', 'external'):
    t = r[r.split == split].groupby('model')[['BA', 'MCC', 'std_median', 'ED_std', 'ED_entropy', 'ED_margin']].mean().loc[order]
    print(f"--- {split} (mean over 6 NEKs; BA and MCC at the CV threshold) ---")
    print(t.round(3).to_string(), "\n")


# ---------------------------------------------------------------------------
# Applicability-domain distance (ADdist): mean Euclidean distance to the 7 nearest
# TRAINING compounds of that model, standardised by the training set's own
# 7-NN distance distribution (0 = typical training density, larger = further out).
# ---------------------------------------------------------------------------
from scipy.stats import spearmanr  # noqa: E402

print("=" * 100, "\nApplicability-domain distance (ADdist)\n")
colsad = cols + ['ADdist']
rows = []
for split in ('holdout', 'external'):
    d = pd.concat([pd.read_csv(f"results/all_{f}_prod_{split}_preds.csv", usecols=colsad) for f in ('RF', 'GP')])
    d = d[d.feat_type == 'MFP']
    d['model'] = d.model_spec + '-' + d.strategy
    for (nek, m), g in d.groupby(['NEK', 'model']):
        y, pred, ad, p = g.true_label.values, g.prediction_cv.values, g.ADdist.values, g.pred_prob_class1.values
        err = (pred != y).astype(int)
        b = pd.qcut(p, 15, duplicates='drop', labels=False)
        resid = ad - pd.Series(ad).groupby(b).transform('median').values
        act, ina = y == 1, y == 0
        rows.append(dict(split=split, NEK=nek, model=m, AD_median=np.median(ad),
                         spearman_AD_score=spearmanr(ad, p)[0],
                         ED_AD=roc_auc_score(err, ad), ED_AD_given_score=roc_auc_score(err, resid),
                         miss_actives_AD=roc_auc_score((pred[act] == 0).astype(int), ad[act]) if 0 < (pred[act] == 0).sum() < act.sum() else np.nan,
                         FP_among_inactives_AD=roc_auc_score((pred[ina] == 1).astype(int), ad[ina]) if 0 < (pred[ina] == 1).sum() < ina.sum() else np.nan,
                         recall_near=(pred[act & (ad <= np.median(ad))] == 1).mean(),
                         recall_far=(pred[act & (ad > np.median(ad))] == 1).mean()))
ra = pd.DataFrame(rows)
ra.to_csv("plots/model_agreement/applicability_domain_vs_errors.csv", index=False)
for split in ('holdout', 'external'):
    t = ra[ra.split == split].groupby('model')[['AD_median', 'spearman_AD_score', 'ED_AD', 'ED_AD_given_score',
                                                  'miss_actives_AD', 'FP_among_inactives_AD', 'recall_near', 'recall_far']].mean().loc[order]
    print(f"--- {split} (mean over 6 NEKs) ---")
    print(t.round(3).to_string(), "\n")
