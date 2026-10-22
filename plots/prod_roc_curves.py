"""ROC curves of the production models (MFP features; Matern GP only) for every NEK, holdout and external.

One panel per NEK and split; every model on the same axes. Reads the per-compound prod predictions
(results/all_{RF,GP}_prod_{holdout,external}_preds.csv), so it is threshold-free: the curve shows the ranking,
the operating points (0.5 or CV thresholds) are not drawn here.

Run from the repo root:  .venv/bin/python plots/prod_roc_curves.py
Writes plots/model_agreement/prod_roc_MFP_matern.png and prod_roc_MFP_matern_auc.csv.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

RES, OUT = "results", "plots/model_agreement"
os.makedirs(OUT, exist_ok=True)
NEKS = ['NEK2_binding', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK2_inhibition', 'NEK9_inhibition']
SPLITS = ['holdout', 'external']
LABEL = {'RF': 'RF', 'RF_W': 'RF-W', 'BRF': 'BRF', 'BRF_W': 'BRF-W', 'GP_M': 'GP-M'}
# colour = sampling strategy / class weighting, line style = model family
MODELS = [  # (strategy, model_spec, colour)
    ('ORIG', 'RF', '#6baed6'), ('ORIG', 'RF_W', '#08519c'), ('ORIG', 'BRF', '#41ab5d'), ('ORIG', 'BRF_W', '#005a32'),
    ('UNDER', 'RF', '#fd8d3c'), ('SMOTE', 'RF', '#e377c2'),
    ('ORIG', 'GP_M', '#6baed6'), ('UNDER', 'GP_M', '#fd8d3c'), ('SMOTE', 'GP_M', '#e377c2'),
]
USE = ['NEK', 'feat_type', 'strategy', 'model_spec', 'true_label', 'pred_prob_class1']

data = {}
for s in SPLITS:
    parts = [pd.read_csv(f"{RES}/all_{k}_prod_{s}_preds.csv", usecols=USE) for k in ('RF', 'GP')]
    d = pd.concat(parts, ignore_index=True)
    data[s] = d[d.feat_type == 'MFP']

fig, axes = plt.subplots(len(SPLITS), len(NEKS), figsize=(4.0 * len(NEKS), 4.3 * len(SPLITS)), sharex=True, sharey=True)
rows = []
for i, s in enumerate(SPLITS):
    for j, nek in enumerate(NEKS):
        ax = axes[i, j]
        d = data[s][data[s].NEK == nek]
        for strat, spec, col in MODELS:
            g = d[(d.strategy == strat) & (d.model_spec == spec)]
            if g.empty:
                continue
            y, p = g.true_label.values, g.pred_prob_class1.values
            fpr, tpr, _ = roc_curve(y, p)
            auc = roc_auc_score(y, p)
            gp = spec == 'GP_M'
            ax.plot(fpr, tpr, color=col, lw=1.6, ls='--' if gp else '-', alpha=.9,
                    label=f"{strat} {LABEL[spec]}")
            rows.append(dict(split=s, NEK=nek, model=f"{strat} {LABEL[spec]}", ROC_AUC=auc, n=len(g), actives=int(y.sum())))
        ax.plot([0, 1], [0, 1], color='gray', lw=0.8, ls=':')
        ref = d[(d.strategy == 'ORIG') & (d.model_spec == 'RF')]      # same compounds for every model
        n_act, n_all = int(ref.true_label.sum()), len(ref)
        ax.set_title(f"{nek}\n{s} (n={n_all}, actives={n_act})", fontsize=10)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect('equal')
        ax.grid(alpha=.25)
        if i == len(SPLITS) - 1:
            ax.set_xlabel("False positive rate")
        if j == 0:
            ax.set_ylabel("True positive rate")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=9, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.01))
fig.suptitle("Production models, MFP features (GP: Matern only): ROC on holdout (top) and external (bottom).  "
             "solid = RF family, dashed = GP-M; colour = strategy (blue/green = ORIG, orange = UNDER, pink = SMOTE)", fontsize=12, y=1.0)
fig.tight_layout(rect=[0, 0.04, 1, 0.98], h_pad=2.5)
fig.savefig(f"{OUT}/prod_roc_MFP_matern.png", dpi=110, bbox_inches="tight")
auc = pd.DataFrame(rows)
auc.to_csv(f"{OUT}/prod_roc_MFP_matern_auc.csv", index=False)
print(auc.pivot_table(index='model', columns=['split', 'NEK'], values='ROC_AUC').round(2).to_string())
print("\nmean over NEKs:")
print(auc.groupby(['split', 'model']).ROC_AUC.mean().unstack('split').round(3).to_string())
