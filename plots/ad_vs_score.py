"""ADdist (applicability-domain distance) vs the model's predicted probability.

One figure per split (holdout, external), one panel per MFP prod model, all six
NEKs pooled (ADdist is standardised per model/training set, so it can be
pooled within a model). Grey = inactive, red = active; dashed line = the
CV threshold (mean over NEKs). Linear 0-1 score axis, and one common ADdist
range in every panel of both figures so holdout and external can be compared.
Run from the repo root:  .venv/bin/python plots/ad_vs_score.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

cols = ['NEK', 'feat_type', 'strategy', 'model_spec', 'true_label', 'pred_prob_class1', 'ADdist', 'threshold_cv']
order = ['RF-ORIG', 'RF_W-ORIG', 'BRF-ORIG', 'BRF_W-ORIG', 'RF-UNDER', 'RF-SMOTE', 'GP_M-ORIG', 'GP_M-UNDER', 'GP_M-SMOTE']
data = {}
for split in ('holdout', 'external'):
    d = pd.concat([pd.read_csv(f"results/all_{f}_prod_{split}_preds.csv", usecols=cols) for f in ('RF', 'GP')])
    d = d[d.feat_type == 'MFP'].copy()
    d['model'] = d.model_spec + '-' + d.strategy
    data[split] = d
YMAX = max(d.ADdist.max() for d in data.values()) * 1.03
for split, d in data.items():
    fig, axes = plt.subplots(3, 3, figsize=(15, 12.5))
    for ax, m in zip(axes.ravel(), order):
        g = d[d.model == m]
        ina, act = g[g.true_label == 0], g[g.true_label == 1]
        ax.scatter(ina.pred_prob_class1, ina.ADdist, s=7, c='#9a9a9a', alpha=.35, linewidths=0, label=f'inactive (n={len(ina)})')
        ax.scatter(act.pred_prob_class1, act.ADdist, s=18, c='#d62728', alpha=.75, linewidths=0, label=f'active (n={len(act)})')
        ax.axvline(g.groupby('NEK').threshold_cv.first().mean(), c='k', ls='--', lw=1, label='CV threshold (mean)')
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.1, YMAX)
        rho = spearmanr(g.pred_prob_class1, g.ADdist)[0]
        ax.set_title(f"{m}   (Spearman {rho:+.2f})", fontsize=10)
        ax.set_xlabel('predicted probability of active', fontsize=8)
        ax.set_ylabel('ADdist (higher = further from training)', fontsize=8)
        ax.grid(alpha=.25)
    axes[0, 0].legend(fontsize=7, loc='upper right')
    fig.suptitle(f"ADdist vs predicted probability - {split}, MFP models, all NEKs pooled", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"plots/model_agreement/ad_vs_score_{split}.png", dpi=110)
    print("wrote", f"plots/model_agreement/ad_vs_score_{split}.png")
