"""Are the UNDER-specific misses systematic? Score the external set with all 50 k-fold fits
(10 repeats x 5 folds) of RF and GP_M, ORIG and UNDER, for NEK2_binding and NEK9_inhibition.

Each UNDER fit trains on a different random sample of inactives (the training fold changes with the
repeat and fold), so this separates "the UNDER recipe misses these compounds" from "the particular
sample behind the prod UNDER model happened to miss them". A call is positive when the score exceeds
that configuration's k-fold CV threshold (median over the 10 repeats).
Run from the repo root:  .venv/bin/python plots/under_models_kfold_external.py
"""
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "main")
from GP_functions import Trainer  # noqa: E402

NEKS = ['NEK2_binding', 'NEK9_inhibition']
CFG = {'RF-ORIG': ('RF', 'ORIG'), 'RF-UNDER': ('RF', 'UNDER'), 'GP_M-ORIG': ('GP_M', 'ORIG'), 'GP_M-UNDER': ('GP_M', 'UNDER')}
thr = {f: pd.read_csv(f"results/{f}_kfold_thresholds.csv") for f in ('RF', 'GP')}


def cv_threshold(nek, spec, strat):
    t = thr['RF' if spec == 'RF' else 'GP']
    t = t[(t.NEK == nek) & (t.feat_type == 'MFP') & (t.model_spec == spec) & (t.strategy == strat) & (t.criterion == 'balanced_accuracy')]
    return float(t.threshold.iloc[0])


def scores(nek, spec, strat, X):
    out = []
    for it in range(10):
        for fold in range(1, 6):
            root = f"models/{nek}_MFP_{strat}_{fold}_it{it}_{spec}"
            with open(root + ".pkl", 'rb') as f:
                m = pickle.load(f)
            if spec == 'RF':
                out.append(m.predict_proba(X)[:, 1])
            else:
                with open(root + "_likelihood.pkl", 'rb') as f:
                    lik = pickle.load(f)
                _, pr, _, _, _ = Trainer(m, lik, 300).predict(torch.as_tensor(X, dtype=torch.float32), n_samples=4096, mc_seed=42)
                out.append(pr[1].numpy())
    return np.array(out)                                     # (50, n_compounds)


prod = pd.concat([pd.read_csv(f"results/all_{f}_prod_external_preds.csv", usecols=['NEK', 'compound_id', 'feat_type', 'strategy', 'model_spec', 'true_label', 'prediction_cv'])
                  for f in ('RF', 'GP')])
prod = prod[prod.feat_type == 'MFP']
prod['config'] = prod.model_spec + '-' + prod.strategy
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for r, nek in enumerate(NEKS):
    ext = pd.read_csv(f"datasets/0_external/{nek}_MFP_external.csv")
    fcols = [c for c in ext.columns if c.isdigit()]
    X, y = ext[fcols].values.astype(np.float32), ext.active.values
    ids = ext.compound_id.values
    calls = {}
    for name, (spec, strat) in CFG.items():
        s = scores(nek, spec, strat, X)
        calls[name] = s > cv_threshold(nek, spec, strat)
        print(f"{nek} {name}: done", flush=True)
    act = y == 1
    rate = pd.DataFrame({k: v[:, act].mean(0) for k, v in calls.items()}, index=ids[act])       # share of the 50 fits catching each active
    recall_per_fit = pd.DataFrame({k: v[:, act].mean(1) for k, v in calls.items()})
    # the prod-model UNDER-specific misses for this NEK
    p = prod[(prod.NEK == nek) & (prod.true_label == 1)].pivot_table(index='compound_id', columns='config', values='prediction_cv')
    p = p.reindex(ids[act])
    sel = (p['RF-ORIG'] == 1) & (p['GP_M-ORIG'] == 1) & ((p['RF-UNDER'] == 0) | (p['GP_M-UNDER'] == 0))
    print(f"\n=== {nek}: {act.sum()} external actives; {sel.sum()} are the prod UNDER-specific misses ===")
    print("Recall on the external actives, per fit (mean +/- sd over the 50 fits):")
    print(recall_per_fit.agg(['mean', 'std', 'min', 'max']).round(3).to_string())
    print("\nShare of the 50 fits that catch each compound (mean over compounds):")
    print(pd.DataFrame({'UNDER-specific misses': rate[sel.values].mean(), 'other actives': rate[~sel.values].mean()}).round(2).to_string())
    print("\nFor the UNDER-specific misses: how many of the 12 are caught by fewer than 20% of UNDER fits (RF / GP):",
          int((rate[sel.values]['RF-UNDER'] < .2).sum()), "/", int((rate[sel.values]['GP_M-UNDER'] < .2).sum()),
          "| caught by more than 80% of UNDER fits:", int((rate[sel.values]['RF-UNDER'] > .8).sum()), "/", int((rate[sel.values]['GP_M-UNDER'] > .8).sum()), "\n")
    rate[sel.values].round(2).to_csv(f"plots/model_agreement/under_kfold_catch_rates_{nek}.csv")
    ax = axes[r, 0]
    ax.boxplot([recall_per_fit[k] for k in CFG], tick_labels=list(CFG))
    ax.set_title(f"{nek}: recall on external actives across the 50 k-fold fits", fontsize=10)
    ax.set_ylabel('recall')
    ax2 = axes[r, 1]
    sub = rate[sel.values][list(CFG)]
    im = ax2.imshow(sub.values, vmin=0, vmax=1, cmap='viridis', aspect='auto')
    ax2.set_xticks(range(4), list(CFG), fontsize=8)
    ax2.set_yticks(range(len(sub)), sub.index, fontsize=7)
    for (i, j), v in np.ndenumerate(sub.values):
        ax2.text(j, i, f"{v:.2f}", ha='center', va='center', color='w' if v < .6 else 'k', fontsize=7)
    ax2.set_title(f"{nek}: share of the 50 fits that catch each UNDER-specific miss", fontsize=10)
    fig.colorbar(im, ax=ax2, fraction=.046)
fig.tight_layout()
fig.savefig("plots/model_agreement/under_kfold_external.png", dpi=110)
