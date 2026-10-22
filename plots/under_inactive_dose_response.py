"""Do the extra inactives explain why ORIG ranks the UNDER-specific misses higher?

Train on all training actives plus r inactives per active (r = 1 is UNDER, r = all is ORIG), with 5
random draws of inactives for each r < all, and score the external set. Reports threshold-free quantities:
external AUC, and the percentile rank (1.0 = highest score) of (a) the actives the prod UNDER models
miss but the ORIG models catch ("the 12") and (b) the other external actives.
NEK2_binding and NEK9_inhibition; RF (100 trees) and GP_M. Scratch experiment, writes only a CSV.
Run from the repo root:  .venv/bin/python plots/under_inactive_dose_response.py
"""
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "main")
from GP_functions import gp_models  # noqa: E402

NEKS = ['NEK2_binding', 'NEK9_inhibition']
RATIOS = [1, 2, 5, 10, 'all']
N_DRAWS = 5
cols = ['NEK', 'compound_id', 'feat_type', 'strategy', 'model_spec', 'true_label', 'prediction_cv']
prod = pd.concat([pd.read_csv(f"results/all_{f}_prod_external_preds.csv", usecols=cols) for f in ('RF', 'GP')])
prod = prod[prod.feat_type == 'MFP'].copy()
prod['config'] = prod.model_spec + '-' + prod.strategy
rows = []
for nek in NEKS:
    p = prod[(prod.NEK == nek) & (prod.true_label == 1)].pivot_table(index='compound_id', columns='config', values='prediction_cv')
    sel = set(p[(p['RF-ORIG'] == 1) & (p['GP_M-ORIG'] == 1) & ((p['RF-UNDER'] == 0) | (p['GP_M-UNDER'] == 0))].index)
    tr = pd.read_csv(f"datasets/ORIG/{nek}_MFP_ORIG.csv")
    tr = tr[tr.subset == 'train']
    fcols = [c for c in tr.columns if c.isdigit()]
    Xa, Xi = tr[tr.active == 1][fcols].values.astype(np.float32), tr[tr.active == 0][fcols].values.astype(np.float32)
    ext = pd.read_csv(f"datasets/0_external/{nek}_MFP_external.csv")
    Xe, ye, ids = ext[fcols].values.astype(np.float32), ext.active.values, ext.compound_id.values
    is_sel = np.array([i in sel for i in ids])
    print(f"{nek}: {len(Xa)} actives, {len(Xi)} inactives in training; {int(is_sel.sum())} UNDER-specific misses", flush=True)
    for r in RATIOS:
        draws = [0] if r == 'all' else range(N_DRAWS)
        for dr in draws:
            rng = np.random.default_rng(100 + dr)
            n_in = len(Xi) if r == 'all' else min(len(Xi), r * len(Xa))
            idx = np.arange(len(Xi)) if r == 'all' else rng.choice(len(Xi), n_in, replace=False)
            X = np.vstack([Xa, Xi[idx]])
            y = np.r_[np.ones(len(Xa)), np.zeros(n_in)]
            for model in ('RF', 'GP_M'):
                if model == 'RF':
                    s = RandomForestClassifier(n_estimators=100, bootstrap=True, random_state=42).fit(X, y).predict_proba(Xe)[:, 1]
                else:
                    *_, test_preds = gp_models(torch.as_tensor(X), torch.as_tensor(y, dtype=torch.float32),
                                               torch.as_tensor(Xe), torch.as_tensor(ye, dtype=torch.float32),
                                               'GP_M', n_iterations=300, n_samples=1024, random_state=42, score_train=False)
                    s = test_preds['pred_prob_class1']
                pr = pd.Series(s).rank(pct=True).values
                rows.append(dict(NEK=nek, model=model, ratio=str(r), draw=dr, n_inactives=n_in,
                                 AUC=roc_auc_score(ye, s), rank_12=np.median(pr[is_sel]),
                                 rank_other_actives=np.median(pr[(ye == 1) & ~is_sel]), rank_inactives=np.median(pr[ye == 0])))
            print(f"  r={r} draw {dr} done", flush=True)
R = pd.DataFrame(rows)
R.to_csv("plots/model_agreement/under_inactive_dose_response.csv", index=False)
pd.set_option('display.width', 200)
for nek in NEKS:
    t = (R[R.NEK == nek].groupby(['model', 'ratio'], sort=False)[['n_inactives', 'AUC', 'rank_12', 'rank_other_actives']].mean().round(3))
    print(f"\n=== {nek}: mean over draws (ratio = inactives per active; 'all' = ORIG) ===")
    print(t.to_string())
