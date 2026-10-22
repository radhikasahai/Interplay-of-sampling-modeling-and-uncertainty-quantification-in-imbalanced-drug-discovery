"""Does adding a few labelled series compounds to the training data help the models with the series?

The series = external compounds with the anilino-pyrazolopyrimidine core (NEK9_inhibition: 54 compounds,
21 active). The 54 are split at random into an EVALUATION set (24) and a POOL (30); k compounds from the
pool (random, with their true labels, as if they had just been assayed) are added to the training data and
the model is retrained. Evaluated on the 24 evaluation compounds, so nothing evaluated was trained on:
  * within-series AUC (evaluation actives vs evaluation inactives)
  * percentile rank (1 = highest) among all external compounds except the added ones, of the evaluation
    series actives and of the evaluation series inactives
  * AUC over the whole external set (excluding the added compounds)
10 random splits; ORIG = all training compounds, UNDER = all actives + equally many random inactives (the
added compounds are always kept). RF (100 trees) and GP_M.
Run from the repo root:  .venv/bin/python plots/add_series_examples.py [NEK ...]
"""
import sys

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "main")
from GP_functions import gp_models  # noqa: E402

NEKS = sys.argv[1:] or ['NEK9_inhibition', 'NEK2_binding']
KS = [0, 2, 4, 8]
N_SPLITS = 10
QA = Chem.MolFromSmarts('c-[NX3;H1]-c1ncc2[#7]:[#7]:c(-a):c2n1')
QB = Chem.MolFromSmarts('c-[NX3;H1]-c1ncc2c(-a)[#7]:[#7]c2n1')
rows = []
for nek in NEKS:
    tr = pd.read_csv(f"datasets/ORIG/{nek}_MFP_ORIG.csv")
    tr = tr[tr.subset == 'train']
    fcols = [c for c in tr.columns if c.isdigit()]
    Xa, Xi = tr[tr.active == 1][fcols].values.astype(np.float32), tr[tr.active == 0][fcols].values.astype(np.float32)
    ext = pd.read_csv(f"datasets/0_external/{nek}_MFP_external.csv")
    Xe, ye = ext[fcols].values.astype(np.float32), ext.active.values
    ser = np.array([(lambda m: m.HasSubstructMatch(QA) or m.HasSubstructMatch(QB))(Chem.MolFromSmiles(s)) for s in ext.base_rdkit_smiles])
    sidx = np.flatnonzero(ser)
    print(f"{nek}: series {len(sidx)} compounds ({int(ye[sidx].sum())} active); training {len(Xa)} actives + {len(Xi)} inactives", flush=True)
    for sp in range(N_SPLITS):
        rng = np.random.default_rng(200 + sp)
        while True:                                                   # evaluation set needs both classes
            perm = rng.permutation(sidx)
            ev, pool = perm[:24], perm[24:]
            if 2 <= ye[ev].sum() <= 22:
                break
        for k in KS:
            add = pool[:k] if k else np.array([], dtype=int)
            keep_inact = rng.choice(len(Xi), len(Xa), replace=False)
            for strat in ('ORIG', 'UNDER'):
                Xin = Xi if strat == 'ORIG' else Xi[keep_inact]
                X = np.vstack([Xa, Xin, Xe[add]])
                y = np.r_[np.ones(len(Xa)), np.zeros(len(Xin)), ye[add]]
                for model in ('RF', 'GP_M'):
                    if k == 0 and strat == 'ORIG' and sp > 0:         # identical to split 0 apart from the evaluation set
                        pass
                    if model == 'RF':
                        s = RandomForestClassifier(n_estimators=100, bootstrap=True, random_state=42).fit(X, y).predict_proba(Xe)[:, 1]
                    else:
                        *_, tp = gp_models(torch.as_tensor(X), torch.as_tensor(y, dtype=torch.float32), torch.as_tensor(Xe),
                                           torch.as_tensor(ye, dtype=torch.float32), 'GP_M', n_iterations=300, n_samples=1024,
                                           random_state=42, score_train=False)
                        s = tp['pred_prob_class1']
                    mask = np.ones(len(ye), bool)
                    mask[add] = False
                    pr = np.full(len(ye), np.nan)
                    pr[mask] = pd.Series(s[mask]).rank(pct=True).values
                    ea, ei = ev[ye[ev] == 1], ev[ye[ev] == 0]
                    rows.append(dict(NEK=nek, split=sp, k=k, strategy=strat, model=model,
                                     n_added_actives=int(ye[add].sum()), series_AUC=roc_auc_score(ye[ev], s[ev]),
                                     rank_series_actives=np.median(pr[ea]), rank_series_inactives=np.median(pr[ei]),
                                     external_AUC=roc_auc_score(ye[mask], s[mask])))
        print(f"  split {sp} done", flush=True)
R = pd.DataFrame(rows)
R.to_csv("plots/model_agreement/add_series_examples.csv", index=False)
pd.set_option('display.width', 200)
for nek in NEKS:
    g = R[R.NEK == nek].groupby(['strategy', 'model', 'k'])[['n_added_actives', 'series_AUC', 'rank_series_actives', 'rank_series_inactives', 'external_AUC']].agg('mean').round(3)
    sd = R[R.NEK == nek].groupby(['strategy', 'model', 'k'])[['series_AUC', 'rank_series_actives', 'rank_series_inactives']].std().round(3).add_suffix('_sd')
    print(f"\n=== {nek}: mean over {N_SPLITS} splits (k = labelled series compounds added) ===")
    print(g.join(sd).to_string())
