# Pooled ED-AUROC per model with a bootstrap that resamples compounds (by base_rdkit_smiles),
# so a compound shared across datasets (e.g. NEK2/NEK9 binding + inhibition external actives)
# is drawn or dropped as a unit. Subsets: active-only (FN vs TP), all, predicted inactive
# (FN vs TN) and predicted active (FP vs TP). The last two need no true labels to apply.
import sys
import numpy as np, pandas as pd
from per_dataset import load, auc
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_OUT = _HERE / 'outputs'
_OUT.mkdir(exist_ok=True)

B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
rng = np.random.default_rng(0)
subsets = {
    'active': lambda g: g[g.true_label == 1],
    'all': lambda g: g,
    'pred_inactive': lambda g: g[g.prediction == 0],
    'pred_active': lambda g: g[g.prediction == 1],
}
rows = []
for s in ['holdout', 'external']:
    d = load(s)
    d['err'] = (d.prediction != d.true_label).astype(int)
    for m, g in d.groupby('m'):
        for sub, f in subsets.items():
            gg = f(g).reset_index(drop=True)
            if len(gg) == 0:
                continue
            e = gg.err.values; u = gg.pred_prob_std_class1.values
            est = auc(e, u)
            groups = list(gg.groupby('base_rdkit_smiles').indices.values())
            bs = []
            for _ in range(B):
                pick = rng.integers(0, len(groups), len(groups))
                i = np.concatenate([groups[k] for k in pick])
                bs.append(auc(e[i], u[i]))
            bs = np.array(bs); bs = bs[~np.isnan(bs)]
            lo, hi = np.percentile(bs, [2.5, 97.5]) if len(bs) > 50 else (np.nan, np.nan)
            rows.append(dict(set=s, model=m, subset=sub, n=len(e), n_cpds=len(groups), n_err=int(e.sum()),
                             ed=round(est, 3), lo=round(lo, 3), hi=round(hi, 3)))
r = pd.DataFrame(rows)
r.to_csv(_OUT / 'ed_cluster_bootstrap.csv', index=False)
pd.set_option('display.width', 250)
for s in ['holdout', 'external']:
    for sub in subsets:
        print(f'\n== {s} / {sub}')
        print(r[(r.set == s) & (r.subset == sub)].drop(columns=['set', 'subset']).to_string(index=False))
