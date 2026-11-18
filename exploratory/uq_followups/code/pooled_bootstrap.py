import numpy as np
from per_dataset import load, auc

rng = np.random.default_rng(0)
for s in ['holdout', 'external']:
    d = load(s)
    a = d[d.true_label == 1].copy()
    a['err'] = (a.prediction != a.true_label).astype(int)
    print('==', s)
    for m, g in a.groupby('m'):
        e = g.err.values; u = g.pred_prob_std_class1.values
        est = auc(e, u)
        bs = []
        for _ in range(1000):
            i = rng.integers(0, len(e), len(e))
            bs.append(auc(e[i], u[i]))
        bs = np.array(bs); bs = bs[~np.isnan(bs)]
        lo, hi = np.percentile(bs, [2.5, 97.5]) if len(bs) else (np.nan, np.nan)
        print(f"{m:15s} errors {e.sum():3d}/{len(e):3d}  ED {est:.2f}  95% CI {lo:.2f}-{hi:.2f}")
