# Per-compound checks for GP (and RF for contrast):
#  rho_sd_pq   Spearman(prob SD, sqrt(p(1-p)))  -> how much of SD is just a function of p
#  rho_ad_sd   Spearman(ADdist, prob SD)          (per dataset, then median/min/max; plus pooled)
#  rho_ad_pq   Spearman(ADdist, sqrt(p(1-p)))     -> distance signal already in p?
#  rho_ad_sdres Spearman(ADdist, rank(SD) - rank(sqrt(p(1-p))))  -> distance signal in SD beyond p
#  Among predicted actives (the set you'd pick to test): ED-AUROC of SD vs of 1-p (ranking by p).
import numpy as np, pandas as pd
from per_dataset import load, auc
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_OUT = _HERE / 'outputs'
_OUT.mkdir(exist_ok=True)

def sp(a, b):
    return pd.Series(np.asarray(a)).rank().corr(pd.Series(np.asarray(b)).rank())

rows = []
for s in ['holdout', 'external']:
    d = load(s)
    d['err'] = (d.prediction != d.true_label).astype(int)
    p = d.pred_prob_class1
    d['pq'] = np.sqrt(p * (1 - p))
    for m, g in d.groupby('m'):
        per = {k: [] for k in ['sd_pq', 'ad_sd', 'ad_pq', 'ad_sdres']}
        for _, gg in g.groupby('NEK'):
            res = gg.pred_prob_std_class1.rank(pct=True) - gg.pq.rank(pct=True)
            per['sd_pq'].append(sp(gg.pred_prob_std_class1, gg.pq))
            per['ad_sd'].append(sp(gg.ADdist, gg.pred_prob_std_class1))
            per['ad_pq'].append(sp(gg.ADdist, gg.pq))
            per['ad_sdres'].append(sp(gg.ADdist, res))
        pa = g[g.prediction == 1]
        row = dict(set=s, model=m)
        for k, v in per.items():
            row[f'{k}_med'] = round(np.nanmedian(v), 2)
            row[f'{k}_rng'] = f'{np.nanmin(v):.2f}..{np.nanmax(v):.2f}'
        row['ad_sd_pooled'] = round(sp(g.ADdist, g.pred_prob_std_class1), 2)
        row['n_pred_act'] = len(pa)
        row['ed_predact_sd'] = round(auc(pa.err, pa.pred_prob_std_class1), 3) if len(pa) else np.nan
        row['ed_predact_1minusp'] = round(auc(pa.err, 1 - pa.pred_prob_class1), 3) if len(pa) else np.nan
        rows.append(row)
r = pd.DataFrame(rows)
r.to_csv(_OUT / 'gp_sd_vs_p_addist.csv', index=False)
pd.set_option('display.width', 300)
print(r.to_string(index=False))
