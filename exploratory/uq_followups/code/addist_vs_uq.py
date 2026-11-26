# Does the applicability-domain distance (ADdist) carry error-detection signal beyond model UQ?
# Per model, pooled over the six datasets and per dataset: Spearman(ADdist, prob SD), ED-AUROC of
# SD alone, ADdist alone, and a simple combination (mean of within-dataset percentile ranks).
import numpy as np, pandas as pd
from per_dataset import load, auc
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_OUT = _HERE / 'outputs'
_OUT.mkdir(exist_ok=True)

rows = []
for s in ['holdout', 'external']:
    d = load(s)
    d['err'] = (d.prediction != d.true_label).astype(int)
    d['r_sd'] = d.groupby(['NEK', 'm']).pred_prob_std_class1.rank(pct=True)
    d['r_ad'] = d.groupby(['NEK', 'm']).ADdist.rank(pct=True)
    d['combo'] = (d.r_sd + d.r_ad) / 2
    for m, g in d.groupby('m'):
        per = [gg[['ADdist', 'pred_prob_std_class1']].corr(method='spearman').iloc[0, 1] for _, gg in g.groupby('NEK')]
        rows.append(dict(set=s, model=m,
                         rho_median=round(np.nanmedian(per), 2), rho_min=round(np.nanmin(per), 2), rho_max=round(np.nanmax(per), 2),
                         ed_sd=round(auc(g.err, g.r_sd), 3), ed_ad=round(auc(g.err, g.r_ad), 3), ed_combo=round(auc(g.err, g.combo), 3)))
r = pd.DataFrame(rows)
r.to_csv(_OUT / 'addist_vs_uq.csv', index=False)
pd.set_option('display.width', 250)
print(r.to_string(index=False))
