"""Spearman correlations between SD (pred_prob_std_class1), P (pred_prob_class1) and ADI (ADdist), per dataset x model x set.
Uses only the tracked paper_results preds, so it is cheap. Writes outputs/sd_p_adi_correlations.csv and prints means by strategy."""
import pandas as pd
from common import OUT, load_preds, NEKS

rows = []
for split in ['holdout', 'external']:
    d = load_preds(split)
    gcols = ['NEK', 'model']
    for k, g in d.groupby(gcols):
        rows.append(dict(zip(gcols, k if isinstance(k, tuple) else (k,)), set=split, n=len(g),
                         rho_sd_p=g['pred_prob_std_class1'].corr(g['pred_prob_class1'], method='spearman'),
                         rho_sd_adi=g['pred_prob_std_class1'].corr(g['ADdist'], method='spearman'),
                         rho_p_adi=g['pred_prob_class1'].corr(g['ADdist'], method='spearman')))
df = pd.DataFrame(rows)
df['strategy'] = df.model.str.split().str[0]
df.round(3).to_csv(OUT / 'sd_p_adi_correlations.csv', index=False)
print(df.groupby(['set', 'strategy'])[['rho_sd_p', 'rho_sd_adi', 'rho_p_adi']].mean().round(2))
