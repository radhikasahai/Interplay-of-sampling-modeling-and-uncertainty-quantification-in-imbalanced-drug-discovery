"""Does the ADI add to the SD for error detection? Rank-average of the two scores vs each alone.

Error = prediction != true label. Groups: all predictions, predicted positives (errors are FPs), predicted negatives (errors
are FNs). Scores: SD (pred_prob_std_class1), ADI (ADdist; higher = farther from the training set), and the rank-average of the SD
with +ADI and with -ADI (the ADI sign differs between groups, so both are tried). Only cells with >= 10 errors and >= 10 correct
predictions are used. Output: outputs/sd_adi_combination.csv (per dataset x model x set x group) and a summary printed.
"""
from scipy.stats import rankdata, spearmanr

from common import *  # noqa: F401,F403

rows, arrays = [], []
for split in ['holdout', 'external']:
    d = load_preds(split)
    for (nek, model), g in d.groupby(['NEK', 'model']):
        for group, m in [('All', np.ones(len(g), bool)), ('Predicted positive', (g.prediction == 1).to_numpy()),
                         ('Predicted negative', (g.prediction == 0).to_numpy())]:
            x = g[m]
            err = (x.prediction != x.true_label).astype(int).to_numpy()
            if err.sum() < 10 or (1 - err).sum() < 10:
                continue
            sd, adi = x.pred_prob_std_class1.to_numpy(), x.ADdist.to_numpy()
            arrays.append((sd, adi, err))
            r_sd, r_adi = rankdata(sd) / len(x), rankdata(adi) / len(x)
            rows.append(dict(NEK=nek, model=model, set=split, group=group, n_err=int(err.sum()), n_ok=int((1 - err).sum()),
                             auc_sd=auc(err, sd), auc_adi=auc(err, adi), auc_combo_plus=auc(err, r_sd + r_adi),
                             auc_combo_minus=auc(err, r_sd - r_adi + 1), rho_sd_adi=spearmanr(sd, adi)[0]))
r = pd.DataFrame(rows)
# leave-one-dataset-out sign: from the same model, set and group in the other datasets
signs = []
for i, row in r.iterrows():
    others = r[(r.model == row.model) & (r.set == row.set) & (r.group == row.group) & (r.NEK != row.NEK)]
    signs.append(np.nan if len(others) == 0 else (1.0 if others.auc_adi.mean() >= 0.5 else -1.0))
r['lodo_sign'] = signs
lodo = []
for (sd, adi, err), sg in zip(arrays, signs):
    n = len(sd)
    lodo.append(np.nan if np.isnan(sg) else auc(err, rankdata(sd) / n + sg * rankdata(adi) / n))
r['auc_combo_lodo'] = lodo
r['best_single'] = r[['auc_sd', 'auc_adi']].max(axis=1)
r['best_single_either_sign'] = np.maximum(r.auc_sd, np.maximum(r.auc_adi, 1 - r.auc_adi))
r['best_combo_per_cell'] = r[['auc_combo_plus', 'auc_combo_minus']].max(axis=1)
r.round(4).to_csv(OUT / 'sd_adi_combination.csv', index=False)
pd.set_option('display.width', 200)
print(len(r), 'cells with >= 10 errors and >= 10 correct')
print(r.groupby(['set', 'group'])[['auc_sd', 'auc_adi', 'auc_combo_plus', 'auc_combo_minus', 'auc_combo_lodo', 'rho_sd_adi']].mean().round(2).to_string())
ok = r.dropna(subset=['auc_combo_lodo'])
print('\nrank-average minus SD alone (mean AUROC difference) and share of cells where the combination beats SD alone:')
for name, col, d in [('fixed +ADI', 'auc_combo_plus', r), ('fixed -ADI', 'auc_combo_minus', r),
                     ('leave-one-dataset-out sign', 'auc_combo_lodo', ok), ('per-cell best sign (biased)', 'best_combo_per_cell', r)]:
    print(f'  {name:30s} mean diff {float((d[col] - d.auc_sd).mean()):+.3f}   beats SD in {float((d[col] > d.auc_sd).mean()):.2f} of {len(d)} cells')
print('\nleave-one-dataset-out, by set and group (mean AUROC: SD, combination):')
print(ok.groupby(['set', 'group'])[['auc_sd', 'auc_combo_lodo']].mean().round(3).to_string())
