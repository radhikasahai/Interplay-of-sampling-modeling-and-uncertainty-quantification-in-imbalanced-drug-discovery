# Per-NEK point estimates of active-only and all-compound ED (SD and margin), to check that the
# pooled differences hold NEK by NEK. No CIs here: holdout has 8-28 actives per NEK.
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

def auc(e, u):
    return roc_auc_score(e, u) if 0 < e.sum() < len(e) else np.nan

rows = []
for s in ['holdout', 'external']:
    d = pd.concat([pd.read_csv(f'paper_results/all_{m}_prod_{s}_preds.csv') for m in ['RF', 'GP']])
    for (nek, feat, st, spec), g in d.groupby(['NEK', 'feat_type', 'strategy', 'model_spec']):
        modes = {'0.5': (g.prediction, 0.5)}
        if st == 'ORIG':
            modes['cv'] = (g.prediction_cv, g.threshold_cv)
        for t, (pred, thr) in modes.items():
            err = (pred != g.true_label).astype(int).values
            act = (g.true_label == 1).values
            sd, mg = g.pred_prob_std_class1.values, -(g.pred_prob_class1 - thr).abs().values
            rows.append(dict(set=s, NEK=nek, model=f'{feat}_{st}_{spec}', thr=t,
                             ed_sd_all=auc(err, sd), ed_sd_active=auc(err[act], sd[act]),
                             ed_margin_active=auc(err[act], mg[act])))
pd.DataFrame(rows).round(3).to_csv('paper_results/uq_threshold/ed_threshold_per_nek.csv', index=False)
