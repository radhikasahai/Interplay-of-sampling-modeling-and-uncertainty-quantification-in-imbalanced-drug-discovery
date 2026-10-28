# UQ metrics for ORIG models at the CV-tuned threshold (prediction_cv) vs the default 0.5, and vs
# UNDER/SMOTE at 0.5. Moving the threshold changes which compounds are errors but not the scores
# (p, SD, entropy, ADdist). ED-AUROC = AUROC of a score for separating errors from correct calls.
# Bootstrap resamples compounds by base_rdkit_smiles across the six NEKs (as in ed-active-only/
# cluster_bootstrap.py); comparisons are paired: the same draw is used for both models.
import sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
rng = np.random.default_rng(0)
key = ['NEK', 'compound_id']

def auc(e, u):
    return roc_auc_score(e, u) if 0 < e.sum() < len(e) else np.nan

def load(s):
    d = pd.concat([pd.read_csv(f'paper_results/all_{m}_prod_{s}_preds.csv') for m in ['RF', 'GP']])
    d['m'] = d.feat_type + '_' + d.strategy + '_' + d.model_spec
    return d

def variants(d):
    # one frame per (model, threshold mode), indexed by compound, with err and the scores
    out = {}
    for m, g in d.groupby('m'):
        g = g.set_index(key).sort_index()
        modes = {'0.5': (g.prediction, 0.5)}
        if g.strategy.iloc[0] == 'ORIG':
            modes['cv'] = (g.prediction_cv, g.threshold_cv)
        for t, (pred, thr) in modes.items():
            out[(m, t)] = pd.DataFrame(dict(
                y=g.true_label.astype(int), pred=pred.astype(int),
                err=(pred != g.true_label).astype(int),
                sd=g.pred_prob_std_class1, ent=g.pred_entropy, ad=g.ADdist,
                # distance to the threshold actually used, on the probability scale; small = near boundary
                margin=-(g.pred_prob_class1 - thr).abs(), smiles=g.base_rdkit_smiles, p=g.pred_prob_class1))
    return out

subsets = {
    'all': lambda v: np.ones(len(v), bool),
    'active': lambda v: (v.y == 1).values,
    'pred_inactive': lambda v: (v.pred == 0).values,
    'pred_active': lambda v: (v.pred == 1).values,
}
scores = ['sd', 'ent', 'ad', 'margin']

def ed(v, mask, idx=None):
    vv = v[mask] if idx is None else v.iloc[idx][mask[idx]]
    e = vv.err.values
    return {s: auc(e, vv[s].values) for s in scores}

rows, diffs = [], []
for s in ['holdout', 'external']:
    V = variants(load(s))
    any_v = next(iter(V.values()))
    groups = list(pd.Series(range(len(any_v)), index=any_v.smiles.values).groupby(level=0).indices.values())
    draws = [np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]) for _ in range(B)]
    for (m, t), v in V.items():
        assert (v.index == any_v.index).all()
        for sub, f in subsets.items():
            mask = f(v)
            est = ed(v, mask)
            bs = pd.DataFrame([ed(v, mask, i) for i in draws])
            r = dict(set=s, model=m, thr=t, subset=sub, n=int(mask.sum()), n_err=int(v.err[mask].sum()),
                     recall=round(((v.pred == 1) & (v.y == 1)).sum() / (v.y == 1).sum(), 3))
            for sc in scores:
                lo, hi = np.nanpercentile(bs[sc], [2.5, 97.5]) if bs[sc].notna().sum() > 50 else (np.nan, np.nan)
                r.update({f'ed_{sc}': round(est[sc], 3), f'{sc}_lo': round(lo, 3), f'{sc}_hi': round(hi, 3)})
            rows.append(r)
        if t == 'cv':
            # how SD lines up with the decision boundary: SD vs distance to 0.5 and to the threshold used
            rows[-1]['rho_sd_vs_dist05'] = rows[-1]['rho_sd_vs_distthr'] = None
    # paired differences: ORIG@cv minus each comparator, on the same draws and subset definition per model
    for (m, t), v in V.items():
        if t != 'cv':
            continue
        feat, _, spec = m.split('_', 2)
        comps = [(m, '0.5')] + [(f'{feat}_{st}_{spec}', '0.5') for st in ['UNDER', 'SMOTE'] if (f'{feat}_{st}_{spec}', '0.5') in V]
        for c in comps:
            w = V[c]
            for sub, f in subsets.items():
                ma, mb = f(v), f(w)
                a, b = ed(v, ma), ed(w, mb)
                bs = [(lambda x, y: {sc: x[sc] - y[sc] for sc in scores})(ed(v, ma, i), ed(w, mb, i)) for i in draws]
                bs = pd.DataFrame(bs)
                r = dict(set=s, model=m, vs=f'{c[0]}@{c[1]}', subset=sub)
                for sc in ['sd', 'margin', 'ad']:
                    lo, hi = np.nanpercentile(bs[sc], [2.5, 97.5]) if bs[sc].notna().sum() > 50 else (np.nan, np.nan)
                    r.update({f'd_{sc}': round(a[sc] - b[sc], 3), f'd_{sc}_lo': round(lo, 3), f'd_{sc}_hi': round(hi, 3)})
                diffs.append(r)

r = pd.DataFrame(rows).drop(columns=['rho_sd_vs_dist05', 'rho_sd_vs_distthr'], errors='ignore')
r.to_csv('paper_results/uq_threshold/ed_threshold.csv', index=False)
pd.DataFrame(diffs).to_csv('paper_results/uq_threshold/ed_threshold_paired_diffs.csv', index=False)

# SD vs boundary alignment, per model and NEK (scores only, so one row per model)
al = []
for s in ['holdout', 'external']:
    d = load(s)
    for (m, nek), g in d[d.strategy == 'ORIG'].groupby(['m', 'NEK']):
        p, sd, t = g.pred_prob_class1, g.pred_prob_std_class1, g.threshold_cv.iloc[0]
        al.append(dict(set=s, model=m, NEK=nek, threshold_cv=round(t, 4),
                       rho_sd_vs_dist05=round(spearmanr(sd, (p - 0.5).abs())[0], 3),
                       rho_sd_vs_distthr=round(spearmanr(sd, (p - t).abs())[0], 3),
                       frac_above_thr=round((p >= t).mean(), 3)))
pd.DataFrame(al).to_csv('paper_results/uq_threshold/sd_boundary_alignment.csv', index=False)
