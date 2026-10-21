"""Which models are best, and can they be told apart?  (MFP and MOE features)

A. Operating at a fixed recall (100%, and 95/90% for context): the threshold is
   chosen on the k-fold out-of-fold (OOF) predictions with
   threshold_utils.select_threshold(criterion='target_recall'), median over the
   10 repeats, then applied unchanged to holdout and external.
B. Threshold-free ranking quality (ROC AUC, average precision, and recall within
   the top 5/10/20% of the ranking) with paired
   bootstrap confidence intervals over compounds: every model is scored on the
   SAME resampled compounds, per NEK, then averaged over the six NEKs.
C. Does sampling matter? Paired bootstrap differences ORIG vs UNDER vs SMOTE.
D. Noise floor: spread of the OOF AUC across the 10 repeats.
E. Do MOE features do better than MFP? Paired bootstrap difference MFP - MOE
   for every model/strategy (all six NEKs; holdout and external).

Extra GP k-fold runs (GP_RBF, GP on MOE) are read from results/extra_gp_kfold/
if present. GP_RBF and GP-on-MOE exist for OOF only (prod GP is MFP + GP_M).
noBstrp_Under_RF is excluded.

Run from the repo root:  .venv/bin/python plots/compare_model_performance.py
"""
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "main")
from threshold_utils import select_threshold  # noqa: E402

RES, OUT = "results", "plots/model_agreement"
os.makedirs(OUT, exist_ok=True)
NEKS = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
SPLITS = ['holdout', 'external']
B_OOF, B_PROD = 300, 1000
rng = np.random.default_rng(0)
pd.set_option('display.width', 250)
USE = ['NEK', 'compound_id', 'feat_type', 'strategy', 'model_spec', 'true_label', 'pred_prob_class1']
# RF_W under SMOTE/UNDER is identical to RF (classes already balanced); noBstrp is excluded by request
SKIP = {'RF_W-SMOTE', 'RF_W-UNDER', 'noBstrp_Under_RF-ORIG'}


# MOE GP_RBF-UNDER failed to train on 5 of 6 NEKs (lengthscale stuck at its 0.693 initial value,
# noise ~3.9, 84-96% of labels within MC noise, AUC ~0.5): an optimisation failure, not a performance result.
FAILED = {('MOE', 'GP_RBF-UNDER')}


def cfg(d):
    d['spec'] = d.model_spec + '-' + d.strategy
    d = d[~d.spec.isin(SKIP)].copy()
    d['config'] = d.feat_type + ' ' + d.spec
    d = d[~d.apply(lambda r: (r.feat_type, r.spec) in FAILED, axis=1)]
    return d


# ------------------------------------------------------------------ data
oof_parts = [cfg(pd.read_csv(f"{RES}/all_{f}_kfold_val_preds.csv", usecols=USE + ['iteration'])) for f in ('RF', 'GP')]
extra = sorted(glob.glob(f"{RES}/extra_gp_kfold/*preds.csv"))
for f in extra:
    oof_parts.append(cfg(pd.read_csv(f, usecols=USE + ['iteration'])))
print("extra GP k-fold files:", [os.path.basename(f) for f in extra] or "none yet")
oof = pd.concat(oof_parts, ignore_index=True)
prod = {s: pd.concat([cfg(pd.read_csv(f"{RES}/all_{f}_prod_{s}_preds.csv", usecols=USE)) for f in ('RF', 'GP')],
                     ignore_index=True) for s in SPLITS}
oof_cfgs = sorted(oof.config.unique())
print("OOF configs:", len(oof_cfgs), "| holdout:", prod['holdout'].config.nunique(), "| external:", prod['external'].config.nunique(), "\n")


def arrays(df, cfgs, iter_col=None):
    out = {}
    for nek in NEKS:
        d = df[df.NEK == nek]
        ids = np.sort(d.compound_id.unique())
        y = d.drop_duplicates('compound_id').set_index('compound_id').loc[ids, 'true_label'].values.astype(int)
        S = {}
        for c in cfgs:
            dc = d[d.config == c]
            if dc.empty:
                continue
            if iter_col:
                S[c] = dc.pivot(index='iteration', columns='compound_id', values='pred_prob_class1')[ids].values
            else:
                S[c] = dc.set_index('compound_id').loc[ids, 'pred_prob_class1'].values[None, :]
        out[nek] = (y, S)
    return out


OOF = arrays(oof, oof_cfgs, iter_col=True)
PROD = {s: arrays(prod[s], sorted(prod[s].config.unique())) for s in SPLITS}


TOP = (0.05, 0.10, 0.20)
MN = ['AUC', 'AP', 'R@5%', 'R@10%', 'R@20%']


def recall_top(y, s):
    """Fraction of the actives found in the top 5/10/20% of the ranking (ties split proportionally)."""
    n, P = len(s), y.sum()
    ss = np.sort(s)[::-1]
    out = []
    for f in TOP:
        m = int(np.ceil(f * n))
        cut = ss[m - 1]
        gt, tie = s > cut, s == cut
        credit = y[gt].sum() + y[tie].sum() * (m - gt.sum()) / tie.sum()
        out.append(credit / P)
    return out


def auc_ap(y, s):
    order = np.argsort(-s, kind='mergesort')
    ss, yy = s[order], y[order]
    n = len(s)
    idx = np.r_[np.flatnonzero(np.diff(ss)), n - 1]
    tps = np.cumsum(yy)[idx]
    fps = 1 + idx - tps
    P, N = tps[-1], fps[-1]
    prec, rec = tps / (tps + fps), tps / P
    ap = np.sum(np.diff(np.r_[0.0, rec]) * prec)
    return np.array([np.trapezoid(np.r_[0.0, tps / P], np.r_[0.0, fps / N]), ap] + recall_top(y, s))


def metric_means(y, S, idx=None):
    out = {}
    for c, P in S.items():
        yy = y if idx is None else y[idx]
        out[c] = np.array([auc_ap(yy, p if idx is None else p[idx]) for p in P]).mean(0)
    return out


def bootstrap(data, B):
    cfgs = sorted({c for _, S in data.values() for c in S})
    n_nek = {c: sum(c in S for _, S in data.values()) for c in cfgs}
    obs = {c: np.zeros(len(MN)) for c in cfgs}
    for nek, (y, S) in data.items():
        for c, v in metric_means(y, S).items():
            obs[c] += v / n_nek[c]
    draws = {c: np.zeros((B, len(MN))) for c in cfgs}
    for b in range(B):
        for nek, (y, S) in data.items():
            idx = rng.integers(0, len(y), len(y))
            while y[idx].sum() == 0:
                idx = rng.integers(0, len(y), len(y))
            for c, v in metric_means(y, S, idx).items():
                draws[c][b] += v / n_nek[c]
    return obs, draws


# ======================================================== A. fixed recall
print("=" * 100, "\nA. Threshold for a target recall chosen on the OOF predictions, applied to holdout / external\n")
rows = []
for R in (1.0, 0.95, 0.90):
    for nek in NEKS:
        y, S = OOF[nek]
        for c in oof_cfgs:
            P = S[c]
            ts = np.array([select_threshold(y, p, 'target_recall', target_recall=R) for p in P])
            t = float(np.median(ts))
            pr, ppr = [], []
            for p, ti in zip(P, ts):
                pos = p > ti
                pr.append(y[pos].mean() if pos.any() else np.nan)
                ppr.append(pos.mean())
            rec = dict(target_recall=R, NEK=nek, config=c, threshold=t, prevalence=y.mean(),
                       oof_precision=np.nanmean(pr), oof_flagged=np.mean(ppr))
            for s in SPLITS:
                if nek in PROD[s] and c in PROD[s][nek][1]:
                    yy, SS = PROD[s][nek]
                    pos = SS[c][0] > t
                    rec[f'{s}_recall'] = (pos & (yy == 1)).sum() / yy.sum()
                    rec[f'{s}_precision'] = yy[pos].mean() if pos.any() else np.nan
                    rec[f'{s}_flagged'] = pos.mean()
            rows.append(rec)
tr = pd.DataFrame(rows)
tr.to_csv(f"{OUT}/target_recall_per_nek.csv", index=False)
cols = ['oof_precision', 'oof_flagged', 'holdout_recall', 'holdout_precision', 'holdout_flagged',
        'external_recall', 'external_precision', 'external_flagged']
agg = tr.groupby(['target_recall', 'config'])[cols].mean()
agg['oof_enrichment'] = tr.assign(e=tr.oof_precision / tr.prevalence).groupby(['target_recall', 'config']).e.mean()
agg.to_csv(f"{OUT}/target_recall_summary.csv")
for R in (1.0, 0.95, 0.90):
    print(f"--- target recall {R:.0%} (means over the 6 NEKs) ---")
    print(agg.loc[R].round(3).sort_values('oof_precision', ascending=False).to_string(), "\n")

# ======================================================== B. rank quality
print("=" * 100, "\nB. Threshold-free ranking quality with paired bootstrap CIs (mean over NEKs)\n")
results = {}
for name, data, B in [('OOF', OOF, B_OOF)] + [(s, PROD[s], B_PROD) for s in PROD]:
    obs, draws = bootstrap(data, B)
    results[name] = (obs, draws)
    best = max(obs, key=lambda c: obs[c][0])
    rows = []
    for c in obs:
        d_auc = draws[c][:, 0] - draws[best][:, 0]
        rows.append(dict(config=c, AUC=obs[c][0], AUC_lo=np.percentile(draws[c][:, 0], 2.5), AUC_hi=np.percentile(draws[c][:, 0], 97.5),
                         dAUC_vs_best=obs[c][0] - obs[best][0], P_beats_best_AUC=(d_auc > 0).mean(),
                         AP=obs[c][1], AP_lo=np.percentile(draws[c][:, 1], 2.5), AP_hi=np.percentile(draws[c][:, 1], 97.5),
                         dAP_vs_best=obs[c][1] - obs[best][1],
                         recall_top5=obs[c][2], recall_top10=obs[c][3], recall_top10_lo=np.percentile(draws[c][:, 3], 2.5),
                         recall_top10_hi=np.percentile(draws[c][:, 3], 97.5), recall_top20=obs[c][4]))
    t = pd.DataFrame(rows).sort_values('AUC', ascending=False)
    t.to_csv(f"{OUT}/rank_quality_{name.lower()}.csv", index=False)
    print(f"--- {name}: best AUC = {best} ---")
    print(t.round(3).to_string(index=False), "\n")

# ======================================================== C. sampling effect
print("=" * 100, "\nC. Effect of sampling strategy on threshold-free metrics (paired bootstrap, mean over NEKs)\n")
rows = []
for feat in ('MFP', 'MOE'):
    pairs = [(f'{feat} RF-ORIG', f'{feat} RF-UNDER'), (f'{feat} RF-ORIG', f'{feat} RF-SMOTE'), (f'{feat} RF-UNDER', f'{feat} RF-SMOTE'),
             (f'{feat} RF-ORIG', f'{feat} BRF-ORIG'), (f'{feat} RF-UNDER', f'{feat} BRF-ORIG')]
    for k in ('GP_M', 'GP_RBF'):
        pairs += [(f'{feat} {k}-ORIG', f'{feat} {k}-UNDER'), (f'{feat} {k}-ORIG', f'{feat} {k}-SMOTE'),
                  (f'{feat} {k}-UNDER', f'{feat} {k}-SMOTE')]
    for name, (obs, draws) in results.items():
        for a, b in pairs:
            if a in obs and b in obs:
                for k, m in enumerate(MN):
                    d = draws[a][:, k] - draws[b][:, k]
                    rows.append(dict(set=name, comparison=f"{a} - {b}", metric=m, diff=obs[a][k] - obs[b][k],
                                     lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
samp = pd.DataFrame(rows)
samp.to_csv(f"{OUT}/sampling_effect.csv", index=False)
samp['txt'] = samp['diff'].round(3).astype(str) + np.where((samp.lo > 0) | (samp.hi < 0), '*', '')
print(samp.pivot_table(index=['comparison', 'metric'], columns='set', values='txt', aggfunc='first').to_string())
print("\n(* = 95% CI of the difference excludes 0)\n")

# ======================================================== D. noise floor
print("=" * 100, "\nD. Noise floor: AUC across the OOF repeats (fold-split noise), mean over NEKs\n")
it_auc = {c: None for c in oof_cfgs}
for nek, (y, S) in OOF.items():
    for c in oof_cfgs:
        v = np.array([auc_ap(y, p)[0] for p in S[c]]) / len(OOF)
        it_auc[c] = v if it_auc[c] is None else it_auc[c] + v
nf = pd.DataFrame({c: dict(mean=v.mean(), sd_over_repeats=v.std(ddof=1), n_repeats=len(v)) for c, v in it_auc.items()}).T
print(nf.round(4).sort_values('mean', ascending=False).to_string(), "\n")

# ======================================================== E. MOE vs MFP
print("=" * 100, "\nE. MFP minus MOE (positive = MFP better), paired bootstrap, mean over NEKs\n")
rows = []
for name, (obs, draws) in results.items():
    for c in obs:
        if c.startswith('MFP '):
            m = 'MOE ' + c[4:]
            if m in obs:
                for k, mn in enumerate(MN):
                    d = draws[c][:, k] - draws[m][:, k]
                    rows.append(dict(set=name, model=c[4:], metric=mn, MFP=obs[c][k], MOE=obs[m][k],
                                     diff=obs[c][k] - obs[m][k], lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
fe = pd.DataFrame(rows)
fe.to_csv(f"{OUT}/feature_effect_MFP_vs_MOE.csv", index=False)
fe['txt'] = fe['diff'].round(3).astype(str) + np.where((fe.lo > 0) | (fe.hi < 0), '*', '')
print(fe.pivot_table(index=['model', 'metric'], columns='set', values='txt', aggfunc='first').to_string())
print("\n(* = 95% CI excludes 0)\n")

# ------------------------------------------------------------- forest plot, shared y-axis
order = sorted(oof_cfgs, key=lambda c: results['OOF'][0][c][0])          # best at the top
names = list(results)
metrics = [(0, 'ROC AUC'), (1, 'average precision'), (3, 'recall in the top 10% of the ranking')]
fig, axes = plt.subplots(len(metrics), len(names), figsize=(5.2 * len(names), 0.3 * len(order) * len(metrics) + 3), sharey=True)
for j, name in enumerate(names):
    obs, draws = results[name]
    for i, (k, mname) in enumerate(metrics):
        ax = axes[i, j]
        for y_pos, c in enumerate(order):
            if c not in obs:
                continue
            col = '#e08a1e' if ' GP' in c else '#3b78b5'
            lo, hi = np.percentile(draws[c][:, k], [2.5, 97.5])
            ax.hlines(y_pos, lo, hi, colors=col, lw=2)
            ax.scatter(obs[c][k], y_pos, c=col, marker='o' if c.startswith('MFP') else 's', zorder=3)
        ax.set_title(f"{name} - {mname}", fontsize=9)
        ax.grid(axis='x', alpha=.3)
axes[0, 0].set_yticks(range(len(order)), order, fontsize=8)
fig.suptitle("Threshold-free performance, 95% paired-bootstrap CIs (mean over NEKs; blue = RF, orange = GP; "
             "circle = MFP, square = MOE)\nsame y-axis in every panel; blank = not run there (GP_RBF and GP on MOE exist for OOF only)", fontsize=10)
fig.tight_layout()
fig.savefig(f"{OUT}/model_performance_forest.png", dpi=110)
print(f"wrote tables and {OUT}/model_performance_forest.png")
