"""Confidence intervals on thresholded performance: 0.5 vs balanced-accuracy CV threshold vs MCC CV threshold.

compare_model_performance.py puts paired bootstrap CIs on threshold-FREE metrics (AUC, AP, recall in the top k%).
This does the same for the metrics that depend on the operating point (MCC, balanced accuracy, recall,
specificity, precision), for the thresholds chosen on the k-fold OOF predictions
(results/{RF,GP}_kfold_thresholds.csv, looked up with threshold_utils.lookup_threshold) and applied unchanged to
holdout and external.

Paired bootstrap over compounds: within a NEK every (model, threshold criterion) is scored on the SAME resampled
compounds, the six NEKs are then averaged, and the 95% CI is the 2.5-97.5 percentile of that average. The thresholds
are held fixed in the bootstrap (they were chosen on training data, not on the resampled compounds), so the CIs describe
test-set sampling noise only, not the variability of the threshold selection itself.

Outputs in plots/model_agreement/:
  threshold_ci_<split>.csv              every config x criterion: metrics with 95% CI
  threshold_ci_vs_best_<split>.csv      paired difference to the best config within a criterion (by MCC), Holm-adjusted p
  threshold_ci_criterion_effect.csv     MCC-threshold minus balanced-accuracy-threshold (and minus 0.5), per config
  threshold_ci_forest.png               MCC with 95% CI per config under the three thresholds

Run from the repo root:  .venv/bin/python plots/threshold_ci_analysis.py
"""
import os
import warnings
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "main")
import threshold_utils as tu  # noqa: E402

RES, OUT = "results", "plots/model_agreement"
os.makedirs(OUT, exist_ok=True)
NEKS = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
SPLITS = ['holdout', 'external']
B = 1000
CRITS = [('0.5', None), ('balanced accuracy', 'balanced_accuracy'), ('MCC', 'mcc')]
METRICS = ['MCC', 'balanced_accuracy', 'recall', 'specificity', 'precision', 'flagged']
warnings.filterwarnings("ignore", category=RuntimeWarning)   # precision is NaN where nothing is flagged
rng = np.random.default_rng(0)
pd.set_option('display.width', 250)
USE = tu.KEY_COLS + ['compound_id', tu.LABEL_COL, tu.SCORE_COL]
SKIP = {'RF_W-SMOTE', 'RF_W-UNDER', 'noBstrp_Under_RF-ORIG'}
FAILED = {('MOE', 'GP_RBF-UNDER')}   # optimisation failure, see compare_model_performance.py


def cfg(d):
    d['spec'] = d.model_spec + '-' + d.strategy
    d = d[~d.spec.isin(SKIP)].copy()
    d['config'] = d.feat_type + ' ' + d.spec
    return d[~d.apply(lambda r: (r.feat_type, r.spec) in FAILED, axis=1)]


thr = {k: pd.read_csv(f"{RES}/{k}_kfold_thresholds.csv") for k in ('RF', 'GP')}
prod = {s: pd.concat([cfg(pd.read_csv(f"{RES}/all_{k}_prod_{s}_preds.csv", usecols=USE)) for k in ('RF', 'GP')],
                     ignore_index=True) for s in SPLITS}


def metrics_from_counts(TP, FP, FN, TN):
    n = TP + FP + FN + TN
    with np.errstate(divide='ignore', invalid='ignore'):
        recall, spec = TP / (TP + FN), TN / (TN + FP)
        prec = np.where(TP + FP > 0, TP / (TP + FP), np.nan)      # undefined when nothing is flagged
        den = np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
        mcc = np.where(den > 0, (TP * TN - FP * FN) / den, 0.0)   # 0 by convention, as in sklearn
    return dict(MCC=mcc, balanced_accuracy=(recall + spec) / 2, recall=recall, specificity=spec,
                precision=prec, flagged=(TP + FP) / n)


def run(split):
    d = prod[split]
    cfgs = sorted(d.config.unique())
    keys = [(c, lab) for c in cfgs for lab, _ in CRITS]
    obs = {k: {m: [] for m in METRICS} for k in keys}
    draws = {k: {m: [] for m in METRICS} for k in keys}
    n_nek = {k: 0 for k in keys}
    for nek in NEKS:
        dn = d[d.NEK == nek]
        ids = np.sort(dn.compound_id.unique())
        y = dn.drop_duplicates('compound_id').set_index('compound_id').loc[ids, tu.LABEL_COL].values.astype(bool)
        # bootstrap weights shared by every model in this NEK; resamples with no actives are redrawn
        W = np.zeros((B, len(ids)))
        for b in range(B):
            while True:
                idx = rng.integers(0, len(ids), len(ids))
                if y[idx].any():
                    break
            W[b] = np.bincount(idx, minlength=len(ids))
        for c in cfgs:
            dc = dn[dn.config == c]
            if dc.empty:
                continue
            s = dc.set_index('compound_id').loc[ids, tu.SCORE_COL].values
            row0 = dc.iloc[0]
            kind = 'GP' if row0.model_spec.startswith('GP') else 'RF'
            for lab, crit in CRITS:
                if crit is None:
                    t = 0.5
                else:
                    t, _ = tu.lookup_threshold(thr[kind], crit, **{k: row0[k] for k in tu.KEY_COLS})
                    if t is None:
                        continue
                pos = s > t
                counts = lambda w: (w @ (pos & y), w @ (pos & ~y), w @ (~pos & y), w @ (~pos & ~y))  # TP FP FN TN
                o = metrics_from_counts(*[np.asarray(v, float) for v in counts(np.ones(len(ids)))])
                bs = metrics_from_counts(*counts(W))
                k = (c, lab)
                n_nek[k] += 1
                for m in METRICS:
                    obs[k][m].append(float(o[m]))
                    draws[k][m].append(bs[m])
    # mean over NEKs (nan-aware: precision is undefined where nothing is flagged)
    O = {k: {m: np.nanmean(v) if len(v) else np.nan for m, v in obs[k].items()} for k in keys}
    D = {k: {m: np.nanmean(np.vstack(v), axis=0) if len(v) else np.full(B, np.nan) for m, v in draws[k].items()} for k in keys}
    return cfgs, O, D, n_nek


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, running = np.empty_like(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


all_results = {}
for split in SPLITS:
    cfgs, O, D, n_nek = run(split)
    all_results[split] = (cfgs, O, D)
    rows = []
    for (c, lab), o in O.items():
        if not np.isfinite(o['MCC']):
            continue
        r = dict(config=c, threshold=lab, n_NEK=n_nek[(c, lab)])
        for m in METRICS:
            x = D[(c, lab)][m]
            r[m] = o[m]
            r[m + '_lo'], r[m + '_hi'] = np.nanpercentile(x, 2.5), np.nanpercentile(x, 97.5)
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(f"{OUT}/threshold_ci_{split}.csv", index=False)

    vs = []
    for lab, _ in CRITS:
        sub = t[t.threshold == lab]
        best = sub.sort_values('MCC', ascending=False).config.iloc[0]
        for m in ('MCC', 'balanced_accuracy'):
            pv, recs = [], []
            for c in sub.config:
                if c == best:
                    continue
                d = D[(c, lab)][m] - D[(best, lab)][m]
                p = min(1.0, 2 * min((d > 0).mean(), (d < 0).mean()) + 1.0 / B)
                recs.append(dict(split=split, threshold=lab, metric=m, best=best, config=c,
                                 diff_vs_best=O[(c, lab)][m] - O[(best, lab)][m],
                                 lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), p_boot=p))
                pv.append(p)
            for r, a in zip(recs, holm(pv)):
                r['p_holm'] = a
                r['sig_holm_0.05'] = a < 0.05
            vs += recs
    pd.DataFrame(vs).to_csv(f"{OUT}/threshold_ci_vs_best_{split}.csv", index=False)

    # does the criterion matter? paired, same compounds, same model
    eff = []
    for c in cfgs:
        for a, b in (('MCC', 'balanced accuracy'), ('MCC', '0.5'), ('balanced accuracy', '0.5')):
            if (c, a) in O and (c, b) in O and np.isfinite(O[(c, a)]['MCC']) and np.isfinite(O[(c, b)]['MCC']):
                for m in ('MCC', 'balanced_accuracy', 'recall', 'specificity', 'flagged'):
                    d = D[(c, a)][m] - D[(c, b)][m]
                    eff.append(dict(split=split, config=c, threshold_a=a, threshold_b=b, metric=m,
                                    diff=O[(c, a)][m] - O[(c, b)][m], lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
    eff = pd.DataFrame(eff)
    all_results[split] += (eff,)

eff_all = pd.concat([r[3] for r in all_results.values()], ignore_index=True)
eff_all.to_csv(f"{OUT}/threshold_ci_criterion_effect.csv", index=False)

# ------------------------------------------------------------------ console summary
for split in SPLITS:
    t = pd.read_csv(f"{OUT}/threshold_ci_{split}.csv")
    print("=" * 110, f"\n{split}: MCC with 95% CI (mean over NEKs), MFP models\n")
    w = t[t.config.str.startswith('MFP')].copy()
    w['MCC (95% CI)'] = w.apply(lambda r: f"{r.MCC:.2f} [{r.MCC_lo:.2f}, {r.MCC_hi:.2f}]", axis=1)
    print(w.pivot(index='config', columns='threshold', values='MCC (95% CI)')[['0.5', 'balanced accuracy', 'MCC']].to_string())
    vb = pd.read_csv(f"{OUT}/threshold_ci_vs_best_{split}.csv")
    for lab in ('MCC', 'balanced accuracy'):
        s = vb[(vb.threshold == lab) & (vb.metric == 'MCC')]
        print(f"\n  threshold = {lab}: best by MCC = {s.best.iloc[0]}; configs significantly worse after Holm: "
              f"{int(s['sig_holm_0.05'].sum())} of {len(s)}")
    e = eff_all[(eff_all.split == split) & (eff_all.metric == 'MCC')]
    for a, b in (('MCC', 'balanced accuracy'), ('MCC', '0.5')):
        s = e[(e.threshold_a == a) & (e.threshold_b == b)]
        print(f"  MCC under {a} thr minus {b} thr: mean diff {s['diff'].mean():+.3f}; "
              f"CI excludes 0 (better) for {int((s.lo > 0).sum())}, (worse) for {int((s.hi < 0).sum())} of {len(s)} configs")

# ------------------------------------------------------------------ forest plot
fig, axes = plt.subplots(1, 2, figsize=(15, 9), sharey=True)
colors = {'0.5': '#9aa0a6', 'balanced accuracy': '#3b78b5', 'MCC': '#e08a1e'}
# one row order for both panels (they share the y axis): mean MCC at the MCC threshold over holdout and external
both = pd.concat([pd.read_csv(f"{OUT}/threshold_ci_{s}.csv") for s in SPLITS])
order = both[both.threshold == 'MCC'].groupby('config').MCC.mean().sort_values().index.tolist()
order += [c for c in both.config.unique() if c not in order]
for ax, split in zip(axes, SPLITS):
    t = pd.read_csv(f"{OUT}/threshold_ci_{split}.csv")
    for i, c in enumerate(order):
        for j, lab in enumerate(('0.5', 'balanced accuracy', 'MCC')):
            r = t[(t.config == c) & (t.threshold == lab)]
            if r.empty:
                continue
            r = r.iloc[0]
            y = i + (j - 1) * 0.25
            ax.plot([r.MCC_lo, r.MCC_hi], [y, y], color=colors[lab], lw=2)
            ax.plot(r.MCC, y, 'o', color=colors[lab], ms=5, label=lab if i == 0 else None)
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.set_xlabel("MCC (mean over 6 NEKs, 95% paired-bootstrap CI)")
    ax.set_title(f"{split}")
    ax.axvline(0, color='k', lw=0.5)
axes[0].legend(title="threshold", loc="lower right")
fig.suptitle("MCC by threshold choice (thresholds fixed from k-fold OOF, applied to holdout / external)")
fig.tight_layout()
fig.savefig(f"{OUT}/threshold_ci_forest.png", dpi=130)
print(f"\nwrote tables and figure to {OUT}/")
