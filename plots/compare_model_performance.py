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
F. Significance with multiple-comparison control (MFP models only): Friedman omnibus
   test over NEKs, Holm-corrected paired-bootstrap and Wilcoxon comparisons with the
   best model, and Hansen's model confidence set (models not distinguishable from
   the best at 90%/95% after accounting for all pairwise comparisons).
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
B_OOF, B_PROD = 1000, 1000
rng = np.random.default_rng(0)
pd.set_option('display.width', 250)
USE = ['NEK', 'compound_id', 'feat_type', 'strategy', 'model_spec', 'true_label', 'pred_prob_class1']
# RF_W under SMOTE/UNDER is identical to RF (classes already balanced); noBstrp is excluded by request
SKIP = {'RF_W-SMOTE', 'RF_W-UNDER', 'noBstrp_Under_RF-ORIG'}


# MOE GP_RBF-UNDER failed to train with the default recipe (lengthscale left at GPyTorch's 0.693 start,
# noise ~3.9, 84-96% of labels within MC noise, AUC ~0.5 on 5/6 NEKs in k-fold, 3/6 in prod). It is a real
# failure of that configuration, so it stays in every table and plot, flagged. A rerun with the lengthscale
# initialised at the median pairwise training distance (results/extra_gp_kfold_fix/) is shown as its own row.
FAILED = {'MOE GP_RBF-UNDER'}


def cfg(d):
    d['spec'] = d.model_spec + '-' + d.strategy
    d = d[~d.spec.isin(SKIP)].copy()
    d['config'] = d.feat_type + ' ' + d.spec
    return d


# ------------------------------------------------------------------ data
oof_parts = [cfg(pd.read_csv(f"{RES}/all_{f}_kfold_val_preds.csv", usecols=USE + ['iteration'])) for f in ('RF', 'GP')]
extra = sorted(glob.glob(f"{RES}/extra_gp_kfold/*preds.csv"))
for f in extra:
    oof_parts.append(cfg(pd.read_csv(f, usecols=USE + ['iteration'])))
for f in sorted(glob.glob(f"{RES}/extra_gp_kfold_fix/*preds.csv")):
    d = pd.read_csv(f, usecols=USE + ['iteration'])
    d['model_spec'] = d.model_spec + '(median-init)'
    oof_parts.append(cfg(d))
print("extra GP k-fold files:", [os.path.basename(f) for f in extra] or "none yet")
oof = pd.concat(oof_parts, ignore_index=True)
prod = {s: pd.concat([cfg(pd.read_csv(f"{RES}/all_{f}_prod_{s}_preds.csv", usecols=USE)) for f in ('RF', 'GP')],
                     ignore_index=True) for s in SPLITS}
# MOE GP_RBF-UNDER retrained for holdout / external with the lengthscale started at the median pairwise training
# distance (results/extra_gp_prod_fix/, same recipe as the k-fold rerun in extra_gp_kfold_fix/)
for s in SPLITS:
    f = f"{RES}/extra_gp_prod_fix/all_GP_prod_{s}_preds.csv"
    if os.path.exists(f):
        d = pd.read_csv(f, usecols=USE)
        d['model_spec'] = d.model_spec + '(median-init)'
        prod[s] = pd.concat([prod[s], cfg(d)], ignore_index=True)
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
    t['failed_to_train'] = t.config.isin(FAILED)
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

# ======================================================== F. significance
print("=" * 100, "\nF. Is the best model really better? (MFP models; multiple-comparison control)\n")
from scipy.stats import friedmanchisquare, wilcoxon  # noqa: E402


def holm(p):
    p = np.asarray(p, float)
    order_ = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order_):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def model_confidence_set(X, obs, alphas=(0.10, 0.05), rng_=None):
    """Hansen-Lunde-Nason model confidence set. X: (B, m) bootstrap draws of a higher-is-better metric,
    obs: (m,) observed values. Returns the MCS p-value of each model (larger = harder to eliminate)."""
    m = X.shape[1]
    alive = list(range(m))
    pvals = np.zeros(m)
    running = 0.0
    while len(alive) > 1:
        Xs, os_ = X[:, alive], obs[alive]
        d_obs = os_[None, :] - os_[:, None]                      # d_ij = metric_j - metric_i (i worse than j when > 0)
        d_b = Xs[:, None, :] - Xs[:, :, None] * 1.0             # (B, i, j) = X_bj - X_bi
        sd = d_b.std(axis=0, ddof=1)
        sd[sd == 0] = 1e-12
        t_obs = d_obs / sd
        T = np.abs(t_obs).max()
        T_null = (np.abs((d_b - d_obs[None]) / sd[None])).max(axis=(1, 2))
        p = (T_null >= T).mean()
        running = max(running, p)
        worst = int(np.argmax(t_obs.max(axis=1)))                # model most significantly worse than some other
        pvals[alive[worst]] = running
        alive.pop(worst)
    pvals[alive[0]] = 1.0
    return pvals


F_rows, mcs_rows, friedman_rows = [], [], []
for name, (obs, draws) in results.items():
    cfgs = [c for c in obs if c.startswith('MFP ')]
    data = OOF if name == 'OOF' else PROD[name]
    for k, mn in [(0, 'AUC'), (1, 'AP'), (3, 'R@10%')]:
        o = np.array([obs[c][k] for c in cfgs])
        X = np.column_stack([draws[c][:, k] for c in cfgs])
        best_i = int(np.argmax(o))
        # --- per-NEK matrix for the rank-based tests (blocks = NEKs)
        M = np.array([[metric_means(*data[n])[c][k] if False else None for c in cfgs] for n in NEKS[:0]]) if False else None
        per_nek = []
        for n in NEKS:
            y_, S_ = data[n]
            mm = metric_means(y_, {c: S_[c] for c in cfgs})
            per_nek.append([mm[c][k] for c in cfgs])
        per_nek = np.array(per_nek)                                 # (6 NEKs, m models)
        fr = friedmanchisquare(*per_nek.T)
        kendall_w = fr.statistic / (len(NEKS) * (len(cfgs) - 1))
        friedman_rows.append(dict(set=name, metric=mn, n_models=len(cfgs), chi2=fr.statistic, p=fr.pvalue, kendall_W=kendall_w))
        # --- paired bootstrap p-values vs the best model, Holm-corrected
        others = [i for i in range(len(cfgs)) if i != best_i]
        d = X[:, others] - X[:, [best_i]]                         # best - other draws; p that 'other >= best'
        p_boot = np.array([2 * min((d[:, j] <= 0).mean(), (d[:, j] >= 0).mean()) for j in range(len(others))])
        p_boot = np.clip(p_boot, 1.0 / len(X), 1.0)
        p_holm = holm(p_boot)
        # --- Wilcoxon signed-rank across the 6 NEKs vs the best model, Holm-corrected
        p_wil = np.array([wilcoxon(per_nek[:, best_i], per_nek[:, i]).pvalue if np.any(per_nek[:, best_i] != per_nek[:, i]) else 1.0
                          for i in others])
        p_wil_holm = holm(p_wil)
        mcs = model_confidence_set(X, o)
        for pos, i in enumerate(others):
            F_rows.append(dict(set=name, metric=mn, best=cfgs[best_i], model=cfgs[i], diff_vs_best=o[i] - o[best_i],
                               p_bootstrap=p_boot[pos], p_bootstrap_holm=p_holm[pos],
                               p_wilcoxon_NEKs=p_wil[pos], p_wilcoxon_holm=p_wil_holm[pos]))
        for i in range(len(cfgs)):
            mcs_rows.append(dict(set=name, metric=mn, model=cfgs[i], value=o[i], mcs_p=mcs[i],
                                 in_90_set=mcs[i] >= 0.10, in_95_set=mcs[i] >= 0.05))
Fdf, MCS, FR = pd.DataFrame(F_rows), pd.DataFrame(mcs_rows), pd.DataFrame(friedman_rows)
Fdf.to_csv(f"{OUT}/significance_vs_best.csv", index=False)
MCS.to_csv(f"{OUT}/model_confidence_set.csv", index=False)
FR.to_csv(f"{OUT}/friedman_omnibus.csv", index=False)
print("--- Friedman omnibus test across models (blocks = the 6 NEKs; Kendall W = agreement of the rankings) ---")
print(FR.round(4).to_string(index=False), "\n")
for name in results:
    print(f"--- {name}: model confidence set (members at 90% / 95%); MCS p-value = how hard the model is to eliminate ---")
    sub = MCS[MCS.set == name].pivot(index='model', columns='metric', values='mcs_p')[['AUC', 'AP', 'R@10%']]
    sub['AUC order'] = MCS[(MCS.set == name) & (MCS.metric == 'AUC')].set_index('model').value
    print(sub.sort_values('AUC order', ascending=False).drop(columns='AUC order').round(3).to_string(), "\n")
print("--- Paired-bootstrap comparisons with the best model, AUC, Holm-corrected across the models ---")
for name in results:
    t = Fdf[(Fdf.set == name) & (Fdf.metric == 'AUC')]
    print(f"{name}: best = {t.best.iloc[0]}")
    print(t[['model', 'diff_vs_best', 'p_bootstrap', 'p_bootstrap_holm', 'p_wilcoxon_NEKs', 'p_wilcoxon_holm']]
          .sort_values('diff_vs_best', ascending=False).round(4).to_string(index=False), "\n")

# ------------------------------------------------------------- forest plot, shared y and x axes
order = sorted(oof_cfgs, key=lambda c: results['OOF'][0][c][0])          # best at the top
names = list(results)
metrics = [(0, 'ROC AUC'), (1, 'average precision'), (2, 'recall in the top 5% of the ranking'),
           (3, 'recall in the top 10% of the ranking'), (4, 'recall in the top 20% of the ranking')]
fig, axes = plt.subplots(len(metrics), len(names), figsize=(5.2 * len(names), 0.3 * len(order) * len(metrics) + 3),
                         sharey=True, sharex='row')
for i, (k, mname) in enumerate(metrics):
    # one x range per metric row, wide enough for every panel (OOF, holdout, external)
    ok = {n: [c for c in results[n][0] if c not in FAILED] for n in names}
    lo_all = min(np.percentile(results[n][1][c][:, k], 2.5) for n in names for c in ok[n])
    hi_all = max(np.percentile(results[n][1][c][:, k], 97.5) for n in names for c in ok[n])
    pad = 0.04 * (hi_all - lo_all)
    axes[i, 0].set_xlim(lo_all - pad, hi_all + pad)
    for j, name in enumerate(names):
        obs, draws = results[name]
        ax = axes[i, j]
        for y_pos, c in enumerate(order):
            if c not in obs:
                continue
            col = '#e08a1e' if ' GP' in c else '#3b78b5'
            lo, hi = np.percentile(draws[c][:, k], [2.5, 97.5])
            if c in FAILED:
                ax.axhspan(y_pos - .45, y_pos + .45, color='#d62728', alpha=.10, lw=0)
                if obs[c][k] < lo_all - pad:      # off-scale: annotate instead of stretching the axis
                    ax.annotate(f"failed to train  <- {obs[c][k]:.2f}", (lo_all - pad, y_pos), xytext=(3, 0),
                                textcoords='offset points', va='center', fontsize=8, color='#d62728')
                    continue
            ax.hlines(y_pos, lo, hi, colors=col, lw=2)
            ax.scatter(obs[c][k], y_pos, c=col, marker='o' if c.startswith('MFP') else 's', zorder=3)
        ax.set_title(f"{name} - {mname}", fontsize=9)
        ax.grid(axis='x', alpha=.3)
        ax.tick_params(labelbottom=True)
axes[0, 0].set_yticks(range(len(order)), [c + ('  [failed to train]' if c in FAILED else '') for c in order], fontsize=8)
fig.suptitle("Threshold-free performance, 95% paired-bootstrap CIs (mean over NEKs; blue = RF, orange = GP; "
             "circle = MFP, square = MOE)\nsame y-axis in every panel and same x-axis along each row; blank = not run there; "
             "red band = failed to train (off-scale values annotated); (median-init) = lengthscale started at the median training distance",
             fontsize=10, y=1.00)
fig.tight_layout()
fig.savefig(f"{OUT}/model_performance_forest_all.png", dpi=100, bbox_inches="tight")
print(f"wrote tables and {OUT}/model_performance_forest_all.png")
