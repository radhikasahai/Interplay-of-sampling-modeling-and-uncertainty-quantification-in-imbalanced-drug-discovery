"""STEP 1: is MOE worse than MFP? Paired MOE - MFP differences per NEK x model_spec x strategy (BRF/BRF_W labelled UNDER), holdout and external prod models, default call and stored BA/MCC thresholds, plus k-fold CV.
Source: current repo (akp_uq_reframe) paper_results prod preds/results + k-fold results + k-fold thresholds. Outputs in this folder."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[3])   # repo root
MC = str(_Path(__file__).resolve().parents[1])     # exploratory/missed_compounds
for _d in ('tables', 'grids', 'grids_mfp', 'heatmaps', 'moe_vs_mfp'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score
R = f"{REPO}/paper_results"; OUT = f"{MC}/moe_vs_mfp"
rng = np.random.default_rng(0)
lab = lambda spec, strat: 'UNDER' if spec in ('BRF', 'BRF_W') else strat
# ---- per-model metrics at default, BA and MCC thresholds (from preds)
import os   # the k-fold threshold files are not on main; without them only the default 0.5 rule is evaluated
TH_FILES = [f"{R}/{f}_kfold_thresholds.csv" for f in ('RF', 'GP')]; HAVE_TH = all(os.path.exists(f) for f in TH_FILES)
if not HAVE_TH: print('k-fold threshold files not found: evaluating the default rule only')
th = pd.concat([pd.read_csv(f) for f in TH_FILES]) if HAVE_TH else None
if HAVE_TH: th = th[th.criterion.isin(['balanced_accuracy', 'mcc'])]
if HAVE_TH: th = th.pivot_table(index=['NEK', 'feat_type', 'strategy', 'model_spec'], columns='criterion', values='threshold', aggfunc='first').rename(columns={'balanced_accuracy': 't_ba', 'mcc': 't_mcc'})
rows = []
for fam in ('RF', 'GP'):
    for st in ('holdout', 'external'):
        d = pd.read_csv(f"{R}/all_{fam}_prod_{st}_preds.csv", usecols=['NEK', 'compound_id', 'feat_type', 'strategy', 'model_spec', 'true_label', 'prediction', 'pred_prob_class1'])
        for (nek, ft, sg, ms), g in d.groupby(['NEK', 'feat_type', 'strategy', 'model_spec']):
            y = g.true_label.values.astype(int); p = g.pred_prob_class1.values
            rules = [('default', g.prediction.values.astype(int))]
            if HAVE_TH: t = th.loc[(nek, ft, sg, ms)]; rules += [('BA', (p >= t.t_ba).astype(int)), ('MCC', (p >= t.t_mcc).astype(int))]
            for rule, call in rules:
                tp, fp = int((call & (y == 1)).sum()), int((call & (y == 0)).sum()); fn, tn = int(((1 - call) & (y == 1)).sum()), int(((1 - call) & (y == 0)).sum())
                rec, spec = tp / (tp + fn), tn / (tn + fp); den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
                rows.append(dict(set=st, NEK=nek, feat=ft, model_spec=ms, strategy=lab(ms, sg), rule=rule, recall=rec, precision=tp / (tp + fp) if tp + fp else np.nan, balanced_accuracy=(rec + spec) / 2, MCC=(tp * tn - fp * fn) / den if den else 0.0,
                                 ROC_AUC=roc_auc_score(y, p), AP=average_precision_score(y, p), p_min=p.min(), p_max=p.max(), p_sd=p.std(), n_called=tp + fp))
M = pd.DataFrame(rows); M.to_csv(f"{OUT}/perf_prod_models_long.csv", index=False)
key = ['set', 'NEK', 'model_spec', 'strategy', 'rule']
W = M.pivot_table(index=key, columns='feat', values=['ROC_AUC', 'AP', 'recall', 'precision', 'balanced_accuracy', 'MCC', 'p_max', 'p_sd', 'n_called']).dropna()
def boot(d, n=4000):   # bootstrap over the paired configurations
    d = np.asarray(d); m = [rng.choice(d, len(d)).mean() for _ in range(n)]; return np.percentile(m, 2.5), np.percentile(m, 97.5)
out = []
for (st, rule), _ in W.groupby(level=['set', 'rule']):
    sub = W.xs((st, rule), level=['set', 'rule'])
    for m in ['ROC_AUC', 'AP', 'recall', 'precision', 'balanced_accuracy', 'MCC']:
        d = (sub[(m, 'MOE')] - sub[(m, 'MFP')]).dropna(); lo, hi = boot(d)
        out.append(dict(set=st, rule=rule, metric=m, n_pairs=len(d), mean_diff_MOE_minus_MFP=d.mean(), ci_lo=lo, ci_hi=hi, n_MOE_worse=int((d < -1e-9).sum()), n_MOE_better=int((d > 1e-9).sum()), n_tie=int((d.abs() <= 1e-9).sum())))
D = pd.DataFrame(out); D.to_csv(f"{OUT}/perf_paired_diff_summary.csv", index=False); pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(D[D.metric.isin(['ROC_AUC', 'AP', 'balanced_accuracy', 'MCC'])].round(3).to_string(index=False))
# breakdowns for ROC_AUC and balanced accuracy at default
d = M[M.rule == 'default'].pivot_table(index=['set', 'NEK', 'model_spec', 'strategy'], columns='feat', values=['ROC_AUC', 'balanced_accuracy', 'MCC', 'AP']).dropna()
d.columns = [f"{a}_{b}" for a, b in d.columns]; d = d.reset_index(); d['family'] = np.where(d.model_spec.str.startswith('GP'), 'GP', 'RF-family')
for m in ('ROC_AUC', 'balanced_accuracy', 'MCC'): d[f'd_{m}'] = d[f'{m}_MOE'] - d[f'{m}_MFP']
d.to_csv(f"{OUT}/perf_paired_default_wide.csv", index=False)
for g in ('family', 'strategy', 'NEK'):
    print(f"\nmean MOE - MFP at default call by {g}:"); print(d.groupby(['set', g])[['d_ROC_AUC', 'd_balanced_accuracy', 'd_MCC']].mean().round(3).unstack(0).to_string())
print('\nby model_spec x strategy:'); print(d.groupby(['set', 'model_spec', 'strategy'])[['d_ROC_AUC', 'd_balanced_accuracy']].mean().round(3).unstack(0).to_string())
# degeneracy flags (p never reaches 0.5, nearly constant p), by feature set
flag = M[M.rule == 'default'].assign(p_never_05=lambda x: x.p_max < 0.5, p_const=lambda x: x.p_sd < 0.03, nothing_called=lambda x: x.n_called == 0)
fg = flag.groupby(['feat', 'set'])[['p_never_05', 'p_const', 'nothing_called']].mean().round(2); print('\nshare of model x NEK fits with p never >= 0.5 / p nearly constant (sd<0.03) / nothing called active at the default call:'); print(fg.to_string()); fg.to_csv(f"{OUT}/perf_degeneracy_flags.csv")
print(flag[flag.p_const | flag.p_never_05].groupby(['feat', 'model_spec', 'strategy']).size().to_string())
# threshold-free comparison excluding degenerate fits
ok = d.merge(flag[flag.feat == 'MOE'][['set', 'NEK', 'model_spec', 'strategy', 'p_never_05', 'p_const']], on=['set', 'NEK', 'model_spec', 'strategy'])
ok = ok[~(ok.p_const | ok.p_never_05)]; print('\nROC_AUC diff excluding MOE fits with p nearly constant or never >= 0.5: n', len(ok), 'mean', ok.d_ROC_AUC.mean().round(3), 'share MOE worse', (ok.d_ROC_AUC < 0).mean().round(2))
# ---- k-fold CV (paper section 4.2): mean over folds/iterations per NEK x config
cv = pd.concat([pd.read_csv(f"{R}/all_{f}_kfold_val_results.csv", usecols=lambda c: c in {'NEK', 'strategy', 'feat_type', 'model_spec', 'fold', 'iteration', 'ROC_AUC', 'average_precision', 'balanced_accuracy', 'MCC', 'recall', 'precision', 'threshold_source'}) for f in ('RF', 'GP')])
if 'threshold_source' in cv.columns:   # older k-fold files carry this column; current main does not
    print('\nk-fold threshold sources:', cv.threshold_source.unique()[:5])
    cv = cv[cv.threshold_source.isna() | cv.threshold_source.astype(str).isin(['default', 'fixed_0.5', '0.5', 'nan'])] if cv.threshold_source.nunique() > 1 else cv
cv['strategy'] = [lab(a, b) for a, b in zip(cv.model_spec, cv.strategy)]
cvm = cv.groupby(['NEK', 'model_spec', 'strategy', 'feat_type'])[['ROC_AUC', 'average_precision', 'balanced_accuracy', 'MCC']].mean().unstack('feat_type').dropna()
cvd = pd.DataFrame({m: cvm[(m, 'MOE')] - cvm[(m, 'MFP')] for m in ['ROC_AUC', 'average_precision', 'balanced_accuracy', 'MCC']}); cvd.to_csv(f"{OUT}/perf_kfold_paired_diff.csv")
print('\nk-fold CV, MOE - MFP (mean over configs; n =', len(cvd), 'paired configs):'); print(pd.DataFrame({'mean': cvd.mean(), 'n_MOE_worse': (cvd < 0).sum()}).round(3).to_string())
# ---- figure: paired AUC scatter
fig, ax = plt.subplots(1, 2, figsize=(10, 4.6)); mk = {'ORIG': 'o', 'UNDER': 's', 'SMOTE': '^'}; cl = {'GP': '#7570b3', 'RF-family': '#a6761d'}
for a, st in zip(ax, ('holdout', 'external')):
    s = d[d.set == st]
    for (fam, sg), g in s.groupby(['family', 'strategy']): a.scatter(g.ROC_AUC_MFP, g.ROC_AUC_MOE, marker=mk[sg], c=cl[fam], s=26, alpha=0.8, edgecolors='k', linewidths=0.3, label=f"{fam} {sg}")
    a.plot([0.3, 1], [0.3, 1], c='#999999', lw=0.8); a.set_xlabel('ROC-AUC, MFP model'); a.set_ylabel('ROC-AUC, MOE model'); a.set_title(f"{st}: each point = one NEK x model type x strategy (n={len(s)}); below diagonal = MOE worse", fontsize=8)
ax[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(f"{OUT}/fig_paired_auc_moe_vs_mfp.png", dpi=140)
