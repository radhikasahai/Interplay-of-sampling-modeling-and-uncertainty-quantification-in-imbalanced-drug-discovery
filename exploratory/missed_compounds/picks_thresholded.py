"""Amanda's picks under three decision rules (default 0.5, k-fold balanced-accuracy threshold, k-fold MCC threshold), holdout and NanoBRET external.
Which metric selects her picks, and trends by model family / strategy. 12 MFP prod models (BRF = UNDER)."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score
from common_p import *

C, Pw, MODELS = load(); MFP = [m for m in MODELS if '-MFP-' in m]
NEKS = ['NEK2_binding', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK2_inhibition', 'NEK9_inhibition']
t = pd.concat([pd.read_csv(f"{REPO}/paper_results/{f}_kfold_thresholds.csv") for f in ('RF', 'GP')])
t = t[t.model_spec.isin(TYPE_ORDER) & t.criterion.isin(['balanced_accuracy', 'mcc'])].copy(); t['m'] = [mname(a, b, c) for a, b, c in zip(t.model_spec, t.feat_type, t.strategy)]
TH = t.pivot_table(index=['NEK', 'm'], columns='criterion', values='threshold', aggfunc='first')
REG = {'default_0.5': None, 'BA_threshold': 'balanced_accuracy', 'MCC_threshold': 'mcc'}
METRICS = ['ROC_AUC', 'AP', 'recall', 'precision', 'specificity', 'F1', 'MCC', 'balanced_accuracy', 'kappa']

rows = []
for reg, crit in REG.items():
    for (nek, st), g in C.groupby(level=['NEK', 'set']):
        g = g.droplevel(['NEK', 'set']); y = g.true_label.values; p = Pw.loc[(nek, st)].loc[g.index]
        for m in MFP:
            thr = 0.5 if crit is None else TH.loc[(nek, m), crit]; call = p[m].values >= thr
            tp, fp = int((call & (y == 1)).sum()), int((call & (y == 0)).sum()); fn, tn = int((~call & (y == 1)).sum()), int((~call & (y == 0)).sum()); n = len(y)
            rec, spec = tp / (tp + fn), tn / (tn + fp); prec = tp / (tp + fp) if tp + fp else np.nan
            mcc_den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)); mcc = (tp * tn - fp * fn) / mcc_den if mcc_den else 0.0
            po = (tp + tn) / n; pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n ** 2
            rows.append(dict(regime=reg, set=st, NEK=nek, model=m, threshold=thr, n_called=tp + fp, ROC_AUC=roc_auc_score(y, p[m]), AP=average_precision_score(y, p[m]), recall=rec, precision=prec, specificity=spec,
                             F1=2 * tp / (2 * tp + fp + fn), MCC=mcc, balanced_accuracy=(rec + spec) / 2, kappa=(po - pe) / (1 - pe) if pe < 1 else 0.0))
M = pd.DataFrame(rows)
for mt in METRICS: M[f'rank_{mt}'] = M.groupby(['regime', 'set', 'NEK'])[mt].rank(ascending=False, method='min', na_option='bottom').astype(int)
M.to_csv(f"{OUT}/tables/thresholded_metrics_mfp12_all_regimes.csv", index=False)

# ---- her picks (tiers: models in one inner list are tied; empty = degenerate / no pick)
P = {}
P[('default_0.5', 'holdout')] = {'NEK2_binding': [['GP_RBF-MFP-UNDER', 'GP_M-MFP-UNDER']], 'NEK2_inhibition': [['BRF-MFP-UNDER', 'RF_W-MFP-ORIG'], ['RF-MFP-SMOTE']], 'NEK3_binding': [['BRF-MFP-UNDER'], ['GP_M-MFP-UNDER', 'RF-MFP-UNDER']],
    'NEK5_binding': [['BRF-MFP-UNDER', 'RF-MFP-SMOTE', 'RF_W-MFP-ORIG']], 'NEK9_binding': [['BRF_W-MFP-UNDER', 'GP_M-MFP-UNDER', 'RF-MFP-SMOTE']], 'NEK9_inhibition': [['GP_M-MFP-SMOTE', 'RF-MFP-ORIG', 'BRF-MFP-UNDER']]}
P[('default_0.5', 'external')] = {'NEK2_binding': [['GP_M-MFP-UNDER'], ['GP_RBF-MFP-UNDER']], 'NEK2_inhibition': [['BRF-MFP-UNDER'], ['RF-MFP-SMOTE']], 'NEK3_binding': [['BRF-MFP-UNDER', 'RF-MFP-UNDER']],
    'NEK5_binding': [['BRF-MFP-UNDER'], ['RF-MFP-SMOTE', 'RF_W-MFP-ORIG']], 'NEK9_binding': [['GP_M-MFP-UNDER'], ['RF-MFP-SMOTE']], 'NEK9_inhibition': [['BRF-MFP-UNDER']]}   # INFERRED from her earlier external comments
P[('MCC_threshold', 'holdout')] = {'NEK2_binding': [['GP_M-MFP-UNDER', 'GP_RBF-MFP-ORIG']], 'NEK2_inhibition': [['RF-MFP-ORIG', 'GP_RBF-MFP-ORIG']], 'NEK3_binding': [['GP_RBF-MFP-UNDER', 'BRF-MFP-UNDER']],
    'NEK5_binding': [['RF_W-MFP-ORIG']], 'NEK9_binding': [['BRF-MFP-UNDER', 'RF-MFP-ORIG']], 'NEK9_inhibition': []}
P[('MCC_threshold', 'external')] = {'NEK2_binding': [['GP_M-MFP-UNDER', 'BRF_W-MFP-UNDER']], 'NEK2_inhibition': [['GP_RBF-MFP-ORIG']], 'NEK3_binding': [['GP_RBF-MFP-UNDER', 'RF-MFP-SMOTE']],
    'NEK5_binding': [['GP_RBF-MFP-ORIG']], 'NEK9_binding': [['RF_W-MFP-ORIG']], 'NEK9_inhibition': [['GP_RBF-MFP-SMOTE']]}
P[('BA_threshold', 'holdout')] = {'NEK2_binding': [['GP_RBF-MFP-ORIG']], 'NEK2_inhibition': [['RF_W-MFP-ORIG']], 'NEK3_binding': [['BRF-MFP-UNDER']], 'NEK5_binding': [['GP_RBF-MFP-SMOTE', 'RF_W-MFP-ORIG']],
    'NEK9_binding': [['GP_M-MFP-UNDER'], ['RF-MFP-ORIG']], 'NEK9_inhibition': [['RF-MFP-ORIG']]}
P[('BA_threshold', 'external')] = {'NEK2_binding': [['RF-MFP-ORIG'], ['GP_RBF-MFP-ORIG']], 'NEK2_inhibition': [['GP_M-MFP-UNDER', 'GP_M-MFP-ORIG']], 'NEK3_binding': [['RF-MFP-UNDER']],
    'NEK5_binding': [['BRF-MFP-UNDER']], 'NEK9_binding': [['RF_W-MFP-ORIG']], 'NEK9_inhibition': [['BRF-MFP-UNDER']]}
pr = [dict(regime=r, set=s, NEK=n, tier=i + 1, tied_n=len(tier), model=m) for (r, s), d in P.items() for n, tiers in d.items() for i, tier in enumerate(tiers) for m in tier]
PK = pd.DataFrame(pr); PK.to_csv(f"{OUT}/tables/picks_all_regimes.csv", index=False)

# ---- table: picks x datasets, metrics under which each pick is top (tied top) within its own regime/set
md = []
for (reg, st), d in P.items():
    sub = M[(M.regime == reg) & (M.set == st)]; tab = {}
    for nek, tiers in d.items():
        for i, tier in enumerate(tiers):
            for j, m in enumerate(tier):
                r = sub[(sub.NEK == nek) & (sub.model == m)].iloc[0]; top = [k for k in METRICS if r[f'rank_{k}'] == 1]
                tab.setdefault((f"tier {i+1}" + (' (tied)' if len(tier) > 1 else ''), j + 1), {})[nek] = f"{m}: " + (', '.join(top) if top else 'top in none')
    T = pd.DataFrame(tab).T.reindex(columns=NEKS).fillna(''); T.index = [f"{a} #{b}" for a, b in T.index]
    T.to_csv(f"{OUT}/tables/picks_selected_by_metric_{reg}_{st}.csv")
# ---- agreement: which metric reproduces the picks (mean rank of picks, picks inside top-k)
ag = []
for (reg, st), d in P.items():
    for nek, tiers in d.items():
        picks = [m for tier in tiers for m in tier]
        if not picks: continue
        sub = M[(M.regime == reg) & (M.set == st) & (M.NEK == nek)].set_index('model'); k = len(picks)
        for mt in METRICS:
            rr = sub[f'rank_{mt}']; ag.append(dict(regime=reg, set=st, NEK=nek, metric=mt, k=k, mean_rank_of_picks=rr.loc[picks].mean(), picks_in_top_k=int((rr.loc[picks] <= k).sum()), best_pick_rank=int(rr.loc[picks].min())))
AG = pd.DataFrame(ag); AG.to_csv(f"{OUT}/tables/picks_metric_agreement_all_regimes.csv", index=False)
pd.set_option('display.width', 250)
summ = AG.groupby(['regime', 'set', 'metric']).agg(mean_rank=('mean_rank_of_picks', 'mean'), top_k_hits=('picks_in_top_k', 'sum'), k_total=('k', 'sum'), datasets_with_a_pick_ranked_1=('best_pick_rank', lambda s: int((s == 1).sum())), n=('k', 'size')).reset_index()
summ.to_csv(f"{OUT}/tables/picks_metric_agreement_summary.csv", index=False)
for (reg, st), g in summ.groupby(['regime', 'set']):
    print(f"\n== {reg} / {st} (datasets with picks: {g.n.iloc[0]}): mean rank of picks (lower = better) | picks inside the metric's top-k | datasets where a pick is rank 1")
    print(g.sort_values('mean_rank')[['metric', 'mean_rank', 'top_k_hits', 'k_total', 'datasets_with_a_pick_ranked_1']].round(2).to_string(index=False))
# ---- trends by family / strategy / type
def fam(m): return 'GP' if m.startswith('GP') else 'RF-family'
def strat(m): return m.split('-')[2]
base = pd.Series(MFP); print('\nbaseline share among the 12 models: GP', round(np.mean([fam(m) == 'GP' for m in MFP]), 2), {s: round(np.mean([strat(m) == s for m in MFP]), 2) for s in STRAT_ORDER})
tr = []
for (reg, st), d in P.items():
    ms = [m for tiers in d.values() for tier in tiers for m in tier]
    for kind, f in (('family', fam), ('strategy', strat), ('model_type', lambda m: m.split('-')[0])):
        for k, v in pd.Series([f(m) for m in ms]).value_counts().items(): tr.append(dict(regime=reg, set=st, kind=kind, category=k, n=int(v), n_picks=len(ms), share=v / len(ms)))
TR = pd.DataFrame(tr); TR.to_csv(f"{OUT}/tables/picks_trends_family_strategy.csv", index=False)
for kind in ('family', 'strategy', 'model_type'):
    print(f"\n{kind} (share of picks):"); print(TR[TR.kind == kind].pivot_table(index='category', columns=['regime', 'set'], values='share').round(2).to_string())
# overlap: do holdout picks coincide with external bests?
ov = []
for reg in REG:
    for nek in NEKS:
        h = [m for tier in P[(reg, 'holdout')].get(nek, []) for m in tier]; e = [m for tier in P[(reg, 'external')].get(nek, []) for m in tier]
        ex = M[(M.regime == reg) & (M.set == 'external') & (M.NEK == nek)].set_index('model')
        if h: ov.append(dict(regime=reg, NEK=nek, holdout_picks_also_external_best=bool(set(h) & set(e)), external_best=','.join(e),
                             best_holdout_pick_external_rank_BA=int(ex.loc[h, 'rank_balanced_accuracy'].min()), best_holdout_pick_external_rank_MCC=int(ex.loc[h, 'rank_MCC'].min()), best_holdout_pick_external_rank_recall=int(ex.loc[h, 'rank_recall'].min()), best_holdout_pick_external_rank_precision=int(ex.loc[h, 'rank_precision'].min())))
OV = pd.DataFrame(ov); OV.to_csv(f"{OUT}/tables/picks_holdout_vs_external_transfer.csv", index=False); print('\n', OV.groupby('regime').agg(n=('NEK', 'size'), overlap=('holdout_picks_also_external_best', 'sum'), med_ext_rank_BA=('best_holdout_pick_external_rank_BA', 'median'), med_ext_rank_MCC=('best_holdout_pick_external_rank_MCC', 'median')).to_string())
# figure
fig, ax = plt.subplots(1, 2, figsize=(11, 4)); cols = {'ORIG': '#8da0cb', 'UNDER': '#66c2a5', 'SMOTE': '#fc8d62'}
for a, kind, cats in ((ax[0], 'strategy', STRAT_ORDER), (ax[1], 'family', ['RF-family', 'GP'])):
    piv = TR[TR.kind == kind].pivot_table(index=['regime', 'set'], columns='category', values='share', fill_value=0).reindex(columns=cats)
    piv = piv.reindex([(r, s) for r in REG for s in ('holdout', 'external')]); piv.index = [f"{r.replace('_threshold', '').replace('default_', '')}\n{s}" for r, s in piv.index]
    piv.plot.bar(stacked=True, ax=a, color=[cols.get(c, '#999999') if kind == 'strategy' else {'RF-family': '#a6761d', 'GP': '#7570b3'}[c] for c in cats], rot=0); a.set_title(f"share of picks by {kind}", fontsize=9); a.tick_params(labelsize=7); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/tables/picks_trends_family_strategy.png", dpi=130)

# ================= extended trend analysis =================
kind_of = lambda n: 'binding' if n.endswith('binding') else 'inhibition'
exp_n = {'family': {c: sum(fam(m) == c for m in MFP) for c in ('RF-family', 'GP')}, 'strategy': {c: sum(strat(m) == c for m in MFP) for c in STRAT_ORDER}, 'model_type': {c: sum(m.split('-')[0] == c for m in MFP) for c in TYPE_ORDER}}
vote = []
for (reg, st), d in P.items():
    for nek, tiers in d.items():
        ms = [m for tier in tiers for m in tier]
        for m in ms: vote.append(dict(regime=reg, set=st, NEK=nek, dtype=kind_of(nek), model=m, family=fam(m), strategy=strat(m), model_type=m.split('-')[0], weight=1 / len(ms)))
V = pd.DataFrame(vote); V.to_csv(f"{OUT}/tables/picks_votes_fractional.csv", index=False)
res = []
for (reg, st), g in V.groupby(['regime', 'set']):
    ndat = g.NEK.nunique()
    for kind in ('family', 'strategy', 'model_type'):
        for c, n_models in exp_n[kind].items():
            sub = g[g[kind] == c]
            res.append(dict(regime=reg, set=st, kind=kind, category=c, n_models_in_category=n_models, datasets_with_picks=ndat, picks_unweighted=len(sub), picks_share_unweighted=len(sub) / len(g), votes_fractional=sub.weight.sum(), expected_votes_if_uniform=ndat * n_models / 12,
                            obs_over_exp=sub.weight.sum() / (ndat * n_models / 12), datasets_with_at_least_one_pick=sub.NEK.nunique()))
RS = pd.DataFrame(res); RS.to_csv(f"{OUT}/tables/picks_trends_observed_vs_uniform.csv", index=False)
for kind in ('strategy', 'family', 'model_type'):
    print(f"\n{kind}: fractional votes (obs/expected-if-uniform) per pick set; datasets with picks in brackets")
    t = RS[RS.kind == kind].assign(txt=lambda x: x.votes_fractional.round(1).astype(str) + ' (' + x.obs_over_exp.round(2).astype(str) + 'x)').pivot(index='category', columns=['regime', 'set'], values='txt'); print(t.to_string())
db = V.groupby(['regime', 'set', 'dtype', 'strategy']).weight.sum().unstack('strategy').fillna(0).round(1); print('\nstrategy votes by dataset type:'); print(db.to_string())
dfam = V.groupby(['regime', 'set', 'dtype', 'family']).weight.sum().unstack('family').fillna(0).round(1); print(dfam.to_string())
db.to_csv(f"{OUT}/tables/picks_trends_by_dataset_type_strategy.csv"); dfam.to_csv(f"{OUT}/tables/picks_trends_by_dataset_type_family.csv")
# holdout -> external consistency per regime: shared model / family / strategy / model type, and external rank of holdout picks
cons = []
for reg in REG:
    for nek in NEKS:
        h = [m for tier in P[(reg, 'holdout')].get(nek, []) for m in tier]; e = [m for tier in P[(reg, 'external')].get(nek, []) for m in tier]
        if not h: continue
        ex = M[(M.regime == reg) & (M.set == 'external') & (M.NEK == nek)].set_index('model')
        cons.append(dict(regime=reg, NEK=nek, holdout_picks=','.join(h), external_best=','.join(e), same_model=bool(set(h) & set(e)), shares_model_type=bool({m.split('-')[0] for m in h} & {m.split('-')[0] for m in e}),
                         shares_strategy=bool({strat(m) for m in h} & {strat(m) for m in e}), shares_family=bool({fam(m) for m in h} & {fam(m) for m in e}),
                         **{f"ext_rank_of_best_holdout_pick_{k}": int(ex.loc[h, f'rank_{k}'].min()) for k in ('recall', 'precision', 'balanced_accuracy', 'MCC', 'F1')},
                         **{f"ext_mean_rank_of_holdout_picks_{k}": float(ex.loc[h, f'rank_{k}'].mean()) for k in ('balanced_accuracy', 'MCC')}))
CO = pd.DataFrame(cons); CO.to_csv(f"{OUT}/tables/picks_holdout_to_external_consistency.csv", index=False)
print('\nholdout -> external consistency (datasets with a holdout pick):'); print(CO.groupby('regime')[['same_model', 'shares_model_type', 'shares_strategy', 'shares_family']].sum().assign(n=CO.groupby('regime').size()).to_string())
print(CO.groupby('regime')[[c for c in CO.columns if c.startswith('ext_rank_of_best')]].median().to_string())
# figure: fractional votes heatmaps
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for a, kind, order in ((ax[0], 'strategy', STRAT_ORDER), (ax[1], 'model_type', TYPE_ORDER)):
    z = RS[RS.kind == kind].pivot(index='category', columns=['regime', 'set'], values='obs_over_exp').reindex(order)[[(r, s) for r in REG for s in ('holdout', 'external')]]
    im = a.imshow(z.values, cmap='PuOr_r', vmin=0, vmax=3, aspect='auto'); a.set_yticks(range(len(order)), order, fontsize=8); a.set_xticks(range(6), [f"{r.replace('_threshold', '').replace('default_', '')}\n{s}" for r, s in z.columns], fontsize=7)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]): a.text(j, i, f"{z.values[i, j]:.1f}x", ha='center', va='center', fontsize=7)
    a.set_title(f"{kind}: fractional pick votes / expected if picks uniform over the 12 models", fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.8, label='observed / expected (1 = uniform)'); fig.savefig(f"{OUT}/tables/picks_trends_obs_over_expected.png", dpi=130, bbox_inches='tight')
# markdown summary: which metric predicts picks
lines = ["| metric | " + " | ".join(f"{r} {s}" for r in REG for s in ('holdout', 'external')) + " |", "|---|" + "---|" * 6]
cell = lambda r, s, mt: (lambda x: f"{x.mean_rank:.2f} ({int(x.top_k_hits)}/{int(x.k_total)}; {int(x.datasets_with_a_pick_ranked_1)}/{int(x.n)})")(summ[(summ.regime == r) & (summ.set == s) & (summ.metric == mt)].iloc[0])
for mt in sorted(METRICS, key=lambda m: summ[summ.metric == m].mean_rank.mean()): lines.append(f"| {mt} | " + " | ".join(cell(r, s, mt) for r in REG for s in ('holdout', 'external')) + " |")
open(f"{OUT}/tables/picks_which_metric_predicts_summary.md", 'w').write("Cell = mean rank of her picks under that metric across datasets (lower better) (picks inside the metric's top-k / all picks; datasets where a pick is rank 1 / datasets with picks)\n\n" + "\n".join(lines) + "\n")
print('\n'.join(lines))
