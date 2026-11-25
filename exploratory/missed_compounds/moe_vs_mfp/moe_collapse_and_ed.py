"""(a) holdout -> external collapse, MOE vs MFP; (b) error-detection ED-AUROC (SD, entropy, ADI), MOE vs MFP.
ED conventions follow the paper (plots/paper_plots fig_8_table_4.ipynb): error = default-call prediction != true label; score = pred_prob_std_class1 (SD), pred_entropy, ADdist (higher = more uncertain, no sign flip);
'All' compounds and 'Active' (true actives only: FN vs TP); undefined when a config has no errors or only errors. ADI = stored ADdist (verified equal to a scratch recompute with plots/recompute_adi.py).
Pooled bootstrap: unit = unique compound (base_rdkit_smiles); a compound's rows (all datasets) are resampled together; MFP and MOE use the same resample (paired)."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[3])   # repo root
MC = str(_Path(__file__).resolve().parents[1])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
R = f"{REPO}"; PR = f"{R}/paper_results"; OUT = f"{MC}/moe_vs_mfp"
rng = np.random.default_rng(0); NEKS = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
def boot_mean(d, n=4000):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; m = [rng.choice(d, len(d)).mean() for _ in range(n)]; return np.percentile(m, 2.5), np.percentile(m, 97.5)
# =============== (a) collapse ===============
L = pd.read_csv(f"{OUT}/perf_prod_models_long.csv"); L['specificity'] = 2 * L.balanced_accuracy - L.recall
key = ['NEK', 'model_spec', 'strategy', 'feat', 'rule']
H, X = L[L.set == 'holdout'].set_index(key), L[L.set == 'external'].set_index(key); metrics = ['ROC_AUC', 'AP', 'recall', 'specificity', 'balanced_accuracy', 'MCC']
Cl = (H[metrics] - X[metrics]).dropna(how='all'); Cl.columns = [f"collapse_{m}" for m in metrics]; Cl = Cl.reset_index(); Cl['family'] = np.where(Cl.model_spec.str.startswith('GP'), 'GP', 'RF-family')
Cl['holdout_AUC'] = H.ROC_AUC.reindex(pd.MultiIndex.from_frame(Cl[key])).values; Cl['external_AUC'] = X.ROC_AUC.reindex(pd.MultiIndex.from_frame(Cl[key])).values
Cl['AUC_retained_frac'] = (Cl.external_AUC - 0.5) / (Cl.holdout_AUC - 0.5)
Cl.to_csv(f"{OUT}/collapse_per_config.csv", index=False)
W = Cl[Cl.rule == 'default'].pivot_table(index=['NEK', 'model_spec', 'strategy', 'family'], columns='feat', values=[f"collapse_{m}" for m in metrics] + ['holdout_AUC', 'external_AUC', 'AUC_retained_frac'])
rows = []
for rule in ('default', 'BA', 'MCC'):
    Wr = Cl[Cl.rule == rule].pivot_table(index=['NEK', 'model_spec', 'strategy'], columns='feat', values=[f"collapse_{m}" for m in metrics])
    for m in metrics:
        c = f"collapse_{m}"; both = Wr[[(c, 'MOE'), (c, 'MFP')]].dropna(); d = both[(c, 'MOE')] - both[(c, 'MFP')]; lo, hi = boot_mean(d)
        rows.append(dict(rule=rule, metric=m, n_pairs=len(d), mean_collapse_MFP=both[(c, 'MFP')].mean(), mean_collapse_MOE=both[(c, 'MOE')].mean(), mean_diff_MOE_minus_MFP=d.mean(), ci_lo=lo, ci_hi=hi, n_MOE_collapses_more=int((d > 1e-9).sum()), n_MOE_collapses_less=int((d < -1e-9).sum())))
CS = pd.DataFrame(rows); CS.to_csv(f"{OUT}/collapse_paired_summary.csv", index=False); print('== collapse = holdout - external (positive = performance lost on external) ==\n', CS.round(3).to_string(index=False))
W2 = Cl[Cl.rule == 'default'].pivot_table(index=['NEK', 'model_spec', 'strategy', 'family'], columns='feat', values=['collapse_ROC_AUC', 'collapse_balanced_accuracy', 'AUC_retained_frac', 'holdout_AUC', 'external_AUC']).dropna()
W2.columns = [f"{a}_{b}" for a, b in W2.columns]; W2 = W2.reset_index(); W2['d_collapse_AUC'] = W2.collapse_ROC_AUC_MOE - W2.collapse_ROC_AUC_MFP; W2['d_collapse_BA'] = W2.collapse_balanced_accuracy_MOE - W2.collapse_balanced_accuracy_MFP
W2.to_csv(f"{OUT}/collapse_paired_default_wide.csv", index=False)
for g in ('NEK', 'family', 'strategy'):
    print(f"\nAUC collapse by {g} (MFP, MOE, MOE-MFP) at the default call:"); print(W2.groupby(g)[['collapse_ROC_AUC_MFP', 'collapse_ROC_AUC_MOE', 'd_collapse_AUC', 'collapse_balanced_accuracy_MFP', 'collapse_balanced_accuracy_MOE']].mean().round(3).to_string())
fl = W2[(W2.holdout_AUC_MOE > 0.65) & (W2.holdout_AUC_MFP > 0.65)]; print(f"\nfloor-effect check: configs with holdout AUC > 0.65 for both (n={len(fl)}): mean AUC collapse MFP {fl.collapse_ROC_AUC_MFP.mean():.3f}, MOE {fl.collapse_ROC_AUC_MOE.mean():.3f}; retained fraction of (AUC-0.5): MFP {fl.AUC_retained_frac_MFP.median():.2f}, MOE {fl.AUC_retained_frac_MOE.median():.2f} (medians)")
# distribution shift per dataset in each space
import sys; sys.path.insert(0, f'{MC}'); 
from rdkit import Chem; from rdkit.Chem import rdFingerprintGenerator
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); morgan = lambda sm: np.array([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in sm], dtype=np.float32)
def tani(A, B): inter = A @ B.T; return inter / (A.sum(1)[:, None] + B.sum(1)[None, :] - inter + 1e-9)
def eu(A, B): return np.sqrt(np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0))
sh = []
for nek in NEKS:
    o = pd.read_csv(f"{R}/datasets/ORIG/{nek}_MOE_ORIG.csv"); fc = [c for c in o.columns if c not in ('NEK', 'compound_id', 'base_rdkit_smiles', 'subset', 'active')]; tr, ho = o[o.subset == 'train'], o[o.subset == 'test']; ex = pd.read_csv(f"{R}/datasets/0_external/{nek}_MOE_external.csv")
    keep = [c for c in fc if tr[c].std() > 1e-9]; Xtr, Xho, Xex = tr[keep].values, ho[keep].values, ex[keep].values
    mu_h, mu_e = Xho.mean(0), Xex.mean(0); sd_e = Xex.std(0)
    dm_h, dm_e = eu(Xho, Xtr).min(1), eu(Xex, Xtr).min(1); Mtr, Mho, Mex = morgan(tr.base_rdkit_smiles), morgan(ho.base_rdkit_smiles), morgan(ex.base_rdkit_smiles); dt_h, dt_e = (1 - tani(Mho, Mtr)).min(1), (1 - tani(Mex, Mtr)).min(1)
    sh.append(dict(NEK=nek, n_descriptors=len(keep), share_abs_mean_shift_gt1_external=(np.abs(mu_e) > 1).mean(), share_abs_mean_shift_gt0p5_external=(np.abs(mu_e) > 0.5).mean(), share_abs_mean_shift_gt1_holdout=(np.abs(mu_h) > 1).mean(), median_external_SD_in_train_SD=np.median(sd_e),
                   moe_nn_dist_external_over_holdout=np.median(dm_e) / np.median(dm_h), tanimoto_nn_dist_external_over_holdout=np.median(dt_e) / np.median(dt_h), moe_nn_dist_med_holdout=np.median(dm_h), moe_nn_dist_med_external=np.median(dm_e), tani_nn_dist_med_holdout=np.median(dt_h), tani_nn_dist_med_external=np.median(dt_e)))
SH = pd.DataFrame(sh); SH.to_csv(f"{OUT}/collapse_distribution_shift.csv", index=False); print('\n== distribution shift of the external set relative to train, per dataset ==\n', SH.round(2).to_string(index=False))
dc = Cl[(Cl.rule == 'default')].groupby(['NEK', 'feat']).collapse_ROC_AUC.mean().unstack('feat').reset_index().merge(SH, on='NEK')
for feat, col in (('MOE', 'share_abs_mean_shift_gt1_external'), ('MOE', 'moe_nn_dist_external_over_holdout'), ('MFP', 'tanimoto_nn_dist_external_over_holdout')):
    print(f"Spearman across the 6 datasets: mean {feat} AUC collapse vs {col}: {spearmanr(dc[feat], dc[col])[0]:.2f}")
dc.to_csv(f"{OUT}/collapse_vs_shift_by_dataset.csv", index=False)
# =============== (b) ED-AUROC ===============
P = []
for fam in ('RF', 'GP'):
    for st in ('holdout', 'external'):
        d = pd.read_csv(f"{PR}/all_{fam}_prod_{st}_preds.csv", usecols=['NEK', 'compound_id', 'base_rdkit_smiles', 'feat_type', 'strategy', 'model_spec', 'true_label', 'prediction', 'pred_prob_std_class1', 'pred_entropy', 'ADdist']); d['set'] = st; P.append(d)
P = pd.concat(P, ignore_index=True); P['strategy'] = np.where(P.model_spec.isin(['BRF', 'BRF_W']), 'UNDER', P.strategy); P['err'] = (P.prediction != P.true_label).astype(int); P['cfg'] = P.model_spec + '|' + P.strategy
SC = {'SD': 'pred_prob_std_class1', 'entropy': 'pred_entropy', 'ADI': 'ADdist'}
rows = []
for (st, nek, ft, cfg), g in P.groupby(['set', 'NEK', 'feat_type', 'cfg']):
    for sub, gg in (('All', g), ('Active', g[g.true_label == 1])):
        e = gg.err.values
        r = dict(set=st, NEK=nek, feat=ft, cfg=cfg, compounds=sub, n=len(gg), n_errors=int(e.sum()), error_rate=e.mean())
        for k, c in SC.items(): r[f'ED_{k}'] = roc_auc_score(e, gg[c].values) if 0 < e.sum() < len(e) else np.nan
        rows.append(r)
E1 = pd.DataFrame(rows); E1.to_csv(f"{OUT}/ed_per_config.csv", index=False)
out = []
for (st, sub), g in E1.groupby(['set', 'compounds']):
    w = g.pivot_table(index=['NEK', 'cfg'], columns='feat', values=['ED_SD', 'ED_entropy', 'ED_ADI', 'error_rate', 'n_errors'])
    for k in ('SD', 'entropy', 'ADI'):
        both = w[[(f'ED_{k}', 'MOE'), (f'ED_{k}', 'MFP')]].dropna(); d = both[(f'ED_{k}', 'MOE')] - both[(f'ED_{k}', 'MFP')]; lo, hi = boot_mean(d)
        out.append(dict(set=st, compounds=sub, score=k, n_pairs=len(d), mean_ED_MFP=both[(f'ED_{k}', 'MFP')].mean(), mean_ED_MOE=both[(f'ED_{k}', 'MOE')].mean(), mean_diff_MOE_minus_MFP=d.mean(), ci_lo=lo, ci_hi=hi, n_MOE_better=int((d > 0).sum()), n_MOE_worse=int((d < 0).sum())))
ED = pd.DataFrame(out); ED.to_csv(f"{OUT}/ed_paired_summary.csv", index=False); print('\n== ED-AUROC, paired over NEK x config (SD, entropy, ADI as in the paper; default call) ==\n', ED.round(3).to_string(index=False))
a = E1[E1.compounds == 'All'].pivot_table(index=['set', 'NEK', 'cfg'], columns='feat', values=['ED_SD', 'ED_ADI', 'error_rate']).dropna()
a.columns = [f"{x}_{y}" for x, y in a.columns]; a = a.reset_index(); a['family'] = np.where(a.cfg.str.startswith('GP'), 'GP', 'RF-family'); a['strategy'] = a.cfg.str.split('|').str[1]
for g in ('NEK', 'family', 'strategy'):
    print(f"\nED-AUROC (All compounds) by {g}: MFP, MOE SD and ADI"); print(a.groupby(['set', g])[['ED_SD_MFP', 'ED_SD_MOE', 'ED_ADI_MFP', 'ED_ADI_MOE']].mean().round(3).unstack(0).to_string())
print('\nwhich UQ metric wins within each feature set (All compounds, mean over configs):'); print(E1[E1.compounds == 'All'].groupby(['set', 'feat'])[['ED_SD', 'ED_entropy', 'ED_ADI', 'error_rate']].mean().round(3).to_string())
# prevalence check: error-rate differences and matched comparison
a['d_err'] = a.error_rate_MOE - a.error_rate_MFP; a['d_ED_SD'] = a.ED_SD_MOE - a.ED_SD_MFP; a['d_ED_ADI'] = a.ED_ADI_MOE - a.ED_ADI_MFP
print('\nerror rate MOE vs MFP: mean', a.error_rate_MFP.mean().round(3), a.error_rate_MOE.mean().round(3), '| Spearman(d_err, d_ED_SD)', spearmanr(a.d_err, a.d_ED_SD)[0].round(2), '| Spearman(d_err, d_ED_ADI)', spearmanr(a.d_err, a.d_ED_ADI)[0].round(2))
mt = a[(a.d_err.abs() <= 0.03)]; print(f"matched error rates (|MOE-MFP| <= 0.03; n={len(mt)}): mean d_ED_SD {mt.d_ED_SD.mean():.3f}, d_ED_ADI {mt.d_ED_ADI.mean():.3f}")
a.to_csv(f"{OUT}/ed_paired_all_wide.csv", index=False)
# error-detection AP lift (prevalence-aware): AP of error detection / error rate
rows = []
for (st, nek, ft, cfg), g in P.groupby(['set', 'NEK', 'feat_type', 'cfg']):
    e = g.err.values
    if 0 < e.sum() < len(e): rows.append(dict(set=st, NEK=nek, feat=ft, cfg=cfg, error_rate=e.mean(), **{f'EDAP_lift_{k}': average_precision_score(e, g[c].values) / e.mean() for k, c in SC.items()}))
AP_ = pd.DataFrame(rows); print('\nED average-precision lift over the error rate (1 = chance):'); print(AP_.groupby(['set', 'feat'])[['EDAP_lift_SD', 'EDAP_lift_ADI', 'error_rate']].mean().round(2).to_string()); AP_.to_csv(f"{OUT}/ed_ap_lift_per_config.csv", index=False)
# pooled bootstrap over unique compounds: per set x config (pooled across the six NEK datasets), MFP vs MOE paired
B = 400; res = []
for st in ('holdout', 'external'):
    S = P[P.set == st]; comp_ids = {c: i for i, c in enumerate(S.base_rdkit_smiles.unique())}; nC = len(comp_ids); draws = rng.multinomial(nC, np.ones(nC) / nC, size=B)
    for cfg in sorted(S.cfg.unique()):
        gm = {ft: S[(S.cfg == cfg) & (S.feat_type == ft)] for ft in ('MFP', 'MOE')}; idx = {ft: gm[ft].base_rdkit_smiles.map(comp_ids).values for ft in gm}
        for sub in ('All', 'Active'):
            sel = {ft: (np.ones(len(gm[ft]), bool) if sub == 'All' else (gm[ft].true_label.values == 1)) for ft in gm}
            for k, c in SC.items():
                est = {}
                for ft in gm:
                    e = gm[ft].err.values[sel[ft]]; s = gm[ft][c].values[sel[ft]]
                    est[ft] = roc_auc_score(e, s) if 0 < e.sum() < len(e) else np.nan
                if np.isnan(est['MFP']) or np.isnan(est['MOE']): continue
                diffs = []
                for b in range(B):
                    v = {}
                    for ft in gm:
                        w_ = draws[b][idx[ft]][sel[ft]]; e = gm[ft].err.values[sel[ft]]; s = gm[ft][c].values[sel[ft]]
                        if w_[e == 1].sum() == 0 or w_[e == 0].sum() == 0: v[ft] = np.nan
                        else: v[ft] = roc_auc_score(e, s, sample_weight=w_)
                    diffs.append(v['MOE'] - v['MFP'])
                diffs = np.array(diffs); diffs = diffs[~np.isnan(diffs)]
                res.append(dict(set=st, cfg=cfg, compounds=sub, score=k, ED_MFP=est['MFP'], ED_MOE=est['MOE'], diff=est['MOE'] - est['MFP'], ci_lo=np.percentile(diffs, 2.5), ci_hi=np.percentile(diffs, 97.5), error_rate_MFP=gm['MFP'].err.mean(), error_rate_MOE=gm['MOE'].err.mean()))
PB = pd.DataFrame(res); PB.to_csv(f"{OUT}/ed_pooled_bootstrap_paired.csv", index=False)
PB['sig'] = np.where(PB.ci_lo > 0, 'MOE better', np.where(PB.ci_hi < 0, 'MOE worse', 'n.s.')); print('\n== pooled (all six datasets), compound bootstrap B=400: paired MOE - MFP ED-AUROC per config; counts of configs ==')
print(PB.groupby(['set', 'compounds', 'score']).agg(n_cfg=('diff', 'size'), mean_diff=('diff', 'mean'), MOE_better=('sig', lambda s: (s == 'MOE better').sum()), MOE_worse=('sig', lambda s: (s == 'MOE worse').sum()), ns=('sig', lambda s: (s == 'n.s.').sum())).round(3).to_string())
# figures
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2)); mk = {'ORIG': 'o', 'UNDER': 's', 'SMOTE': '^'}; cl = {'GP': '#7570b3', 'RF-family': '#a6761d'}
s_ = W2
for (fam, sg), g in s_.groupby(['family', 'strategy']): ax[0].scatter(g.collapse_ROC_AUC_MFP, g.collapse_ROC_AUC_MOE, marker=mk[sg], c=cl[fam], s=26, alpha=0.8, edgecolors='k', linewidths=0.3, label=f"{fam} {sg}")
lim = [-0.25, 0.4]; ax[0].plot(lim, lim, c='#999999', lw=0.8); ax[0].set_xlabel('AUC collapse (holdout - external), MFP'); ax[0].set_ylabel('AUC collapse, MOE'); ax[0].set_title(f'A  holdout-to-external AUC loss per config (n={len(s_)})\nabove diagonal = MOE loses more', fontsize=8); ax[0].legend(fontsize=6)
for k, (c, nm) in enumerate((('ED_SD', 'SD'), ('ED_ADI', 'ADI'))):
    for (fam, sg), g in a[a.set == 'external'].groupby(['family', 'strategy']): ax[1 + k].scatter(g[f'{c}_MFP'], g[f'{c}_MOE'], marker=mk[sg], c=cl[fam], s=26, alpha=0.8, edgecolors='k', linewidths=0.3)
    ax[1 + k].plot([0, 1], [0, 1], c='#999999', lw=0.8); ax[1 + k].set_xlabel(f'ED-AUROC ({nm}), MFP'); ax[1 + k].set_ylabel(f'ED-AUROC ({nm}), MOE'); ax[1 + k].set_title(f"{'BC'[k]}  external, all compounds: ED-AUROC with {nm}\nabove diagonal = MOE detects errors better", fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_collapse_and_ed_moe_vs_mfp.png", dpi=140)
