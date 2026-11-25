"""Separation tables, threshold-based clustermaps. Thresholds come from k-fold OOF predictions (threshold branch paper_results/*_kfold_thresholds.csv,
criteria balanced_accuracy and mcc, chosen on the 80% training partition only -> no holdout/external leakage)."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import os
import numpy as np, pandas as pd, seaborn as sns
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from scipy.cluster.hierarchy import linkage, leaves_list
from sklearn.metrics import roc_auc_score
from common_p import *

TH = f"{REPO}/paper_results"
C, Pw, MODELS = load()
SETS = {'mfp12': [m for m in MODELS if '-MFP-' in m], 'all24': MODELS}
NEKS = ['NEK2_binding', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK2_inhibition', 'NEK9_inhibition']

# ---- thresholds
t = pd.concat([pd.read_csv(f"{TH}/{f}_kfold_thresholds.csv") for f in ('RF', 'GP')])
t = t[t.model_spec.isin(TYPE_ORDER) & t.criterion.isin(['balanced_accuracy', 'mcc'])].copy()
t['m'] = [mname(a, b, c) for a, b, c in zip(t.model_spec, t.feat_type, t.strategy)]
T = t.pivot_table(index=['NEK', 'm'], columns='criterion', values='threshold', aggfunc='first').rename(columns={'balanced_accuracy': 't_bal_acc', 'mcc': 't_mcc'})
rows = []
for (nek, st), g in C.groupby(level=['NEK', 'set']):
    p = Pw.loc[(nek, st)]
    for m in MODELS:
        r = dict(NEK=nek, set=st, model=m, t_bal_acc=T.loc[(nek, m), 't_bal_acc'], t_mcc=T.loc[(nek, m), 't_mcc'], p_min=p[m].min(), p_max=p[m].max(), p_sd=p[m].std())
        for k in ('bal_acc', 'mcc'):
            tt = r[f't_{k}']; r[f'frac_called_{k}'] = float((p[m] >= tt).mean())
        flags = []
        if r['p_max'] < 0.5: flags.append('p never reaches 0.5 (default call impossible)')
        if r['p_sd'] < 0.03: flags.append('p nearly constant (sd<0.03)')
        if abs(p[m].median() - 0.5) < 0.03 and r['p_sd'] < 0.1: flags.append('p ~ 0.5 for most compounds')
        r['flags'] = '; '.join(flags); rows.append(r)
TH_DF = pd.DataFrame(rows); TH_DF.to_csv(f"{OUT}/tables/thresholds_per_model_dataset.csv", index=False)
print(TH_DF[TH_DF['flags'] != ''].groupby(['model', 'flags']).size().to_string())
print(T.groupby('m')[['t_bal_acc', 't_mcc']].median().round(3).to_string())

# ---- Task 1: separation
SSET = {}
rows = []
for (nek, st), g in C.groupby(level=['NEK', 'set']):
    p = Pw.loc[(nek, st)].loc[g.droplevel(['NEK', 'set']).index]; y = g.true_label.values
    for m in MODELS:
        a, i = p[m].values[y == 1], p[m].values[y == 0]; tt = T.loc[(nek, m), 't_bal_acc']
        s = lambda v: np.where(v < tt, (v - tt) / tt, (v - tt) / (1 - tt))
        sd_pool = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(i) - 1) * i.var(ddof=1)) / (len(a) + len(i) - 2))
        rows.append(dict(NEK=nek, set=st, model=m, n_active=len(a), n_inactive=len(i), mean_p_active=a.mean(), mean_p_inactive=i.mean(), diff=a.mean() - i.mean(),
                         ratio_active_over_inactive=a.mean() / i.mean(), sd_p_active=a.std(ddof=1), sd_p_inactive=i.std(ddof=1), cohens_d=(a.mean() - i.mean()) / sd_pool,
                         roc_auc=roc_auc_score(y, p[m].values), t_bal_acc=tt, mean_s_active=s(a).mean(), mean_s_inactive=s(i).mean(),
                         frac_actives_p_above_t=(a >= tt).mean(), frac_inactives_p_below_t=(i < tt).mean()))
SEP = pd.DataFrame(rows); SEP.to_csv(f"{OUT}/tables/separation_per_model_dataset.csv", index=False)
for tag, cols in SETS.items():
    fig, ax = plt.subplots(1, 2, figsize=(13, 0.33 * len(cols) + 2))
    for a_, (val, ttl, kw) in zip(ax, (('cohens_d', "Cohen's d of p (actives vs inactives)", dict(cmap='viridis', center=None)),
                                       ('ratio_active_over_inactive', 'mean p actives / mean p inactives', dict(cmap='viridis', center=None)))):
        piv = SEP.pivot(index='model', columns=['set', 'NEK'], values=val).reindex(cols)
        piv = piv[[(s_, n_) for s_ in ('holdout', 'external') for n_ in NEKS]]
        piv.columns = [f"{s_[:3]} {n_.replace('NEK', '').replace('_binding', 'b').replace('_inhibition', 'i')}" for s_, n_ in piv.columns]
        sns.heatmap(piv, annot=True, fmt='.1f' if val == 'cohens_d' else '.0f', annot_kws={'size': 6}, cmap=kw['cmap'], ax=a_, cbar=True, linewidths=.3)
        a_.set_title(ttl, fontsize=9); a_.set_ylabel(''); a_.set_xlabel(''); a_.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/tables/separation_heatmap_{tag}.png", dpi=130); plt.close(fig)

# ---- Task 2: maps
SC = {'ORIG': '#8da0cb', 'UNDER': '#66c2a5', 'SMOTE': '#fc8d62'}
TC = {'RF': '#a6761d', 'RF_W': '#e6ab02', 'BRF': '#e7298a', 'BRF_W': '#f1a0c8', 'GP_M': '#1b9e77', 'GP_RBF': '#7570b3'}
def ordered(X, metric):
    if len(X) < 3: return list(X.index)
    return list(X.index[leaves_list(linkage(X.values.astype(float), 'average', metric=metric))])
def draw(g, p, nek, st, cols, crit, kind, fname):
    thr = np.array([T.loc[(nek, m), f't_{crit}'] for m in cols]); P_ = p[cols].values
    called = pd.DataFrame((P_ >= thr).astype(int), index=p.index, columns=cols)
    S = pd.DataFrame(np.where(P_ < thr, (P_ - thr) / thr, (P_ - thr) / (1 - thr)), index=p.index, columns=cols)
    X = called if kind == 'calls' else S; act = g.true_label == 1
    order = ordered(X[act], 'hamming' if kind == 'calls' else 'euclidean') + ordered(X[~act], 'hamming' if kind == 'calls' else 'euclidean')
    sh = g.loc[order]; X = X.loc[order]; called = called.loc[order]; na = int(act.sum()); ni = len(sh) - na
    cl = sh['cluster_0.4']; multi = cl[(cl >= 0) & sh.true_label.eq(1)].value_counts(); multi = multi[multi >= 2].index
    pal = dict(zip(multi, sns.color_palette('tab20', max(len(multi), 1))))
    rc = pd.DataFrame({'true label': sh.true_label.map({1: '#e07b00', 0: '#bbbbbb'}), 'Butina 0.4 cluster (>=2 actives)': [pal.get(c, '#ffffff') for c in cl]}, index=sh.index)
    ccol = pd.DataFrame({'strategy': [SC[m.split('-')[2]] for m in cols], 'model type': [TC[m.split('-')[0]] for m in cols]}, index=cols)
    kw = dict(cmap=['#f2f2f2', '#1f4e79'], vmin=0, vmax=1, cbar_pos=None) if kind == 'calls' else dict(cmap='RdBu_r', vmin=-1, vmax=1, center=0, cbar_pos=(0.93, 0.45, 0.015, 0.15))
    cm = sns.clustermap(X, row_cluster=False, col_cluster=(kind == 'calls'), row_colors=rc, col_colors=ccol, metric='hamming', method='average',
                        figsize=(10 if len(cols) > 12 else 8, 11), xticklabels=True, yticklabels=False, dendrogram_ratio=(0.0001, 0.08 if kind == 'calls' else 0.0001), rasterized=True, **kw)
    cm.ax_heatmap.tick_params(axis='x', labelsize=7); cm.ax_heatmap.set_ylabel(''); cm.ax_heatmap.set_xlabel(''); cm.ax_heatmap.axhline(na, color='k', lw=0.8)
    colorder = cm.dendrogram_col.reordered_ind if kind == 'calls' else list(range(len(cols))); n = len(cols); fs = 6 if n > 12 else 8
    for pos, j in enumerate(colorder):
        for lo, hi, rot in ((0, na, 0), (na, len(sh), 90 if n > 12 else 0)):
            cm.ax_heatmap.text(pos + 0.5, (lo + hi) / 2, f"{int(called[cols[j]].iloc[lo:hi].sum())}/{hi - lo}", ha='center', va='center', rotation=rot, fontsize=fs, fontweight='bold', color='white',
                               path_effects=[pe.withStroke(linewidth=2, foreground='black')])
    nm = 'balanced-accuracy' if crit == 'bal_acc' else 'MCC'
    ttl = (f"{nek} {st}: all {len(sh)} compounds, calls at each model's k-fold {nm}-optimal threshold" if kind == 'calls' else
           f"{nek} {st}: all {len(sh)} compounds, p standardised so the {nm} threshold = 0 (red above = active side, blue below; s in [-1,1]; columns not clustered)")
    cm.fig.suptitle(ttl + f"\nactives ({na}) on top of black line, inactives ({ni}) below; rows clustered within class; overlaid k/n = called active at the threshold / compounds in block", fontsize=7, y=1.015)
    cm.savefig(fname, dpi=120, bbox_inches='tight'); plt.close(cm.fig)
for crit in ('bal_acc', 'mcc'):
    for tag, cols in SETS.items():
        for kind in ('calls', 'pstd'):
            d = f"{OUT}/clustermaps_thr_{crit}_{tag}" if kind == 'calls' else f"{OUT}/clustermaps_thr_p_{crit}_{tag}"
            os.makedirs(d, exist_ok=True)
            for (nek, st), g in C.groupby(level=['NEK', 'set']):
                g2 = g.droplevel(['NEK', 'set']); draw(g2, Pw.loc[(nek, st)].loc[g2.index], nek, st, cols, crit, kind, f"{d}/clustermap_{kind}_{nek}_{st}.png")
print('done')
