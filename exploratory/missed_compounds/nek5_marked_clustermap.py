"""NEK5 binding external standardised-p clustermaps with a marker bar for the high-p inactive group (instead of the Butina bar).
Rows are ordered exactly as in clustermaps_thr_p_* (same code path: euclidean/average linkage within class, deterministic, no random state)."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd, seaborn as sns
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import linkage, leaves_list
from common_p import *

C, Pw, MODELS = load(); nek, st = 'NEK5_binding', 'external'
COLSETS = {'mfp12': [m for m in MODELS if '-MFP-' in m], 'all24': MODELS}
t = pd.concat([pd.read_csv(f"{REPO}/paper_results/{f}_kfold_thresholds.csv") for f in ('RF', 'GP')])
t = t[t.model_spec.isin(TYPE_ORDER) & t.criterion.isin(['balanced_accuracy', 'mcc'])].copy(); t['m'] = [mname(a, b, c) for a, b, c in zip(t.model_spec, t.feat_type, t.strategy)]
T = t.pivot_table(index=['NEK', 'm'], columns='criterion', values='threshold', aggfunc='first')
grp = pd.read_csv(f"{OUT}/tables/nek5_external_inactives_high_p.csv").set_index('raw_compound_id'); grp = grp[grp.in_MCC_set_ge10]   # the 18 inactives shared by the BA and MCC sets
SC = {'ORIG': '#8da0cb', 'UNDER': '#66c2a5', 'SMOTE': '#fc8d62'}; TC = {'RF': '#a6761d', 'RF_W': '#e6ab02', 'BRF': '#e7298a', 'BRF_W': '#f1a0c8', 'GP_M': '#1b9e77', 'GP_RBF': '#7570b3'}
BOTH = '#7b3294'
g = C.loc[(nek, st)]
ordered = lambda X: list(X.index[leaves_list(linkage(X.values.astype(float), 'average', metric='euclidean'))])
for tag, cols in COLSETS.items():
    p = Pw.loc[(nek, st)].loc[g.index, cols]
    for crit, nm in (('balanced_accuracy', 'bal_acc'), ('mcc', 'mcc')):
        thr = np.array([T.loc[(nek, m), crit] for m in cols]); P_ = p.values
        S = pd.DataFrame(np.where(P_ < thr, (P_ - thr) / thr, (P_ - thr) / (1 - thr)), index=p.index, columns=cols); called = pd.DataFrame((P_ >= thr).astype(int), index=p.index, columns=cols)
        act = g.true_label == 1; order = ordered(S[act]) + ordered(S[~act]); sh = g.loc[order]; X = S.loc[order]; called = called.loc[order]; na = int(act.sum()); ni = len(sh) - na
        pos_of = {c: i for i, c in enumerate(sh.index)}; mark = ['#ffffff'] * len(sh)
        for cid, r in grp.iterrows(): mark[pos_of[cid]] = BOTH
        rows_m = sorted(pos_of[c] for c in grp.index); rows_b = rows_m
        nruns = lambda r: 1 + int((np.diff(r) > 1).sum())
        print(f"{tag} {nm}: marked rows {len(rows_m)}; inactive block rows {na}..{len(sh)-1}; marked span {rows_m[0]}..{rows_m[-1]} ({rows_m[-1]-rows_m[0]+1} rows, {len(rows_m)/(rows_m[-1]-rows_m[0]+1):.0%} of span marked); "
              f"contiguous runs {nruns(rows_m)}; "
              f"unmarked inactives inside span: {rows_m[-1]-rows_m[0]+1-len(rows_m)}")
        for ticks in (False, True):
            rc = pd.DataFrame({'true label': sh.true_label.map({1: '#e07b00', 0: '#bbbbbb'}), 'high-p inactive group': mark}, index=sh.index)
            ccol = pd.DataFrame({'strategy': [SC[m.split('-')[2]] for m in cols], 'model type': [TC[m.split('-')[0]] for m in cols]}, index=cols)
            n = len(cols)
            cm = sns.clustermap(X, row_cluster=False, col_cluster=False, row_colors=rc, col_colors=ccol, cmap='RdBu_r', vmin=-1, vmax=1, center=0, figsize=(10 if n > 12 else 9, 11), xticklabels=True, yticklabels=False,
                                cbar_pos=(0.93, 0.45, 0.015, 0.15), dendrogram_ratio=(0.0001, 0.0001), rasterized=True)
            ax = cm.ax_heatmap; ax.tick_params(axis='x', labelsize=7); ax.set_ylabel(''); ax.set_xlabel(''); ax.axhline(na, color='k', lw=0.8)
            for pos, m in enumerate(cols):
                for lo, hi, rot in ((0, na, 0), (na, len(sh), 90 if n > 12 else 0)):
                    ax.text(pos + 0.5, (lo + hi) / 2, f"{int(called[m].iloc[lo:hi].sum())}/{hi - lo}", ha='center', va='center', rotation=rot, fontsize=6 if n > 12 else 8, fontweight='bold', color='white',
                            path_effects=[pe.withStroke(linewidth=2, foreground='black')])
            if ticks:   # tick marks at the right edge of the heatmap for every marked row
                for r_ in rows_m: ax.plot([n, n + 0.35], [r_ + 0.5, r_ + 0.5], color=BOTH, lw=0.8, clip_on=False)
            ax.legend(handles=[Patch(color=BOTH, label=f'the {len(rows_m)} inactives called active by >=10/12 MFP models at BOTH the BA and MCC thresholds')],
                      loc='upper center', bbox_to_anchor=(0.5, -0.12), fontsize=7, frameon=False)
            name = 'balanced-accuracy' if crit == 'balanced_accuracy' else 'MCC'
            cm.fig.suptitle(f"{nek} {st}: all {len(sh)} compounds, {n} {'MFP ' if tag == 'mfp12' else ''}models, p standardised so the {name} threshold = 0 (red = active side); columns not clustered\n"
                            f"actives ({na}) above black line, inactives ({ni}) below, rows clustered within class; marker bar = high-p inactive group (n={len(grp)}, defined on the 12 MFP models)", fontsize=7.5, y=1.0)
            cm.savefig(f"{OUT}/clustermaps_nek5_ext_marked18/clustermap_pstd_{nm}_{tag}_NEK5_binding_external_shared18{'_ticks' if ticks else ''}.png", dpi=130, bbox_inches='tight'); plt.close(cm.fig)
print('done')
