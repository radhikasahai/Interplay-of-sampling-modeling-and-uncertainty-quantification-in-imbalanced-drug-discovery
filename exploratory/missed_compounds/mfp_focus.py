"""MFP-only follow-up: per-model missed actives, UNDER/BRF check, clustermaps, missed-active grids by Butina cluster.
Run with the repo .venv. Reads tables/per_compound_calls_clusters.csv from missed_compounds.py."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from scipy.cluster.hierarchy import linkage, leaves_list
from rdkit import Chem
from rdkit.Chem import Draw

OUT = os.path.dirname(os.path.abspath(__file__))
CORE = f"{REPO}"
C = pd.read_csv(f"{OUT}/tables/per_compound_calls_clusters.csv")
MFP = [c for c in C.columns if '-MFP-' in c]
UB = [m for m in MFP if 'UNDER' in m]  # now 5 UNDER models incl. BRF, BRF_W
GROUPS = {'UNDER incl. BRF (5)': [m for m in MFP if 'UNDER' in m], 'BRF/BRF_W (2)': ['BRF-MFP-UNDER', 'BRF_W-MFP-UNDER'],
          'SMOTE (3)': [m for m in MFP if 'SMOTE' in m], 'other ORIG: RF,RF_W,GP_M,GP_RBF (4)': ['RF-MFP-ORIG', 'RF_W-MFP-ORIG', 'GP_M-MFP-ORIG', 'GP_RBF-MFP-ORIG']}
C['n_calls_MFP12'] = C[MFP].sum(axis=1)
A = C[C.true_label == 1].copy()

# ---- per-model recall / missed counts
rows = []
for (nek, st), g in A.groupby(['NEK', 'set']):
    r = dict(NEK=nek, set=st, n_actives=len(g))
    for m in MFP: r[f'missed_{m}'] = int((g[m] == 0).sum())
    for k, ms in GROUPS.items(): r[f'missed_by_all_{k}'] = int((g[ms].sum(axis=1) == 0).sum())
    r['missed_by_all_UNDER+BRF (5)'] = int((g[UB].sum(axis=1) == 0).sum())
    r['missed_by_all_12'] = int((g.n_calls_MFP12 == 0).sum()); r['missed_by_>=10of12'] = int((g.n_calls_MFP12 <= 2).sum())
    rows.append(r)
M = pd.DataFrame(rows); M.to_csv(f"{OUT}/tables/mfp_missed_actives_per_model.csv", index=False)
rec = A.groupby(['NEK', 'set'])[MFP].mean().round(2); rec.to_csv(f"{OUT}/tables/mfp_recall_per_model.csv")
pool = pd.DataFrame({s: A[A.set == s][MFP].mean() for s in ('holdout', 'external')}).round(2); pool['n_FP_rate_inactives_holdout'] = C[(C.true_label == 0) & (C.set == 'holdout')][MFP].mean().round(3)
pool['FP_rate_inactives_external'] = C[(C.true_label == 0) & (C.set == 'external')][MFP].mean().round(3)
pool.to_csv(f"{OUT}/tables/mfp_recall_fpr_pooled.csv")
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(pool.to_string()); print(M[['NEK', 'set', 'n_actives'] + [c for c in M.columns if c.startswith('missed_by')]].to_string(index=False))

# ---- clustermaps
sns.set_theme(style='white')
def ordered(X):
    if len(X) < 3: return list(X.index)
    return list(X.index[leaves_list(linkage(X.values.astype(float), 'average', metric='hamming'))])
def cmap_plot(g, nek, st, fname, with_inactive):
    act = g[g.true_label == 1]
    if with_inactive:
        ina = g[(g.true_label == 0) & (g.n_calls_MFP12 > 0)]
        order = ordered(act.set_index('compound_id')[MFP]) + ordered(ina.set_index('compound_id')[MFP])
        sh = g.set_index('compound_id').loc[order]; row_cluster = False
    else:
        sh = act.set_index('compound_id'); row_cluster = len(sh) > 2
    X = sh[MFP].astype(int)
    cl = sh['cluster_0.4']; multi = cl[(cl >= 0) & sh.true_label.eq(1)].value_counts(); multi = multi[multi >= 2].index
    pal = dict(zip(multi, sns.color_palette('tab20', max(len(multi), 1))))
    rc = pd.DataFrame({'true label': sh.true_label.map({1: '#e07b00', 0: '#bbbbbb'}),
                       'Butina 0.4 cluster (>=2 actives)': [pal.get(c, '#ffffff') for c in cl]}, index=sh.index)
    cm = sns.clustermap(X, row_cluster=row_cluster, col_cluster=True, row_colors=rc, metric='hamming', method='average',
                        cmap=['#f2f2f2', '#1f4e79'], vmin=0, vmax=1, figsize=(9, max(5, min(0.09 * len(X) + 3, 30))),
                        xticklabels=True, yticklabels=len(X) <= 70, cbar_pos=None, dendrogram_ratio=(0.12 if row_cluster else 0.0001, 0.1))
    cm.ax_heatmap.tick_params(axis='x', labelsize=7); cm.ax_heatmap.tick_params(axis='y', labelsize=5)
    cm.ax_heatmap.set_ylabel(''); 
    cm.fig.suptitle(f"{nek} {st} (MFP prod models): " + (f"{len(act)} actives, then {len(sh)-len(act)} inactives called active by >=1 model; rows clustered within true class" if with_inactive
                    else f"{len(act)} true actives, rows and columns clustered on calls") + "\ndark = predicted active; hamming, average linkage; colour bars: true label, Butina 0.4 cluster", fontsize=8, y=1.0)
    cm.savefig(fname, dpi=130); plt.close(cm.fig)
for (nek, st), g in C.groupby(['NEK', 'set']):
    cmap_plot(g, nek, st, f"{OUT}/clustermaps_mfp/clustermap_actives_{nek}_{st}.png", False)
    cmap_plot(g, nek, st, f"{OUT}/clustermaps_mfp/clustermap_all_{nek}_{st}.png", True)

# ---- grids of missed actives by cluster with nearest train active
def smi_lookup(nek):
    d = pd.read_csv(f"{CORE}/datasets/ORIG/{nek}_MFP_ORIG.csv", usecols=['compound_id', 'base_rdkit_smiles']); return d.set_index('compound_id').base_rdkit_smiles
def grid(items, fname, per_row=4, size=(300, 240), max_n=40):
    for page, i in enumerate(range(0, len(items), max_n)):
        sub = items[i:i + max_n]
        Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s, _ in sub], molsPerRow=per_row, subImgSize=size, legends=[l for _, l in sub]).save(
            fname if len(items) <= max_n else fname.replace('.png', f'_p{page+1}.png'))
summ = []
for (nek, st), g in A.groupby(['NEK', 'set']):
    look = smi_lookup(nek)
    for tag, mask in (('missed_by_all_UNDER_BRF5', g[UB].sum(axis=1) == 0), ('missed_by_ge10of12_MFP', g.n_calls_MFP12 <= 2)):
        sub = g[mask].sort_values(['cluster_0.4', 'n_calls_MFP12'])
        if sub.empty: continue
        items = []
        for r in sub.itertuples():
            items.append((r.base_rdkit_smiles, f"{r.compound_id} | cl{getattr(r, '_' + str(list(g.columns).index('cluster_0.4')+1))} 0.4 | {r.n_calls_MFP12}/12 MFP calls"))
            items.append((look.loc[r.nn_train_active_id], f"nearest train active {r.nn_train_active_id} | sim {r.nn_train_active_sim:.2f}"))
        grid(items, f"{OUT}/grids_mfp/{tag}_{nek}_{st}.png")
        summ.append(dict(NEK=nek, set=st, group=tag, n=len(sub), n_distinct_cluster_0_4=sub['cluster_0.4'].nunique(), n_unassigned_0_4=int((sub['cluster_0.4'] < 0).sum()),
                         n_with_train_active_in_cluster_0_4=int((sub['cl_n_train_active_0.4'] > 0).sum()), median_nn_train_active_sim=sub.nn_train_active_sim.median(),
                         largest_same_cluster_0_4=int(sub[sub['cluster_0.4'] >= 0]['cluster_0.4'].value_counts().max()) if (sub['cluster_0.4'] >= 0).any() else 0,
                         largest_same_cluster_0_6=int(sub[sub['cluster_0.6'] >= 0]['cluster_0.6'].value_counts().max()) if (sub['cluster_0.6'] >= 0).any() else 0,
                         ids=','.join(sub.compound_id)))
S = pd.DataFrame(summ); S.to_csv(f"{OUT}/tables/mfp_missed_active_clusters.csv", index=False); print(S.drop(columns='ids').to_string(index=False))
