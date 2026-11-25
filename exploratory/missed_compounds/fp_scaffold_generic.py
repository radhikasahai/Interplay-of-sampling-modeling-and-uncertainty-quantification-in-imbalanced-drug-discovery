"""Do the 23 NEK3 binding consistent FPs fall into 3 obvious buckets (scaffold / MCS / fingerprint) or is there a spectrum?  Read-only analysis."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd, itertools, time
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, seaborn as sns
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdFMCS, Draw
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.cluster.hierarchy import linkage, fcluster, leaves_list
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score, adjusted_rand_score
import sys
DS = sys.argv[1]; ROOT = f'{REPO}'
import os
OUT = f'{MC}/umap_fp/fp_scaffold_analysis/{DS}'; os.makedirs(OUT, exist_ok=True)
P = pd.read_csv(f'{ROOT}/plots/paper_plots/paper_figs/fig_7_all_datasets/fig_7_pooled_clusters_{DS}.csv')
f = P[P.is_fp].drop_duplicates('compound_id').reset_index(drop=True).rename(columns={'butina': 'cluster_06'})
ft = pd.read_csv(f'{MC}/tables/consistent_FP_external_{DS}.csv'); pcol = [c for c in ft.columns if c.endswith('pIC50')][0]; f['pIC50'] = f.compound_id.map(ft.set_index('compound')[pcol])
f['cluster_04'] = -1
mols = [Chem.MolFromSmiles(s) for s in f.base_rdkit_smiles]; n = len(f); cl = f.cluster_06.values; ids = f.compound_id.values
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); fps = [gen.GetFingerprint(m) for m in mols]
T = np.array([DataStructs.BulkTanimotoSimilarity(a, fps) for a in fps])                      # Morgan Tanimoto SIMILARITY
# (a) Murcko scaffolds
exact = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols]; generic = [Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m))) for m in mols]
f['murcko'] = exact; f['murcko_generic'] = generic
sc = f.groupby(['cluster_06', 'murcko']).size().rename('n').reset_index().sort_values(['cluster_06', 'n'], ascending=[True, False]); sc.to_csv(f'{OUT}/murcko_scaffolds_per_cluster.csv', index=False)
print('exact Murcko scaffolds:', len(set(exact)), 'generic:', len(set(generic)), '; per 0.6 cluster', f.groupby('cluster_06').murcko.nunique().to_dict())
print('scaffolds shared across 0.6 clusters:', [s for s, g in f.groupby('murcko').cluster_06.nunique().items() if g > 1])
# (b) pairwise MCS fraction
P = dict(timeout=10, ringMatchesRingOnly=True, completeRingsOnly=True, atomCompare=rdFMCS.AtomCompare.CompareElements, bondCompare=rdFMCS.BondCompare.CompareAny)
M = np.eye(n); t0 = time.time(); to = 0
for i, j in itertools.combinations(range(n), 2):
    r = rdFMCS.FindMCS([mols[i], mols[j]], **P); to += int(r.canceled); M[i, j] = M[j, i] = r.numAtoms / min(mols[i].GetNumHeavyAtoms(), mols[j].GetNumHeavyAtoms())
print(f'pairwise MCS done in {time.time() - t0:.0f}s, {to} pairs hit the 10 s timeout')
pd.DataFrame(M, index=ids, columns=ids).round(3).to_csv(f'{OUT}/mcs_fraction_matrix.csv'); pd.DataFrame(T, index=ids, columns=ids).round(3).to_csv(f'{OUT}/tanimoto_similarity_matrix.csv')
# (c) hierarchical clustering, gaps, silhouettes, agreement with 0.6 clusters
res = {}
for nm, S in (('MCS fraction', M), ('Morgan Tanimoto similarity', T)):
    D = 1 - S; np.fill_diagonal(D, 0); Z = linkage(squareform(D, checks=False), 'average'); res[nm] = (D, Z)
    print(f'\n{nm}: last merge heights (distance = 1 - similarity)', np.round(Z[-6:, 2], 3))
    rows = []
    for k in range(2, min(7, n)):
        lab = fcluster(Z, k, 'maxclust'); rows.append(dict(matrix=nm, k=k, silhouette=silhouette_score(D, lab, metric='precomputed'), ARI_vs_0p6_clusters=adjusted_rand_score(cl, lab), group_sizes=sorted(np.bincount(lab)[1:], reverse=True)))
    R = pd.DataFrame(rows); print(R.round(3).to_string(index=False)); res[nm + '_tab'] = R
    kk = len(set(cl)); labk = fcluster(Z, kk, 'maxclust'); print(f'contingency, {kk} groups (= number of 0.6 clusters) vs 0.6 cluster:\n', pd.crosstab(labk, cl))
pd.concat([res['MCS fraction_tab'], res['Morgan Tanimoto similarity_tab']]).round(3).to_csv(f'{OUT}/silhouette_ARI_by_k.csv', index=False)
def within_between(S):
    out = {}
    for a, b in itertools.combinations_with_replacement(sorted(set(cl)), 2):
        ia, ib = np.where(cl == a)[0], np.where(cl == b)[0]; v = S[np.ix_(ia, ib)]; v = v[np.triu_indices(len(ia), 1)] if a == b else v.ravel()
        out[f'{a}-{b}'] = (round(float(np.median(v)), 2), round(float(v.min()), 2), round(float(v.max()), 2)) if len(v) else None
    return out
wb = {'MCS fraction': within_between(M), 'Tanimoto similarity': within_between(T)}; print('\nwithin/between (median, min, max):', wb)
pd.DataFrame(wb).T.to_csv(f'{OUT}/within_between_similarity.csv')
# clustermaps
col06 = dict(zip(sorted(set(cl)), ['#c3a6e8', '#abdda4', '#abd9e9', '#fdd0a2', '#f4c2d7'])); pal04 = dict(zip([-1], sns.color_palette('tab10', 1)))
ann = pd.DataFrame({'0.6 cluster': [col06[c] for c in cl], '0.4 sub-cluster': [pal04[c] for c in f.cluster_04]}, index=ids)
orders = {}
for nm, S, fn in (('MCS fraction', M, 'mcs_fraction'), ('Morgan Tanimoto similarity', T, 'tanimoto_similarity')):
    D, Z = res[nm]; df = pd.DataFrame(S, index=ids, columns=ids)
    g = sns.clustermap(df, row_linkage=Z, col_linkage=Z, row_colors=ann, col_colors=ann, cmap='viridis', vmin=0, vmax=1, figsize=(8, 8), xticklabels=True, yticklabels=True, cbar_kws={'label': nm.replace('Morgan Tanimoto similarity','Tanimoto sim.')})
    g.ax_heatmap.tick_params(labelsize=5); g.fig.suptitle(f'23 NEK3 binding consistent FPs: {nm}, average linkage\n(row colours: 0.6 cluster lavender=0, green=1, blue=21; 0.4 sub-cluster)', fontsize=8, y=1.0)
    g.savefig(f'{OUT}/clustermap_{fn}.png', dpi=200, bbox_inches='tight'); plt.close('all'); orders[fn] = leaves_list(Z)
# (d) per-0.6-cluster MCS across all of its FPs, and grid in clustering order (MCS), highlighting each compound's match to its group's core
cores = {}
for g in sorted(set(cl)):
    idx = np.where(cl == g)[0]
    if len(idx) == 1: cores[g] = (mols[idx[0]].GetNumHeavyAtoms(), Chem.MolToSmiles(mols[idx[0]]), None); continue
    r = rdFMCS.FindMCS([mols[i] for i in idx], timeout=30, ringMatchesRingOnly=True, completeRingsOnly=True, atomCompare=rdFMCS.AtomCompare.CompareElements, bondCompare=rdFMCS.BondCompare.CompareAny)
    q = Chem.MolFromSmarts(r.smartsString); cores[g] = (r.numAtoms, r.smartsString, q)
    print(f'cluster {g}: MCS over all {len(idx)} FPs = {r.numAtoms} atoms (median heavy atoms {int(np.median([mols[i].GetNumHeavyAtoms() for i in idx]))}) canceled={r.canceled}\n   {r.smartsString}')
pd.DataFrame([dict(cluster_06=g, n_FPs=int((cl == g).sum()), mcs_atoms=v[0], mcs_smarts=v[1]) for g, v in cores.items()]).to_csv(f'{OUT}/mcs_per_cluster.csv', index=False)
D, Z = res['MCS fraction']; order = leaves_list(Z)
hl, ml = [], []; 
for i in order:
    q = cores[cl[i]][2]; match = mols[i].GetSubstructMatch(q) if q is not None else tuple(range(mols[i].GetNumHeavyAtoms())); hl.append(list(match)); ml.append(mols[i])
leg = [f'{ids[i]} | 0.6:{cl[i]} 0.4:{f.cluster_04[i]} | pIC50 {f.pIC50[i]}' for i in order]
img = Draw.MolsToGridImage(ml, molsPerRow=4, subImgSize=(300, 240), legends=leg, highlightAtomLists=hl)
open(f'{OUT}/fp_grid_clustering_order.png', 'wb').write(img.data if hasattr(img, 'data') else b''); 
if not hasattr(img, 'data'): img.save(f'{OUT}/fp_grid_clustering_order.png')
f.assign(mcs_order=pd.Series(range(n), index=order).reindex(range(n)).values).to_csv(f'{OUT}/fp_table.csv', index=False)
