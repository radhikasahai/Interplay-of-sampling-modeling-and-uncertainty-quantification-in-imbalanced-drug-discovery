"""The 18 NEK5 binding external inactives called active by >=10/12 MFP models at BOTH the BA and MCC thresholds."""
import numpy as np, pandas as pd, seaborn as sns
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.ML.Cluster import Butina
from scipy.cluster.hierarchy import linkage, leaves_list, fcluster
from scipy.spatial.distance import squareform
from common_p import *

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); fp = lambda s: gen.GetFingerprint(Chem.MolFromSmiles(s))
C, Pw, MODELS = load(); nek, st = 'NEK5_binding', 'external'
U = pd.read_csv(f"{OUT}/tables/nek5_external_inactives_high_p.csv").set_index('raw_compound_id')
S18 = U[U.in_MCC_set_ge10].copy(); ids = list(S18.index); assert len(ids) == 18
f18 = [fp(s) for s in S18.base_rdkit_smiles]
Sim = np.array([DataStructs.BulkTanimotoSimilarity(f, f18) for f in f18]); iu = np.triu_indices(18, 1)
print(f"pairwise Tanimoto among the 18: mean {Sim[iu].mean():.2f}, median {np.median(Sim[iu]):.2f}, min {Sim[iu].min():.2f}, max {Sim[iu].max():.2f}; share of pairs >= 0.5: {(Sim[iu] >= 0.5).mean():.2f}")

# hierarchical grouping (average linkage on 1 - Tanimoto), cut at distance 0.6 (mean similarity of linked groups >= 0.4)
Z = linkage(squareform(1 - Sim, checks=False), 'average'); grp = fcluster(Z, 0.6, criterion='distance'); order = leaves_list(Z)
S18['group'] = grp; print('groups at average-linkage distance 0.6:', sorted(pd.Series(grp).value_counts().tolist(), reverse=True), '| at 0.5:', sorted(pd.Series(fcluster(Z, 0.5, 'distance')).value_counts().tolist(), reverse=True))

# chance comparison
rng = np.random.default_rng(0)
ext_inact = C.loc[(nek, st)]; ext_inact = ext_inact[ext_inact.true_label == 0]
fall = {c: fp(s) for c, s in ext_inact.base_rdkit_smiles.items()}
def mean_pair(sel):
    f = [fall[c] for c in sel]; v = np.concatenate([DataStructs.BulkTanimotoSimilarity(f[i], f[:i]) for i in range(1, len(f))]); return v.mean()
obs = Sim[iu].mean()
for name, pool in (('other 280 external inactives', [c for c in fall if c not in ids]), ('the 91-set minus the 18 (73 BA-only)', [c for c in U.index if c not in ids])):
    draws = np.array([mean_pair(list(rng.choice(pool, 18, replace=False))) for _ in range(2000)])
    print(f"random 18 from {name} (n={len(pool)}): mean pairwise Tanimoto {draws.mean():.3f} +- {draws.std():.3f} (95% {np.percentile(draws, 2.5):.2f}-{np.percentile(draws, 97.5):.2f}); observed {obs:.3f}; share of draws >= observed {np.mean(draws >= obs):.4f}")
draws91 = np.array([mean_pair(list(rng.choice(list(U.index), 18, replace=False))) for _ in range(2000)])
print(f"random 18 from the full 91-set: {draws91.mean():.3f} +- {draws91.std():.3f}; share >= observed {np.mean(draws91 >= obs):.4f}")

# Butina cluster info (recompute on the full NEK5 dataset; labels reproduce the stored ones)
d = pd.read_csv(f"{CORE}/datasets/ORIG/{nek}_MFP_ORIG.csv", usecols=['compound_id', 'base_rdkit_smiles', 'subset', 'active']); d['fp'] = [fp(s) for s in d.base_rdkit_smiles]
def butina(fps, cut):
    dist = []
    for i in range(1, len(fps)): dist.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])))
    lab = np.empty(len(fps), int)
    for k, c in enumerate(Butina.ClusterData(dist, len(fps), cut, isDistData=True)): lab[list(c)] = k
    return lab
for c in (0.4, 0.6): d[f'cl{c}'] = butina(list(d.fp), c)
ext = C.loc[(nek, st)]; ext_act = ext[ext.true_label == 1]; dd = d.set_index('compound_id')
rows = []
for cid in ids:
    r = S18.loc[cid]; o = dict(model_file_id=cid, original_id=r.r0_compound_id, NEK5_pIC50=r.NEK5_pIC50, NEK5_relation=r.NEK5_relation if isinstance(r.NEK5_relation, str) else '', BA=int(r.n_called_bal), MCC=int(r.n_called_mcc), default05=int(r['n_called_0.5']),
                               nn_train_active_id=r.nn_train_active_id, nn_train_active_sim=r.nn_train_active_sim, series_group=int(r.group), smiles=r.base_rdkit_smiles)
    nn = dd.loc[r.nn_train_active_id]; o['nn_train_active_label'] = int(nn.active); o['nn_train_active_subset'] = nn.subset
    for c in (0.4, 0.6):
        cl = int(r[f'cluster_{c}']); o[f'cluster_{c}'] = cl
        if cl >= 0:
            m = d[d[f'cl{c}'] == cl]; ea = ext_act[ext_act[f'cluster_{c}'] == cl]
            o.update({f'cl{c}_size': len(m), f'cl{c}_train_actives': int(((m.subset == 'train') & (m.active == 1)).sum()), f'cl{c}_train_inactives': int(((m.subset == 'train') & (m.active == 0)).sum()), f'cl{c}_test': int((m.subset == 'test').sum()),
                      f'cl{c}_test_actives': int(((m.subset == 'test') & (m.active == 1)).sum()), f'cl{c}_external_actives_assigned': len(ea), f'cl{c}_is_marked_cluster(>=2 ext actives)': len(ea) >= 2})
        else: o.update({f'cl{c}_size': 0, f'cl{c}_train_actives': 0, f'cl{c}_train_inactives': 0, f'cl{c}_test': 0, f'cl{c}_test_actives': 0, f'cl{c}_external_actives_assigned': 0, f'cl{c}_is_marked_cluster(>=2 ext actives)': False})
    o['nn_train_active_in_same_cl0.4'] = bool(o['cluster_0.4'] >= 0 and nn[f'cl0.4'] == o['cluster_0.4']); o['nn_train_active_cl0.4'] = int(nn['cl0.4'])
    rows.append(o)
T = pd.DataFrame(rows).set_index('model_file_id').loc[[ids[i] for i in order]]; T.to_csv(f"{OUT}/tables/nek5_external_18_shared.csv")
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40)
print(T[['original_id', 'NEK5_pIC50', 'NEK5_relation', 'BA', 'MCC', 'default05', 'series_group', 'cluster_0.4', 'cl0.4_size', 'cl0.4_train_actives', 'cl0.4_train_inactives', 'cl0.4_external_actives_assigned', 'cluster_0.6', 'cl0.6_size', 'cl0.6_train_actives', 'cl0.6_train_inactives',
         'cl0.6_external_actives_assigned', 'nn_train_active_id', 'nn_train_active_sim', 'nn_train_active_in_same_cl0.4']].round(2).to_string())
# MCS per group >= 3
for gname, sub in S18.groupby('group'):
    if len(sub) >= 3:
        r_ = rdFMCS.FindMCS([Chem.MolFromSmiles(s) for s in sub.base_rdkit_smiles], timeout=20, ringMatchesRingOnly=True, completeRingsOnly=True)
        print(f"group {gname}: {len(sub)} cpds {list(sub.index)}; MCS {r_.numAtoms} atoms: {r_.smartsString}")
# similarity clustermap
cmx = sns.clustermap(pd.DataFrame(Sim, index=[f"{i} ({S18.loc[i].r0_compound_id})" for i in ids], columns=[f"{i} ({S18.loc[i].r0_compound_id})" for i in ids]), row_linkage=Z, col_linkage=Z, cmap='viridis', vmin=0, vmax=1, annot=True, fmt='.2f', annot_kws={'size': 5},
                     figsize=(11, 10), cbar_kws={'label': 'Tanimoto (Morgan r2, 2048)'})
cmx.ax_heatmap.tick_params(labelsize=7); cmx.fig.suptitle('Tanimoto similarity among the 18 shared high-p inactives (NEK5 binding external); average linkage on 1 - Tanimoto', fontsize=9, y=1.0)
cmx.savefig(f"{OUT}/grids_mfp/nek5_external_18_shared_tanimoto_clustermap.png", dpi=130, bbox_inches='tight'); plt.close(cmx.fig)
# grid, ordered by the similarity dendrogram
mols = [Chem.MolFromSmiles(S18.loc[ids[i]].base_rdkit_smiles) for i in order]
legs = []
for i in order:
    r = S18.loc[ids[i]]; rel = r.NEK5_relation if isinstance(r.NEK5_relation, str) else ''
    legs.append(f"{ids[i]} | {r.r0_compound_id}\nNEK5 pIC50 {rel}{r.NEK5_pIC50:.2f} | calls BA {int(r.n_called_bal)}/MCC {int(r.n_called_mcc)}/0.5 {int(r['n_called_0.5'])} of 12\nnn train active {r.nn_train_active_id} {r.nn_train_active_sim:.2f} | grp {int(r.group)}")
opts = rdMolDraw2D.MolDrawOptions(); opts.legendFontSize = 15
Draw.MolsToGridImage(mols, molsPerRow=6, subImgSize=(380, 330), legends=legs, drawOptions=opts).save(f"{OUT}/grids_mfp/nek5_external_inactives_18_shared.png")
