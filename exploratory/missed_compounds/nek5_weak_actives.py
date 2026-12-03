"""NEK5 binding external: true inactives (pIC50 below the 6 cutoff) that nearly all MFP models call active, i.e. weakly active compounds. Same group at BA / MCC thresholds and 0.5? What are they?
Uses the 9 final MFP models (12 minus GP_RBF) at >= 8 of 9, as in the paper (see consistent_fn_fp.py), and needs paper_results/{RF,GP}_kfold_thresholds.csv (not on main).
Run: python nek5_weak_actives.py (replaces the five earlier nek5_* scripts: hi_p_inactives, marked_clustermap, shared18, shared18_marked, shared13_neighbors)."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'grids', 'grids_mfp', 'heatmaps', 'moe_vs_mfp'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd
from collections import Counter
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator, rdFMCS
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from scipy.stats import spearmanr
from common_p import *

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); fp = lambda s: gen.GetFingerprint(Chem.MolFromSmiles(s))
C, Pw, MODELS = load(); MFP = [m for m in MODELS if '-MFP-' in m and not m.startswith('GP_RBF')]   # the 9 final MFP models
t = pd.concat([pd.read_csv(f"{REPO}/paper_results/{f}_kfold_thresholds.csv") for f in ('RF', 'GP')])
t = t[t.model_spec.isin(TYPE_ORDER) & t.criterion.isin(['balanced_accuracy', 'mcc'])].copy(); t['m'] = [mname(a, b, c) for a, b, c in zip(t.model_spec, t.feat_type, t.strategy)]
T = t.pivot_table(index=['NEK', 'm'], columns='criterion', values='threshold', aggfunc='first')
nek, st = 'NEK5_binding', 'external'
g = C.loc[(nek, st)]; g = g[g.true_label == 0]; p = Pw.loc[(nek, st)].loc[g.index, MFP]
out = g[['base_rdkit_smiles', 'cluster_0.4', 'cluster_0.6', 'nn_train_active_id', 'nn_train_active_sim']].copy()
for crit, nm in (('balanced_accuracy', 'bal'), ('mcc', 'mcc')):
    thr = np.array([T.loc[(nek, m), crit] for m in MFP]); P = p.values
    s = np.where(P < thr, (P - thr) / thr, (P - thr) / (1 - thr)); out[f'n_called_{nm}'] = (P >= thr).sum(1); out[f'mean_s_{nm}'] = s.mean(1)
out['n_called_0.5'] = (p.values >= 0.5).sum(1)

# (1) set definitions and overlap
lines = []
for k in (9, 8, 7):
    sets = {n: set(out.index[out[c] >= k]) for n, c in (('BA', 'n_called_bal'), ('MCC', 'n_called_mcc'), ('0.5', 'n_called_0.5'))}
    lines.append(f"called active by >= {k}/9: BA {len(sets['BA'])}, MCC {len(sets['MCC'])}, 0.5 {len(sets['0.5'])}; BA&MCC {len(sets['BA'] & sets['MCC'])} (Jaccard {len(sets['BA'] & sets['MCC'])/len(sets['BA'] | sets['MCC']):.2f}); "
                 f"MCC subset of BA: {sets['MCC'] <= sets['BA']}; MCC&0.5 {len(sets['MCC'] & sets['0.5'])}; BA&0.5 {len(sets['BA'] & sets['0.5'])}; 0.5-only {len(sets['0.5'] - sets['BA'] - sets['MCC'])}")
lines.append(f"Spearman of mean s, BA vs MCC, over all {len(out)} inactives: {spearmanr(out.mean_s_bal, out.mean_s_mcc)[0]:.3f}")
ba, mc = set(out.index[out.n_called_bal >= 8]), set(out.index[out.n_called_mcc >= 8])
out['group'] = np.where(out.index.isin(ba & mc), 'both (>=8/9)', np.where(out.index.isin(ba), 'BA only (>=8/9)', np.where(out.index.isin(mc), 'MCC only (>=8/9)', '')))
print('\n'.join(lines))

# train info
d = pd.read_csv(f"{CORE}/datasets/ORIG/{nek}_MFP_ORIG.csv", usecols=['compound_id', 'base_rdkit_smiles', 'subset', 'active']); d['fp'] = [fp(s) for s in d.base_rdkit_smiles]
tr = d[d.subset == 'train']; tri = tr[tr.active == 0]
out['nn_train_inactive_sim'] = [max(DataStructs.BulkTanimotoSimilarity(fp(s), list(tri.fp))) for s in out.base_rdkit_smiles]
U = out[out.group != ''].sort_values('mean_s_bal', ascending=False)

# raw pIC50
raw = pd.read_csv(f"{REPO}/datasets/0_external/20260306_round1_final_pIC50s_for_ML.csv").set_index('compound_id')
for n in ('NEK5', 'NEK2', 'NEK3', 'NEK9'): U[f'{n}_pIC50'] = raw.loc[U.index, f'{n}_mean_pIC50'].values; U[f'{n}_relation'] = raw.loc[U.index, f'{n}_relation'].values
U['source'] = raw.loc[U.index, 'source'].values; U['r0_compound_id'] = raw.loc[U.index, 'r0_compound_id'].values
U['raw_compound_id'] = U.index; U['in_BA_set_ge10'] = U.index.isin(ba); U['in_MCC_set_ge10'] = U.index.isin(mc)
U.reset_index().to_csv(f"{OUT}/tables/nek5_external_inactives_high_p.csv", index=False)
allin = out.copy(); allin['NEK5_pIC50'] = raw.loc[allin.index, 'NEK5_mean_pIC50'].values; allin['NEK5_relation'] = raw.loc[allin.index, 'NEK5_relation'].values

# (3) clusters: recompute Butina on the NEK5 dataset (same algorithm/order as before) to list members
def butina(fps, cut):
    dist = []
    for i in range(1, len(fps)): dist.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])))
    lab = np.empty(len(fps), int)
    for k, c in enumerate(Butina.ClusterData(dist, len(fps), cut, isDistData=True)): lab[list(c)] = k
    return lab
for c in (0.4, 0.6): d[f'cl{c}'] = butina(list(d.fp), c)
chk = C.loc[(nek, 'holdout')]; dd = d.set_index('compound_id'); print('cluster labels reproduce stored ones:', (dd.loc[chk.index, 'cl0.4'].values == chk['cluster_0.4'].values).all())
ext_act = C.loc[(nek, st)]; ext_act = ext_act[ext_act.true_label == 1]
for c in (0.4, 0.6):
    print(f"\n-- Butina {c}: clusters of the {len(U)}-compound set (union) and the {int((U.group.str.startswith('both')).sum())}-compound intersection")
    for grp_name, sub in (('union', U), ('both', U[U.group.str.startswith('both')])):
        vc = sub[f'cluster_{c}'].value_counts()
        print(grp_name, 'n', len(sub), 'unassigned', int((sub[f'cluster_{c}'] < 0).sum()), 'top clusters', vc.head(5).to_dict())
    for cl in U[f'cluster_{c}'].value_counts().head(4).index:
        if cl < 0: continue
        m = d[d[f'cl{c}'] == cl]; ea = ext_act[ext_act[f'cluster_{c}'] == cl]
        print(f" cluster {cl}: size {len(m)} (train {int((m.subset=='train').sum())}, test {int((m.subset=='test').sum())}), actives {int(m.active.sum())} [{','.join(m[m.active==1].compound_id)}], "
              f"external actives assigned {len(ea)} [{','.join(ea.index.get_level_values('compound_id') if len(ea) else [])}], external inactives of the set in it {int((U[f'cluster_{c}']==cl).sum())}")
# pairwise similarity, scaffolds, MCS
fps_u = [fp(s) for s in U.base_rdkit_smiles]
ps = np.concatenate([DataStructs.BulkTanimotoSimilarity(fps_u[i], fps_u[:i]) for i in range(1, len(fps_u))]); print(f"\npairwise Tanimoto within union: mean {ps.mean():.2f}, median {np.median(ps):.2f}")
core = U[U.group.str.startswith('both')]; fc = [fp(s) for s in core.base_rdkit_smiles]
pc = np.concatenate([DataStructs.BulkTanimotoSimilarity(fc[i], fc[:i]) for i in range(1, len(fc))]); print(f"pairwise Tanimoto within intersection ({len(core)}): mean {pc.mean():.2f}")
scaf = Counter(MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s)) for s in U.base_rdkit_smiles); print('Murcko scaffolds (union):', len(scaf), 'distinct; top', scaf.most_common(4))
scafc = Counter(MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s)) for s in core.base_rdkit_smiles); print('Murcko scaffolds (intersection):', len(scafc), 'distinct; top', scafc.most_common(3))
def mcs(sm, name):
    r = rdFMCS.FindMCS([Chem.MolFromSmiles(s) for s in sm], timeout=30, ringMatchesRingOnly=True, completeRingsOnly=True); print(f"MCS {name} ({len(sm)} mols): {r.numAtoms} atoms, timeout={r.canceled}: {r.smartsString}")
mcs(list(core.base_rdkit_smiles), 'intersection'); mcs(list(U.base_rdkit_smiles), 'union')
# pIC50 check
print("\nNEK5 pIC50 (active = mean pIC50 >= 6) for the union set:"); print(U.NEK5_pIC50.describe().round(2).to_string())
print('relation:', U.NEK5_relation.fillna('none').value_counts().to_dict(), '| 5.5<=pIC50<6:', int(((U.NEK5_pIC50 >= 5.5) & (U.NEK5_pIC50 < 6)).sum()), '| 5.0<=pIC50<6:', int(((U.NEK5_pIC50 >= 5) & (U.NEK5_pIC50 < 6)).sum()),
      '| intersection 5.5-6:', int(((core.NEK5_pIC50 >= 5.5) & (core.NEK5_pIC50 < 6)).sum()), 'of', len(core))
rest = allin[(allin.group == '')]; print('rest of external inactives: 5.5<=pIC50<6:', int(((rest.NEK5_pIC50 >= 5.5) & (rest.NEK5_pIC50 < 6)).sum()), 'of', len(rest), ' median pIC50 union vs rest:', round(U.NEK5_pIC50.median(), 2), round(rest.NEK5_pIC50.median(), 2))
print('other NEKs >=6 within union (NEK2/3/9):', {n: int((U[f'{n}_pIC50'] >= 6).sum()) for n in ('NEK2', 'NEK3', 'NEK9')})
print('source:', U.source.value_counts().to_dict())
cols = ['raw_compound_id', 'r0_compound_id', 'source', 'in_BA_set_ge10', 'in_MCC_set_ge10', 'NEK5_pIC50', 'NEK5_relation', 'NEK2_pIC50', 'NEK2_relation', 'NEK3_pIC50', 'NEK3_relation', 'NEK9_pIC50', 'NEK9_relation',
        'n_called_bal', 'n_called_mcc', 'n_called_0.5', 'mean_s_bal', 'mean_s_mcc', 'cluster_0.4', 'cluster_0.6', 'nn_train_active_id', 'nn_train_active_sim', 'nn_train_inactive_sim', 'base_rdkit_smiles']
U2 = U.sort_values('NEK5_pIC50', ascending=False)[cols]; U2.to_csv(f"{OUT}/tables/nek5_external_inactives_high_p.csv", index=False)
pd.set_option('display.width', 300); pd.set_option('display.max_rows', 200); pd.set_option('display.max_colwidth', 40)
print(U2.drop(columns=['base_rdkit_smiles']).round(2).to_string(index=False))

# (2) grids
def leg(i, r): return f"{i} [{r.group.split(' ')[0]}] BA {r.n_called_bal}/MCC {r.n_called_mcc}/0.5 {r['n_called_0.5']} of 9 | s {r.mean_s_bal:.2f} | nnAct {r.nn_train_active_id} {r.nn_train_active_sim:.2f} | nnInact {r.nn_train_inactive_sim:.2f} | pIC50 {r.NEK5_pIC50:.2f}{r.NEK5_relation if isinstance(r.NEK5_relation, str) else ''}"
items = [(r.base_rdkit_smiles, leg(i, r)) for i, r in U.iterrows()]
for pg, i in enumerate(range(0, len(items), 30)):
    Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s, _ in items[i:i+30]], molsPerRow=5, subImgSize=(320, 270), legends=[l for _, l in items[i:i+30]]).save(f"{OUT}/grids_mfp/nek5_external_inactives_high_p_p{pg+1}.png")
sub = U.head(20); tra = tr[tr.active == 1].set_index('compound_id'); pair = []
for i, r in sub.iterrows(): pair += [(r.base_rdkit_smiles, f"{i} [{r.group.split(' ')[0]}] BA {r.n_called_bal}/MCC {r.n_called_mcc} | pIC50 {r.NEK5_pIC50:.2f}"), (tra.loc[r.nn_train_active_id].base_rdkit_smiles, f"nearest train active {r.nn_train_active_id} | sim {r.nn_train_active_sim:.2f}")]
Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s, _ in pair], molsPerRow=4, subImgSize=(320, 270), legends=[l for _, l in pair]).save(f"{OUT}/grids_mfp/nek5_external_inactives_high_p_with_nearest_train_active.png")
print('groups:', U.group.value_counts().to_dict())
