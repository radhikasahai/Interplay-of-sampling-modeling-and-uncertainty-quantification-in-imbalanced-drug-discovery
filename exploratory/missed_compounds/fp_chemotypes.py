"""Combine the external consistent-FP sets over the six datasets: chemotypes, presence in ORIG, repeats across NEKs, repeated nearest ORIG neighbours."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd
from collections import Counter
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D
from scipy.cluster.hierarchy import linkage, fcluster, leaves_list
from scipy.spatial.distance import squareform
from common_p import *

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); fp = lambda s: gen.GetFingerprint(Chem.MolFromSmiles(s))
RAW = f"{REPO}/datasets"; NEKS = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
A = pd.read_csv(f"{OUT}/tables/consistent_FP_combined.csv"); E = A[A.set == 'external'].copy()
print(f"external consistent-FP rows {len(E)}; unique compounds {E.compound.nunique()}; per dataset {E.dataset.value_counts().to_dict()}")
rep = E.groupby('compound').dataset.apply(list); print('FP in >1 dataset:', {k: v for k, v in rep.items() if len(v) > 1})
# pooled ORIG reference (train + holdout of every dataset) and the external set
tr = []
for n in NEKS:
    o = pd.read_csv(f"{RAW}/ORIG/{n}_MFP_ORIG.csv", usecols=['compound_id', 'base_rdkit_smiles', 'subset', 'active']); o['dataset'] = n; tr.append(o)
O = pd.concat(tr); Otrain = O[O.subset == 'train']
Ou = Otrain.groupby('base_rdkit_smiles').agg(ids=('compound_id', lambda s: ','.join(sorted(set(s))[:3])), n_datasets=('dataset', 'nunique'), any_active=('active', 'max')).reset_index()
print(f"ORIG pooled train unique compounds: {len(Ou)}")
ofp = [fp(s) for s in Ou.base_rdkit_smiles]
C, Pw, MODELS = load(); ext = C.loc[('NEK5_binding', 'external')].reset_index()[['compound_id', 'base_rdkit_smiles']]; efp = [fp(s) for s in ext.base_rdkit_smiles]
# external actives (any of the four NEKs >= 6) and all external compounds: how close to ORIG pooled train?
raw = pd.read_csv(f"{RAW}/0_external/20260306_round1_final_pIC50s_for_ML.csv").set_index('compound_id')
ext['max_sim_orig'] = [max(DataStructs.BulkTanimotoSimilarity(f, ofp)) for f in efp]
fpset = set(E.compound); ext['is_FP_any'] = ext.compound_id.isin(fpset)
ext['active_any'] = [(raw.loc[c, [f'{n}_mean_pIC50' for n in ('NEK2', 'NEK3', 'NEK5', 'NEK9')]] >= 6).any() for c in ext.compound_id]
for name, m in (('consistent FPs (union)', ext.is_FP_any), ('other external compounds', ~ext.is_FP_any), ('external actives on any NEK (>=6)', ext.active_any)):
    s = ext[m].max_sim_orig; print(f"max Tanimoto to pooled ORIG train, {name}: n {len(s)}, median {s.median():.2f}, share <0.5: {(s < 0.5).mean():.2f}, share >=0.6: {(s >= 0.6).mean():.2f}")
# chemotypes among the union (average linkage on 1 - Tanimoto, cut 0.6)
U = E.drop_duplicates('compound').reset_index(drop=True); ufp = [fp(s) for s in U.smiles]; Sim = np.array([DataStructs.BulkTanimotoSimilarity(f, ufp) for f in ufp])
Z = linkage(squareform(1 - Sim, checks=False), 'average'); U['chemotype'] = fcluster(Z, 0.6, 'distance')
rows = []
for k, g in U.groupby('chemotype'):
    idx = g.index.values; sub = Sim[np.ix_(idx, idx)]; med = idx[sub.mean(1).argmax()]
    sims_o = np.array([DataStructs.BulkTanimotoSimilarity(ufp[i], ofp) for i in idx]); fam_o = int((sims_o >= 0.6).any(0).sum()); fam_o5 = int((sims_o >= 0.5).any(0).sum())
    sims_e = np.array([DataStructs.BulkTanimotoSimilarity(ufp[i], efp) for i in idx]); fam_e = int((sims_e >= 0.6).any(0).sum())
    nn_o = sims_o.max(0); jo = int(sims_o.max(0).argmax()); 
    mcs = ''
    if len(g) >= 3:
        r = rdFMCS.FindMCS([Chem.MolFromSmiles(s) for s in g.smiles], timeout=15, ringMatchesRingOnly=True, completeRingsOnly=True); mcs = f"{r.numAtoms} atoms: {r.smartsString}"
    act_o = Ou.iloc[np.where((sims_o >= 0.6).any(0))[0]].any_active.mean() if fam_o else np.nan
    rows.append(dict(chemotype=k, n_FP_compounds=len(g), datasets=','.join(sorted({d for c in g.compound for d in rep[c]})), fp_ids=','.join(g.compound), median_nn_orig_pooled=float(sims_o.max(1).max() if False else np.median(sims_o.max(1))),
                     orig_pooled_train_compounds_within_0p6_of_a_member=fam_o, orig_within_0p5=fam_o5, frac_of_those_orig_active=act_o, external_compounds_within_0p6_of_a_member=fam_e, medoid_id=g.loc[med, 'compound'], medoid_smiles=g.loc[med, 'smiles'], mcs=mcs))
CH = pd.DataFrame(rows).sort_values('n_FP_compounds', ascending=False); CH.to_csv(f"{OUT}/tables/external_FP_chemotypes_union.csv", index=False)
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 30); pd.set_option('display.max_colwidth', 60)
print(f"\n{len(CH)} chemotypes among {len(U)} unique FP compounds (avg linkage 1-Tanimoto, cut 0.6):"); print(CH.drop(columns=['fp_ids', 'medoid_smiles', 'mcs']).round(2).to_string(index=False))
for _, r in CH[CH.n_FP_compounds >= 3].iterrows(): print(f"chemotype {r.chemotype} MCS {r.mcs}")
# repeated NN-orig
nn = E.groupby('nn_orig_train_id').agg(n_FP=('compound', 'size'), n_datasets=('dataset', 'nunique'), datasets=('dataset', lambda s: ','.join(sorted(set(s)))), label=('nn_orig_train_label', 'first'), value=('nn_orig_train_value', 'first'), med_tani=('nn_orig_train_tanimoto', 'median')).sort_values('n_FP', ascending=False)
nn.to_csv(f"{OUT}/tables/external_FP_repeated_nn_orig.csv"); print(f"\nNN-orig train IDs: {len(nn)} distinct for {len(E)} FP rows; IDs used by >=2 FPs: {(nn.n_FP >= 2).sum()} (covering {nn[nn.n_FP >= 2].n_FP.sum()} rows); used in >1 dataset: {(nn.n_datasets > 1).sum()}")
print(nn.head(12).round(2).to_string())
top = nn.head(8).index; tab = {}
# grid: top repeated NN-orig compounds with up to 3 of the FPs that picked them
smi = O.drop_duplicates('compound_id').set_index('compound_id').base_rdkit_smiles; items = []
for i in top:
    items.append((smi[i], f"NN-orig {i}: picked by {int(nn.loc[i, 'n_FP'])} FPs ({nn.loc[i, 'datasets']}); {nn.loc[i, 'value']}"))
    for _, r in E[E.nn_orig_train_id == i].sort_values('nn_orig_train_tanimoto', ascending=False).head(3).iterrows(): items.append((r.smiles, f"{r.compound} | {r.original_id}\n{r.dataset} Tanimoto {r.nn_orig_train_tanimoto:.2f}"))
    while len(items) % 4: items.append((smi[i], ''))   # pad rows
legs = [l for _, l in items]; ms = [Chem.MolFromSmiles(s) if l else Chem.MolFromSmiles('') for s, l in items]
opts = rdMolDraw2D.MolDrawOptions(); opts.legendFontSize = 15
Draw.MolsToGridImage(ms, molsPerRow=4, subImgSize=(380, 300), legends=legs, drawOptions=opts).save(f"{OUT}/grids_mfp/external_FP_repeated_nn_orig.png")
# grid of chemotype medoids with their nearest pooled-ORIG compound
items = []
for _, r in CH.iterrows():
    i = U.index[U.compound == r.medoid_id][0]; s = np.array(DataStructs.BulkTanimotoSimilarity(ufp[i], ofp)); j = int(s.argmax())
    items += [(r.medoid_smiles, f"chemotype {r.chemotype}: {r.n_FP_compounds} FPs ({r.datasets})\nmedoid {r.medoid_id}"), (Ou.base_rdkit_smiles[j], f"nearest ORIG (pooled): {Ou.ids[j]}\nTanimoto {s[j]:.2f}; ORIG family (>=0.6) {r.orig_pooled_train_compounds_within_0p6_of_a_member}, external family {r.external_compounds_within_0p6_of_a_member}")]
Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s, _ in items], molsPerRow=4, subImgSize=(380, 300), legends=[l for _, l in items], drawOptions=opts).save(f"{OUT}/grids_mfp/external_FP_chemotype_medoids_vs_orig.png")
