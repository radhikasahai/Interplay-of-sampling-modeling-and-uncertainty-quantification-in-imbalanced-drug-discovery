"""Triplets for the 13 shared high-p NEK5 external inactives: query | nearest neighbour in the ORIG training set | nearest neighbour across all NEK5-binding compounds.
ORIG training set = the 'train' subset of datasets/ORIG/NEK5_binding_MFP_ORIG.csv (the holdout/test rows are NOT in it). Ties in Tanimoto are broken by compound_id (ascending), deterministic."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator
from rdkit.Chem.Draw import rdMolDraw2D
from common_p import *

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); fp = lambda s: gen.GetFingerprint(Chem.MolFromSmiles(s))
T = pd.read_csv(f"{OUT}/tables/nek5_external_18_shared.csv"); T13 = T[T['called_active_ge10of12_at_0.5'] & T['called_active_12of12_at_MCC']].reset_index(drop=True); assert len(T13) == 13
ids18 = set(T.model_file_id); ids13 = set(T13.model_file_id)
C, Pw, MODELS = load(); ext = C.loc[('NEK5_binding', 'external')].reset_index()[['compound_id', 'base_rdkit_smiles', 'true_label']]
raw = pd.read_csv(f"{REPO}/datasets/0_external/20260306_round1_final_pIC50s_for_ML.csv").set_index('compound_id')
ext['value'] = [f"{'<' if raw.loc[c, 'NEK5_relation'] == '<' else ''}{raw.loc[c, 'NEK5_mean_pIC50']:.2f} pIC50" for c in ext.compound_id]; ext['pool'] = 'external'; ext['orig_id'] = raw.loc[ext.compound_id, 'r0_compound_id'].values
o = pd.read_csv(f"{REPO}/datasets/ORIG/NEK5_binding_MFP_ORIG.csv", usecols=['compound_id', 'base_rdkit_smiles', 'subset', 'active'])
dd = pd.read_csv(f"{REPO}/datasets/1_deduplicated/NEK5_binding_assay.csv", usecols=['compound_id', 'pct_binding']).set_index('compound_id')
o['value'] = [f"{dd.loc[c, 'pct_binding']:.0f}% binding" for c in o.compound_id]; o['pool'] = np.where(o.subset == 'test', 'holdout', 'train'); o['true_label'] = o.active; o['orig_id'] = ''
print(f"train/holdout 'active' = pct_binding >= ~50 (actives {dd.loc[o[o.active == 1].compound_id].pct_binding.min():.0f}-100%, inactives <= {dd.loc[o[o.active == 0].compound_id].pct_binding.max():.0f}%)")
cols = ['compound_id', 'orig_id', 'base_rdkit_smiles', 'pool', 'true_label', 'value']
allp = pd.concat([o[cols], ext[cols]]).reset_index(drop=True); train = allp[allp.pool == 'train'].reset_index(drop=True); trh = allp[allp.pool.isin(['train', 'holdout'])].reset_index(drop=True)
F = {id(x): [fp(s) for s in x.base_rdkit_smiles] for x in (allp, train, trh)}
def ranked(f, pool, exclude=None):
    s = np.array(DataStructs.BulkTanimotoSimilarity(f, F[id(pool)]))
    if exclude is not None: s[(pool.compound_id == exclude).values] = -1
    order = np.lexsort((pool.compound_id.values, -s)); return order, s    # sim desc, then compound_id asc
rows, items, same_flags = [], [], []
for r in T13.itertuples():
    f = fp(r.smiles); o1, s1 = ranked(f, train); o2, s2 = ranked(f, allp, r.model_file_id); o3, s3 = ranked(f, trh)
    n1, n2, n3 = train.iloc[o1[0]], allp.iloc[o2[0]], trh.iloc[o3[0]]
    d = dict(query=r.model_file_id, query_original_id=r.original_id, query_NEK5_pIC50=f"{r.NEK5_relation if isinstance(r.NEK5_relation, str) else ''}{r.NEK5_pIC50:.2f}", calls_BA_MCC_05=f"{r.BA}/{r.MCC}/{r.default05}")
    for k, (nn, ss, oo, nm) in enumerate(((n1, s1, o1, 'nn_orig_train'),)):
        d.update({f'{nm}_id': nn.compound_id, f'{nm}_set': nn.pool, f'{nm}_label': int(nn.true_label), f'{nm}_value': nn.value, f'{nm}_tanimoto': ss[oo[0]]})
    for j in (1, 2):
        nn = train.iloc[o1[j]]; d.update({f'nn{j+1}_orig_train_id': nn.compound_id, f'nn{j+1}_orig_train_label': int(nn.true_label), f'nn{j+1}_orig_train_value': nn.value, f'nn{j+1}_orig_train_tanimoto': s1[o1[j]]})
    d.update({'nn_orig_train+holdout_id': n3.compound_id, 'nn_orig_train+holdout_set': n3.pool, 'nn_orig_train+holdout_label': int(n3.true_label), 'nn_orig_train+holdout_tanimoto': s3[o3[0]]})
    d.update({'nn_all_id': n2.compound_id, 'nn_all_original_id': n2.orig_id, 'nn_all_set': n2.pool, 'nn_all_label': int(n2.true_label), 'nn_all_value': n2.value, 'nn_all_tanimoto': s2[o2[0]],
              'nn_all_is_one_of_the_18': n2.compound_id in ids18, 'nn_all_is_one_of_the_13': n2.compound_id in ids13, 'nn_all_same_as_nn_orig': n2.compound_id == n1.compound_id})
    rows.append(d); same_flags.append(n2.compound_id == n1.compound_id)
    ql = f"{r.model_file_id} | {r.original_id}\nexternal, true inactive\nNEK5 {r.NEK5_relation if isinstance(r.NEK5_relation, str) else ''}{r.NEK5_pIC50:.2f} pIC50\ncalls BA {r.BA}/MCC {r.MCC}/0.5 {r.default05} of 12"
    l1 = f"NN in ORIG train: {n1.compound_id}\ntrain, {'ACTIVE' if n1.true_label else 'inactive'}\n{n1.value}\nTanimoto {s1[o1[0]]:.2f}"
    l2 = f"NN across all{' (= same as ORIG NN)' if same_flags[-1] else ''}: {n2.compound_id}{' | ' + n2.orig_id if n2.orig_id else ''}\n{n2.pool}, {'ACTIVE' if n2.true_label else 'inactive'}\n{n2.value}\nTanimoto {s2[o2[0]]:.2f}"
    items += [(r.smiles, ql), (n1.base_rdkit_smiles, l1), (n2.base_rdkit_smiles, l2)]
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/tables/nek5_external_13_neighbors.csv", index=False)
pd.set_option('display.width', 320); pd.set_option('display.max_columns', 40)
print(R[['query', 'query_original_id', 'query_NEK5_pIC50', 'nn_orig_train_id', 'nn_orig_train_label', 'nn_orig_train_value', 'nn_orig_train_tanimoto', 'nn2_orig_train_label', 'nn2_orig_train_tanimoto', 'nn3_orig_train_label', 'nn3_orig_train_tanimoto',
         'nn_orig_train+holdout_id', 'nn_orig_train+holdout_set', 'nn_all_id', 'nn_all_original_id', 'nn_all_set', 'nn_all_label', 'nn_all_value', 'nn_all_tanimoto']].round(2).to_string(index=False))
print('\nORIG NN labels active/inactive:', int(R.nn_orig_train_label.sum()), '/', int((1 - R.nn_orig_train_label).sum()), '| 2nd NN active:', int(R.nn2_orig_train_label.sum()), '| 3rd NN active:', int(R.nn3_orig_train_label.sum()))
print('all-NN labels active/inactive:', int(R.nn_all_label.sum()), '/', int((1 - R.nn_all_label).sum()), '| pools:', R.nn_all_set.value_counts().to_dict(), '| is one of the 18:', int(R.nn_all_is_one_of_the_18.sum()), '| same as ORIG NN:', int(R.nn_all_same_as_nn_orig.sum()))
print('train+holdout NN differs from train NN for', int((R['nn_orig_train+holdout_id'] != R.nn_orig_train_id).sum()), 'of 13; holdout is nearest for', int((R['nn_orig_train+holdout_set'] == 'holdout').sum()))
print('Tanimoto to ORIG NN: min/median/max', R.nn_orig_train_tanimoto.min().round(2), R.nn_orig_train_tanimoto.median().round(2), R.nn_orig_train_tanimoto.max().round(2), '| to all-NN:', R.nn_all_tanimoto.min().round(2), R.nn_all_tanimoto.median().round(2), R.nn_all_tanimoto.max().round(2))
act_ext = R[(R.nn_all_set == 'external') & (R.nn_all_label == 1)]; print('queries whose nearest external neighbour is an ACTIVE external compound:', list(zip(act_ext['query'], act_ext.nn_all_id, act_ext.nn_all_original_id, act_ext.nn_all_value, act_ext.nn_all_tanimoto.round(2))))
opts = rdMolDraw2D.MolDrawOptions(); opts.legendFontSize = 15; W, H = 420, 330
for pg, start in enumerate((0, 7)):
    sub = items[start * 3:(start + 7) * 3]; n = len(sub) // 3
    img = Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s, _ in sub], molsPerRow=3, subImgSize=(W, H), legends=[l for _, l in sub], drawOptions=opts).convert('RGB'); dr = ImageDraw.Draw(img)
    for k in range(n):
        if same_flags[start + k]: dr.rectangle([2 * W + 3, k * H + 3, 3 * W - 4, (k + 1) * H - 4], outline=(123, 50, 148), width=8)   # purple frame: all-NN is the same compound as the ORIG NN
    img.save(f"{OUT}/grids_mfp/nek5_external_13_triplets_p{pg+1}.png")
