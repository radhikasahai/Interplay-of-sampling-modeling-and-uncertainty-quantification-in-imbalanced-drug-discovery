"""Consistent false negatives: true actives called inactive (stored default call) by >= k of the 12 MFP production models; read-only."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd, os
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, Draw
ROOT = f'{REPO}'; OUT = f'{MC}/umap_fp/consistent_fn'; NEKS = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
cols = ['NEK', 'compound_id', 'feat_type', 'strategy', 'model_spec', 'true_label', 'prediction', 'ADdist']
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); fp = lambda s: gen.GetFingerprint(Chem.MolFromSmiles(s))
raw = pd.read_csv(f'{ROOT}/datasets/0_external/20260306_round1_final_pIC50s_for_ML.csv').set_index('compound_id')
D = {}
for sp in ('external', 'holdout'):
    E = pd.concat([pd.read_csv(f'{ROOT}/paper_results/all_{f}_prod_{sp}_preds.csv', usecols=cols) for f in ('RF', 'GP')]); E = E[E.feat_type == 'MFP'].copy()
    E['grp'] = np.where(E.strategy == 'ORIG', 'ORIG-set models', 'UNDER+SMOTE models')            # BRF / BRF_W use the ORIG train set in the files -> 'ORIG-set models'
    D[sp] = E
print('model grouping (files):', D['external'].assign(m=D['external'].model_spec + '-' + D['external'].strategy).groupby('grp').m.unique().to_dict())
# ---- k table and histograms
rows, hist = [], []
for sp, E in D.items():
    for nek, d in E.groupby('NEK'):
        act = d[d.true_label == 1]; n_miss = act.groupby('compound_id').prediction.apply(lambda s: int((s == 0).sum()))
        row = dict(split=sp, dataset=nek, n_actives=len(n_miss)); row.update({f'missed_by_>={k}/12': int((n_miss >= k).sum()) for k in (12, 11, 10, 9, 8, 7, 6)}); rows.append(row)
        h = dict(split=sp, dataset=nek, models='all 12'); h.update({str(i): int((n_miss == i).sum()) for i in range(13)}); hist.append(h)
        for g, dd in act.groupby('grp'):
            nm = dd.groupby('compound_id').prediction.apply(lambda s: int((s == 0).sum())); h = dict(split=sp, dataset=nek, models=f'{g} (6)'); h.update({str(i): int((nm == i).sum()) for i in range(13)}); hist.append(h)
K = pd.DataFrame(rows); H = pd.DataFrame(hist); K.to_csv(f'{OUT}/k_table_missed_actives.csv', index=False); H.to_csv(f'{OUT}/histogram_models_missing_each_active.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); print(K.to_string(index=False)); print(H[H.models == 'all 12'].drop(columns='models').to_string(index=False))
# ---- reconcile with earlier saved table
cs = pd.read_csv(f'{MC}/tables/consensus_summary.csv'); print('earlier: actives missed by all 12 MFP:', cs[['NEK', 'set', 'actives_missed_by_all12MFP']].rename(columns={'set': 'split'}).merge(K[['dataset', 'split', 'missed_by_>=12/12']], left_on=['NEK', 'split'], right_on=['dataset', 'split']).drop(columns='dataset').to_string(index=False))
# ---- detail sets: actives missed by >= 8/12
K8 = 8; detail = []
for sp, E in D.items():
    for nek in NEKS:
        d = E[E.NEK == nek]; act = d[d.true_label == 1]; nm = act.groupby('compound_id').prediction.apply(lambda s: int((s == 0).sum())); sel = nm[nm >= K8].index
        if len(sel) == 0: continue
        P = pd.read_csv(f'{ROOT}/plots/paper_plots/paper_figs/fig_7_all_datasets/fig_7_pooled_clusters_{nek}.csv').set_index('compound_id')
        tra = P[(P.split == 'train') & (P.label == 1)]; fa = [fp(s) for s in tra.base_rdkit_smiles]; own = nek.split('_')[0]
        dd_ = pd.read_csv(f'{ROOT}/datasets/1_deduplicated/{nek}_assay.csv').set_index('compound_id'); vcol = [c for c in dd_.columns if c.startswith('pct_')][0]
        adi = d.groupby('compound_id').ADdist.mean()
        for c in sel:
            s = P.loc[c, 'base_rdkit_smiles']; sims = DataStructs.BulkTanimotoSimilarity(fp(s), fa); j = int(np.argmax(sims))
            val = (f"{raw.loc[c, f'{own}_relation'] if raw.loc[c, f'{own}_relation'] == '<' else ''}{raw.loc[c, f'{own}_mean_pIC50']:.2f} pIC50" if sp == 'external' else f"{dd_.loc[c, vcol]:.0f}% {vcol[4:]}")
            detail.append(dict(split=sp, dataset=nek, compound_id=c, n_models_missing=int(nm[c]), cluster_06=int(P.loc[c, 'butina']), value=val, nearest_train_active=tra.index[j], nearest_train_active_tanimoto_similarity=round(sims[j], 3), nearest_train_active_distance=round(1 - sims[j], 3), mean_ADI=round(float(adi[c]), 2), smiles=s, nn_smiles=tra.iloc[j].base_rdkit_smiles))
T = pd.DataFrame(detail); T.to_csv(f'{OUT}/missed_ge8of12_actives_detail.csv', index=False)
S = T.groupby(['split', 'dataset']).agg(n=('compound_id', 'size'), mean_nn_train_active_similarity=('nearest_train_active_tanimoto_similarity', 'mean'), median_similarity=('nearest_train_active_tanimoto_similarity', 'median'), mean_ADI=('mean_ADI', 'mean'), n_clusters=('cluster_06', 'nunique'), top_cluster_counts=('cluster_06', lambda s: dict(s.value_counts().head(4)))).reset_index(); S.to_csv(f'{OUT}/missed_ge8of12_summary.csv', index=False); print(S.round(2).to_string(index=False))
# reference: similarity of all actives (not missed) and of FPs to the nearest train active
ref = []
for sp, E in D.items():
    for nek in NEKS:
        P = pd.read_csv(f'{ROOT}/plots/paper_plots/paper_figs/fig_7_all_datasets/fig_7_pooled_clusters_{nek}.csv'); tra = P[(P.split == 'train') & (P.label == 1)]; fa = [fp(s) for s in tra.base_rdkit_smiles]
        a = P[(P.split == sp) & (P.label == 1)]; sims = np.array([max(DataStructs.BulkTanimotoSimilarity(fp(s), fa)) for s in a.base_rdkit_smiles]); missed = set(T[(T.split == sp) & (T.dataset == nek)].compound_id)
        m = a.compound_id.isin(missed).values
        ref.append(dict(split=sp, dataset=nek, n_actives=len(a), mean_sim_all_actives=sims.mean(), mean_sim_missed_ge8=sims[m].mean() if m.any() else np.nan, mean_sim_other_actives=sims[~m].mean()))
pd.DataFrame(ref).round(3).to_csv(f'{OUT}/nn_train_active_similarity_missed_vs_other_actives.csv', index=False); print(pd.DataFrame(ref).round(2).to_string(index=False))
# ---- grids (<= 30 compounds per dataset/split): active | its nearest train active
for (sp, nek), g in T.groupby(['split', 'dataset']):
    if len(g) > 30: g = g.sort_values(['n_models_missing', 'nearest_train_active_tanimoto_similarity'], ascending=[False, True]).head(30)
    ms, leg = [], []
    for r in g.itertuples():
        ms += [Chem.MolFromSmiles(r.smiles), Chem.MolFromSmiles(r.nn_smiles)]
        leg += [f'{r.compound_id} | {r.split} | missed {r.n_models_missing}/12 | {r.value} | 0.6:{r.cluster_06} | ADI {r.mean_ADI}', f'nearest train active {r.nearest_train_active} | Tanimoto sim {r.nearest_train_active_tanimoto_similarity}']
    for p in range(0, len(ms), 12):
        img = Draw.MolsToGridImage(ms[p:p + 12], molsPerRow=4, subImgSize=(300, 230), legends=leg[p:p + 12]); fn = f'{OUT}/missed_ge8of12_{nek}_{sp}_page{p // 12 + 1}.png'
        (img.save(fn) if hasattr(img, 'save') else open(fn, 'wb').write(img.data))
