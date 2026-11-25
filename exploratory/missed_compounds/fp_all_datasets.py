"""Consistent false positives: true inactives called active by >=10/12 MFP prod models at the raw 0.5 call, all six datasets, external and holdout.
Outputs: tables/consistent_FP_{set}_{dataset}.csv + combined, plain grids, triplet grids (query | NN in ORIG train | NN across train+holdout+external)."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator
from rdkit.Chem.Draw import rdMolDraw2D
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from common_p import *

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); fp = lambda s: gen.GetFingerprint(Chem.MolFromSmiles(s))
C, Pw, MODELS = load(); MFP = [m for m in MODELS if '-MFP-' in m]
NEKS = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
RAWDIR = f"{REPO}/datasets"
raw = pd.read_csv(f"{RAWDIR}/0_external/20260306_round1_final_pIC50s_for_ML.csv").set_index('compound_id')
pk = pd.read_csv(f"{RAWDIR}/0_original_data/pkis_conversion_corrections.csv")
def pic(cid, n):
    v, r = raw.loc[cid, f'{n}_mean_pIC50'], raw.loc[cid, f'{n}_relation']; return np.nan if pd.isna(v) else v, ('<' if r == '<' else '')
fmt = lambda cid, n: (lambda v, r: f"{r}{v:.2f}")(*pic(cid, n))
t = pd.concat([pd.read_csv(f"{REPO}/paper_results/{f}_kfold_thresholds.csv") for f in ('RF', 'GP')])
t = t[t.model_spec.isin(TYPE_ORDER) & t.criterion.isin(['balanced_accuracy', 'mcc'])].copy(); t['m'] = [mname(a, b, c) for a, b, c in zip(t.model_spec, t.feat_type, t.strategy)]
TH = t.pivot_table(index=['NEK', 'm'], columns='criterion', values='threshold', aggfunc='first')
opts = rdMolDraw2D.MolDrawOptions(); opts.legendFontSize = 15
allrows, summ, counts = [], [], []
for st in ('external', 'holdout'):
    for nek in NEKS:
        own = nek.split('_')[0]; g = C.loc[(nek, st)]; p = Pw.loc[(nek, st)].loc[g.index, MFP]
        n05 = g[MFP].sum(axis=1).values;  # the stored default (paper) calls, as in all earlier analyses
        nba = (p.values >= np.array([TH.loc[(nek, m), 'balanced_accuracy'] for m in MFP])).sum(1); nmcc = (p.values >= np.array([TH.loc[(nek, m), 'mcc'] for m in MFP])).sum(1)
        g = g.assign(n05=n05, nba=nba, nmcc=nmcc, mean_p=p.mean(axis=1).values); ina = g[g.true_label == 0]
        counts.append(dict(set=st, dataset=nek, n_inactives=len(ina), **{f"ge{k}": int((ina.n05 >= k).sum()) for k in (8, 10, 11, 12)}, frac_inactives_ge10=float((ina.n05 >= 10).mean())))
        q = ina[ina.n05 >= 10].sort_values(['n05', 'mean_p'], ascending=False)
        # reference sets
        o = pd.read_csv(f"{RAWDIR}/ORIG/{nek}_MFP_ORIG.csv", usecols=['compound_id', 'base_rdkit_smiles', 'subset', 'active'])
        dd = pd.read_csv(f"{RAWDIR}/1_deduplicated/{nek}_assay.csv"); vcol = [c for c in dd.columns if c.startswith('pct_')][0]; dd = dd.set_index('compound_id'); unit = vcol[4:]
        o['value'] = [f"{dd.loc[c, vcol]:.0f}% {unit}" for c in o.compound_id]; o['pool'] = np.where(o.subset == 'test', 'holdout', 'train'); o['true_label'] = o.active; o['orig_id'] = ''; o['pct'] = [dd.loc[c, vcol] for c in o.compound_id]
        ex = C.loc[(nek, 'external')].reset_index()[['compound_id', 'base_rdkit_smiles', 'true_label']]; ex['value'] = [f"{fmt(c, own)} pIC50" for c in ex.compound_id]; ex['pool'] = 'external'; ex['orig_id'] = raw.loc[ex.compound_id, 'r0_compound_id'].values; ex['pct'] = np.nan
        cols = ['compound_id', 'orig_id', 'base_rdkit_smiles', 'pool', 'true_label', 'value']; allp = pd.concat([o[cols], ex[cols]]).reset_index(drop=True)
        train = allp[allp.pool == 'train'].reset_index(drop=True); ext_only = allp[allp.pool == 'external'].reset_index(drop=True)
        tf, af, ef = [fp(s) for s in train.base_rdkit_smiles], [fp(s) for s in allp.base_rdkit_smiles], [fp(s) for s in ext_only.base_rdkit_smiles]
        tr_act = train.true_label.values == 1
        items_t, items_p, rows = [], [], []
        for cid, r in q.reset_index().set_index('compound_id').iterrows():
            f = fp(r.base_rdkit_smiles); s1 = np.array(DataStructs.BulkTanimotoSimilarity(f, tf)); o1 = np.lexsort((train.compound_id.values, -s1)); n1 = train.iloc[o1[0]]
            sa = np.where(tr_act, s1, -1); oa = np.lexsort((train.compound_id.values, -sa)); na = train.iloc[oa[0]]; si = np.where(~tr_act, s1, -1)
            s2 = np.array(DataStructs.BulkTanimotoSimilarity(f, af)); s2[(allp.compound_id == cid).values] = -1; o2 = np.lexsort((allp.compound_id.values, -s2)); n2 = allp.iloc[o2[0]]
            s3 = np.array(DataStructs.BulkTanimotoSimilarity(f, ef)); s3[(ext_only.compound_id == cid).values] = -1; o3 = np.lexsort((ext_only.compound_id.values, -s3)); n3 = ext_only.iloc[o3[0]]
            d = dict(set=st, dataset=nek, compound=cid, original_id=raw.loc[cid, 'r0_compound_id'] if st == 'external' else '', source=raw.loc[cid, 'source'] if st == 'external' else '')
            if st == 'external': d.update({f"{n}_pIC50": fmt(cid, n) for n in ('NEK2', 'NEK3', 'NEK5', 'NEK9')})
            else:
                d[f"stored_{unit}_pct"] = float(dd.loc[cid, vcol]); d['stored_active_label'] = int(dd.loc[cid, 'active']); pr = pk[(pk.dataset == nek) & (pk.compound_id == cid)]
                d['pkis_correction_note'] = ('' if pr.empty else f"PKIS conversion: old {pr.old_pct_inhibition.iloc[0]:.1f}% -> new {pr.new_pct_inhibition.iloc[0]:.1f}%")
            d.update(calls_05=int(r.n05), calls_BA=int(r.nba), calls_MCC=int(r.nmcc), mean_p_MFP12=r.mean_p, cluster_0_4=int(r['cluster_0.4']), cluster_0_6=int(r['cluster_0.6']), cl0_4_size=int(r['cl_size_0.4']), cl0_4_train_actives=int(r['cl_n_train_active_0.4']),
                     nn_train_active_id=na.compound_id, nn_train_active_tanimoto=sa[oa[0]], nn_train_inactive_tanimoto=float(si.max()), nn_orig_train_id=n1.compound_id, nn_orig_train_label=int(n1.true_label), nn_orig_train_value=n1.value, nn_orig_train_tanimoto=s1[o1[0]],
                     nn_all_id=n2.compound_id, nn_all_original_id=n2.orig_id, nn_all_set=n2.pool, nn_all_label=int(n2.true_label), nn_all_value=n2.value, nn_all_tanimoto=s2[o2[0]],
                     nn_external_id=n3.compound_id, nn_external_label=int(n3.true_label), nn_external_value=n3.value, nn_external_tanimoto=s3[o3[0]], smiles=r.base_rdkit_smiles)
            rows.append(d)
            val = f"{own} pIC50 {fmt(cid, own)}" if st == 'external' else f"{dd.loc[cid, vcol]:.0f}% {unit}"
            ql = f"{cid}{' | ' + d['original_id'] if d['original_id'] else ''}\n{st}, true inactive, {val}\ncalls 0.5 {int(r.n05)} / BA {int(r.nba)} / MCC {int(r.nmcc)} of 12"
            items_p.append((r.base_rdkit_smiles, ql + f"\nnearest train active {na.compound_id} {sa[oa[0]]:.2f}"))
            items_t += [(r.base_rdkit_smiles, ql), (n1.base_rdkit_smiles, f"NN in ORIG train: {n1.compound_id}\n{'ACTIVE' if n1.true_label else 'inactive'}, {n1.value}\nTanimoto {s1[o1[0]]:.2f}"),
                        (n2.base_rdkit_smiles, f"NN across all: {n2.compound_id}{' | ' + n2.orig_id if n2.orig_id else ''}\n{n2.pool}, {'ACTIVE' if n2.true_label else 'inactive'}, {n2.value}\nTanimoto {s2[o2[0]]:.2f}")]
        R = pd.DataFrame(rows)
        if len(R): R.to_csv(f"{OUT}/tables/consistent_FP_{st}_{nek}.csv", index=False); allrows.append(R)
        base = f"{OUT}/grids_mfp/consistent_FP_{st}_{nek}"
        for pg, s0 in enumerate(range(0, len(items_p), 40)):
            sub = items_p[s0:s0 + 40]; Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s, _ in sub], molsPerRow=5, subImgSize=(330, 270), legends=[l for _, l in sub], drawOptions=opts).save(f"{base}_grid_p{pg+1}.png")
        capped = len(R) > 30; nt = min(len(R), 30)
        for pg, s0 in enumerate(range(0, nt, 7)):
            sub = items_t[s0 * 3:min(s0 + 7, nt) * 3]; Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s, _ in sub], molsPerRow=3, subImgSize=(420, 330), legends=[l for _, l in sub], drawOptions=opts).save(f"{base}_triplets_p{pg+1}.png")
        # characterization
        series = np.nan
        if len(R) >= 2:
            fq = [fp(s) for s in R.smiles]; S_ = np.array([DataStructs.BulkTanimotoSimilarity(f, fq) for f in fq]); series = len(set(fcluster(linkage(squareform(1 - S_, checks=False), 'average'), 0.6, 'distance')))
        elif len(R) == 1: series = 1
        if st == 'external':
            v = pd.to_numeric(R[f"{own}_pIC50"].str.replace('<', ''), errors='coerce') if len(R) else pd.Series(dtype=float)
            near = int(((v >= 5.5) & (v < 6)).sum()); cens = int(R[f"{own}_pIC50"].str.startswith('<').sum()) if len(R) else 0; mv = float(v.median()) if len(R) else np.nan
        else:
            v = R[f"stored_{unit}_pct"] if len(R) else pd.Series(dtype=float); near = int(((v >= 40) & (v < 50)).sum()); cens = 0; mv = float(v.median()) if len(R) else np.nan
        summ.append(dict(set=st, dataset=nek, n_FP_ge10=len(R), n_inactives=len(ina), FP_rate=len(R) / len(ina), distinct_series_avg_link_0p6=series, near_cutoff=near, censored_lt=cens, median_value=mv, value_kind='pIC50 (active>=6)' if st == 'external' else f"% {unit} (active>=50)",
                         nn_train_active_label=int(R.nn_orig_train_label.sum()) if len(R) else 0, nn_orig_tanimoto_median=float(R.nn_orig_train_tanimoto.median()) if len(R) else np.nan,
                         nn_external_active_ge0p6=int(((R.nn_external_label == 1) & (R.nn_external_tanimoto >= 0.6)).sum()) if len(R) else 0, nn_external_ge0p6=int((R.nn_external_tanimoto >= 0.6).sum()) if len(R) else 0, triplets_capped_at_30=capped))
A = pd.concat(allrows); A.to_csv(f"{OUT}/tables/consistent_FP_combined.csv", index=False)
CN = pd.DataFrame(counts); CN.to_csv(f"{OUT}/tables/consistent_FP_counts.csv", index=False); SM = pd.DataFrame(summ); SM.to_csv(f"{OUT}/tables/consistent_FP_characterization.csv", index=False)
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 30)
print(CN.round(3).to_string(index=False)); print(); print(SM.round(2).to_string(index=False))
ids = A.groupby('compound').dataset.apply(list); print('\ncompounds that are FPs in >1 dataset:'); print(ids[ids.str.len() > 1].to_string())
