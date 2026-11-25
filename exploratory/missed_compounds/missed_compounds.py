"""Per-compound consensus of the paper's default (0.5-threshold) models, Butina clustering, heatmaps and grids.

Run:  python missed_compounds.py
Predictions: paper_results/all_{RF,GP}_prod_{holdout,external}_preds.csv, column `prediction`.
Datasets (train+test, ORIG): datasets/ORIG/{NEK}_MFP_ORIG.csv
Nothing in the repo is modified.
"""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import os, itertools, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator
from rdkit.ML.Cluster import Butina

CORE = f"{REPO}"
OUT = os.path.dirname(os.path.abspath(__file__))
for sub in ('heatmaps', 'grids', 'tables'):
    os.makedirs(f"{OUT}/{sub}", exist_ok=True)
NEKS = ['NEK2_binding', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK2_inhibition', 'NEK9_inhibition']
PRIMARY, CUTOFFS = 0.4, (0.4, 0.6)       # Butina distance (1 - Tanimoto) cutoffs
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)   # same as the MFP features
fp = lambda s: gen.GetFingerprint(Chem.MolFromSmiles(s))

# ---------------- predictions -> compounds x models ----------------
parts = []
for fam in ('RF', 'GP'):
    for st in ('holdout', 'external'):
        d = pd.read_csv(f"{CORE}/paper_results/all_{fam}_prod_{st}_preds.csv",
                        usecols=['NEK', 'compound_id', 'base_rdkit_smiles', 'feat_type', 'strategy', 'model_spec',
                                 'true_label', 'prediction'])
        d['set'] = st
        parts.append(d)
P = pd.concat(parts, ignore_index=True)
# BRF / BRF_W undersample internally: treat their strategy as UNDER (stored as ORIG in the results files)
P['strategy_label'] = np.where(P.model_spec.isin(['BRF', 'BRF_W']), 'UNDER', P.strategy)
P['mname'] = P.model_spec + '-' + P.feat_type + '-' + P.strategy_label
fam_order = {'RF': 0, 'RF_W': 1, 'BRF': 2, 'BRF_W': 3, 'GP_M': 4, 'GP_RBF': 5}
MODELS = sorted(P.mname.unique(), key=lambda m: (m.split('-')[1] != 'MFP', fam_order[m.split('-')[0]], ['ORIG', 'UNDER', 'SMOTE'].index(m.split('-')[2])))
assert len(MODELS) == 24
MFP = [m for m in MODELS if '-MFP-' in m]; MOE = [m for m in MODELS if '-MOE-' in m]
calls = {}
for (nek, st), g in P.groupby(['NEK', 'set']):
    w = g.pivot_table(index='compound_id', columns='mname', values='prediction', aggfunc='first')[MODELS].astype(int)
    meta = g.drop_duplicates('compound_id').set_index('compound_id')[['base_rdkit_smiles', 'true_label']]
    meta['true_label'] = meta.true_label.astype(int)
    assert w.notna().all().all()
    calls[(nek, st)] = meta.join(w)

# ---------------- Butina ----------------
def butina(fps, cut):
    n = len(fps); dists = []
    for i in range(1, n):
        dists.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])))
    cl = Butina.ClusterData(dists, n, cut, isDistData=True)
    lab = np.empty(n, int); cen = {}
    for k, c in enumerate(cl):
        lab[list(c)] = k; cen[k] = c[0]
    return lab, cen

ds = {}                    # per NEK: dataframe with fps and cluster labels
for nek in NEKS:
    d = pd.read_csv(f"{CORE}/datasets/ORIG/{nek}_MFP_ORIG.csv", usecols=['compound_id', 'base_rdkit_smiles', 'subset', 'active'])
    d['fp'] = [fp(s) for s in d.base_rdkit_smiles]
    for c in CUTOFFS:
        lab, cen = butina(list(d.fp), c)
        d[f'cl{c}'] = lab; d.attrs[f'cen{c}'] = cen
    ds[nek] = d

def assign_external(fps_q, d, c):
    """cluster of the nearest train/test member if within the cutoff distance, else -1 (unassigned)."""
    allf = list(d.fp); lab = d[f'cl{c}'].values; out = []
    for q in fps_q:
        s = np.array(DataStructs.BulkTanimotoSimilarity(q, allf)); j = s.argmax()
        out.append(lab[j] if 1 - s[j] <= c else -1)
    return np.array(out)

# ---------------- per-compound table ----------------
rows = []
for (nek, st), t in calls.items():
    d = ds[nek]; tr = d[d.subset == 'train']; tra = tr[tr.active == 1]
    trf, traf = list(tr.fp), list(tra.fp)
    q = [fp(s) for s in t.base_rdkit_smiles]
    t = t.copy()
    t['n_models'] = 24
    t['n_active_calls'] = t[MODELS].sum(axis=1)
    for stg in ('ORIG', 'UNDER', 'SMOTE'):
        t[f'n_calls_{stg}'] = t[[m for m in MODELS if m.endswith(stg)]].sum(axis=1)
    t['n_active_calls_MFP'] = t[MFP].sum(axis=1); t['n_active_calls_MOE'] = t[MOE].sum(axis=1)
    y = t.true_label
    t['category'] = np.select(
        [(y == 1) & (t.n_active_calls == 0), (y == 1) & (t.n_active_calls <= 2), (y == 0) & (t.n_active_calls == 24), (y == 0) & (t.n_active_calls >= 18)],
        ['missed_by_all', 'missed_le2of24', 'FP_in_all', 'FP_in_ge18of24'], 'other')
    s_all = np.array([DataStructs.BulkTanimotoSimilarity(f, trf) for f in q])
    s_act = np.array([DataStructs.BulkTanimotoSimilarity(f, traf) for f in q])
    t['nn_train_sim'] = s_all.max(1); t['nn_train_active_sim'] = s_act.max(1)
    t['nn_train_active_id'] = tra.compound_id.values[s_act.argmax(1)]
    t['n_train_within_0.4dist'] = (s_all >= 0.6).sum(1); t['n_train_active_within_0.4dist'] = (s_act >= 0.6).sum(1)
    t['n_train_within_0.6dist'] = (s_all >= 0.4).sum(1); t['n_train_active_within_0.6dist'] = (s_act >= 0.4).sum(1)
    for c in CUTOFFS:
        if st == 'holdout':
            lab = d.set_index('compound_id').loc[t.index, f'cl{c}'].values
        else:
            lab = assign_external(q, d, c)
        t[f'cluster_{c}'] = lab
        def cstat(l, col):
            if l < 0: return 0
            m = d[d[f'cl{c}'] == l]; return int(col(m))
        t[f'cl_size_{c}'] = [(d[f'cl{c}'] == l).sum() if l >= 0 else 0 for l in lab]
        t[f'cl_n_train_{c}'] = [cstat(l, lambda m: (m.subset == 'train').sum()) for l in lab]
        t[f'cl_n_train_active_{c}'] = [cstat(l, lambda m: ((m.subset == 'train') & (m.active == 1)).sum()) for l in lab]
        t[f'cl_n_active_{c}'] = [cstat(l, lambda m: m.active.sum()) for l in lab]
    t.insert(0, 'set', st); t.insert(0, 'NEK', nek)
    rows.append(t.reset_index())
C = pd.concat(rows, ignore_index=True)
C.to_csv(f"{OUT}/tables/per_compound_calls_clusters.csv", index=False)

# ---------------- consensus counts ----------------
summ = []
for (nek, st), g in C.groupby(['NEK', 'set']):
    a = g[g.true_label == 1]; n = g[g.true_label == 0]
    summ.append(dict(NEK=nek, set=st, n_compounds=len(g), n_actives=len(a), n_inactives=len(n),
        actives_missed_by_all24=int((a.n_active_calls == 0).sum()), actives_missed_le2of24=int((a.n_active_calls <= 2).sum()),
        actives_caught_by_all24=int((a.n_active_calls == 24).sum()),
        actives_missed_by_all12MFP=int((a.n_active_calls_MFP == 0).sum()), actives_missed_by_all12MOE=int((a.n_active_calls_MOE == 0).sum()),
        median_calls_on_actives=float(a.n_active_calls.median()),
        inactives_FP_in_all24=int((n.n_active_calls == 24).sum()), inactives_FP_in_ge18of24=int((n.n_active_calls >= 18).sum()),
        inactives_FP_in_any=int((n.n_active_calls > 0).sum()),
        FP_in_all12MFP=int((n.n_active_calls_MFP == 12).sum()), FP_in_all12MOE=int((n.n_active_calls_MOE == 12).sum())))
S = pd.DataFrame(summ); S.to_csv(f"{OUT}/tables/consensus_summary.csv", index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(S.to_string(index=False))

# ---------------- heatmaps ----------------
def heatmap(g, nek, st):
    a = g[g.true_label == 1].sort_values('n_active_calls'); n = g[(g.true_label == 0) & (g.n_active_calls > 0)].sort_values('n_active_calls', ascending=False)
    sh = pd.concat([a, n]); nrows = len(sh)
    fig = plt.figure(figsize=(11, max(5, min(0.07 * nrows + 3, 40))))
    ax = fig.add_axes([0.16, 0.12, 0.62, 0.78]); axb = fig.add_axes([0.14, 0.12, 0.015, 0.78], sharey=ax)
    axc = fig.add_axes([0.79, 0.12, 0.06, 0.78], sharey=ax)
    ax.imshow(sh[MODELS].values, aspect='auto', cmap=ListedColormap(['#f2f2f2', '#1f4e79']), vmin=0, vmax=1, interpolation='nearest')
    ax.set_xticks(range(24)); ax.set_xticklabels(MODELS, rotation=90, fontsize=6)
    for x in (11.5, 2.5, 5.5, 8.5, 14.5, 17.5, 20.5):
        ax.axvline(x, color='white' if x != 11.5 else 'red', lw=1 if x != 11.5 else 1.5)
    ax.axhline(len(a) - 0.5, color='k', lw=1)
    ax.set_yticks([]);
    axb.imshow(np.array([[1 if v else 0] for v in sh.true_label]), aspect='auto', cmap=ListedColormap(['#bbbbbb', '#e07b00']), vmin=0, vmax=1)
    axb.set_xticks([]); axb.set_yticks([])
    axc.barh(range(nrows), sh.n_active_calls, color='#1f4e79', height=1.0); axc.set_xlim(0, 24); axc.invert_yaxis()
    axc.set_xlabel('# models\ncalling active', fontsize=7); axc.tick_params(labelleft=False, labelsize=6)
    ax.set_ylim(nrows - 0.5, -0.5)
    if nrows <= 90:
        axb.set_yticks(range(nrows)); axb.set_yticklabels(sh.compound_id, fontsize=4.5); axb.tick_params(axis='y', pad=1, length=0)
    fig.suptitle(f"{nek} {st}: {len(a)} actives (orange bar, top) and {len(n)} inactives called active by >=1 model (grey bar)\n"
                 f"{int((g.true_label==0).sum()) - len(n)} all-negative inactives omitted. Dark = predicted active. Left of red line = MFP (12), right = MOE (12)", fontsize=8)
    fig.savefig(f"{OUT}/heatmaps/heatmap_{nek}_{st}.png", dpi=130); plt.close(fig)
for (nek, st), g in C.groupby(['NEK', 'set']):
    heatmap(g, nek, st)

# ---------------- model-family agreement among misses ----------------
# for actives: which model groups catch which?
grp = []
for (nek, st), g in C.groupby(['NEK', 'set']):
    a = g[g.true_label == 1]
    for m in MODELS: pass
    grp.append(dict(NEK=nek, set=st, n_actives=len(a), **{m: int(a[m].sum()) for m in MODELS}))
pd.DataFrame(grp).to_csv(f"{OUT}/tables/actives_caught_per_model.csv", index=False)

# ---------------- clusters of missed compounds ----------------
def pairwise_mean_sim(fl):
    if len(fl) < 2: return np.nan
    v = [DataStructs.BulkTanimotoSimilarity(fl[i], fl[:i]) for i in range(1, len(fl))]
    return float(np.mean(np.concatenate(v)))
cs = []
for (nek, st), g in C.groupby(['NEK', 'set']):
    a = g[g.true_label == 1]; miss = a[a.n_active_calls <= 2]; caught = a[a.n_active_calls > 2]
    mf = [fp(s) for s in miss.base_rdkit_smiles]; cf = [fp(s) for s in caught.base_rdkit_smiles]
    for c in CUTOFFS:
        cl = miss[f'cluster_{c}']
        multi = cl[cl >= 0].value_counts()
        cs.append(dict(NEK=nek, set=st, cutoff=c, n_missed=len(miss), n_missed_unassigned_or_singleton=int(((cl < 0) | (miss[f'cl_size_{c}'] == 1)).sum()),
            n_clusters_containing_missed=int(cl[cl >= 0].nunique()), largest_missed_group=int(multi.iloc[0]) if len(multi) else 0,
            clusters_with_ge2_missed=int((multi >= 2).sum()), missed_in_such_clusters=int(multi[multi >= 2].sum()),
            median_cluster_size_missed=float(miss[f'cl_size_{c}'].median()) if len(miss) else np.nan,
            median_cluster_size_caught=float(caught[f'cl_size_{c}'].median()) if len(caught) else np.nan,
            median_train_in_cluster_missed=float(miss[f'cl_n_train_{c}'].median()) if len(miss) else np.nan,
            median_train_in_cluster_caught=float(caught[f'cl_n_train_{c}'].median()) if len(caught) else np.nan,
            median_train_active_in_cluster_missed=float(miss[f'cl_n_train_active_{c}'].median()) if len(miss) else np.nan,
            median_train_active_in_cluster_caught=float(caught[f'cl_n_train_active_{c}'].median()) if len(caught) else np.nan,
            median_nn_train_active_sim_missed=float(miss.nn_train_active_sim.median()) if len(miss) else np.nan,
            median_nn_train_active_sim_caught=float(caught.nn_train_active_sim.median()) if len(caught) else np.nan,
            mean_pairwise_sim_missed=pairwise_mean_sim(mf), mean_pairwise_sim_caught=pairwise_mean_sim(cf)))
CS = pd.DataFrame(cs); CS.to_csv(f"{OUT}/tables/missed_cluster_summary.csv", index=False)
print(CS[CS.cutoff == PRIMARY].T.to_string())
# detail: missed + FP compounds
det = C[C.category.isin(['missed_by_all', 'missed_le2of24', 'FP_in_all', 'FP_in_ge18of24'])].copy()
det.drop(columns=MODELS).to_csv(f"{OUT}/tables/missed_and_FP_compounds.csv", index=False)

# ---------------- active series per dataset ----------------
ser = []
for nek in NEKS:
    d = ds[nek]
    held = C[(C.NEK == nek) & (C.set == 'holdout')].set_index('compound_id')
    ext = C[(C.NEK == nek) & (C.set == 'external')]
    for c in CUTOFFS:
        for l, m in d.groupby(f'cl{c}'):
            na = int(m.active.sum())
            if na < 3: continue
            test_act = m[(m.subset == 'test') & (m.active == 1)].compound_id
            ha = held.loc[test_act]
            ex = ext[(ext[f'cluster_{c}'] == l) & (ext.true_label == 1)]
            cen = d.iloc[d.attrs[f'cen{c}'][l]]
            ser.append(dict(NEK=nek, cutoff=c, cluster=l, size=len(m), n_active=na, n_train=int((m.subset == 'train').sum()), n_train_active=int(((m.subset == 'train') & (m.active == 1)).sum()),
                n_test=int((m.subset == 'test').sum()), n_test_active=len(test_act), test_actives_missed_by_all=int((ha.n_active_calls == 0).sum()), test_actives_le2of24=int((ha.n_active_calls <= 2).sum()),
                test_actives_mean_calls=float(ha.n_active_calls.mean()) if len(ha) else np.nan,
                n_external_active_assigned=len(ex), external_active_missed_by_all=int((ex.n_active_calls == 0).sum()), external_active_le2of24=int((ex.n_active_calls <= 2).sum()),
                n_kdb3747_3775=int(m.compound_id.isin([f'kdb_{i}' for i in range(3747, 3776)]).sum()),
                centroid_id=cen.compound_id, centroid_smiles=cen.base_rdkit_smiles))
SER = pd.DataFrame(ser).sort_values(['NEK', 'cutoff', 'n_active'], ascending=[True, True, False]); SER.to_csv(f"{OUT}/tables/active_series_per_dataset.csv", index=False)

# kdb_3747-3775 series
kdb = [f'kdb_{i}' for i in range(3747, 3776)]
kr = []
for nek in ('NEK2_inhibition', 'NEK9_inhibition'):
    d = ds[nek]; m = d[d.compound_id.isin(kdb)]
    held = C[(C.NEK == nek) & (C.set == 'holdout')].set_index('compound_id')
    ta = m[(m.subset == 'test') & (m.active == 1)].compound_id
    tot_ta = int(((d.subset == 'test') & (d.active == 1)).sum())
    for c in CUTOFFS:
        vc = m[f'cl{c}'].value_counts()
        kr.append(dict(NEK=nek, cutoff=c, n_series=len(m), n_active=int(m.active.sum()), n_train=int((m.subset == 'train').sum()), n_train_active=int(((m.subset == 'train') & (m.active == 1)).sum()),
            n_test=int((m.subset == 'test').sum()), n_test_active=len(ta), total_test_actives=tot_ta, total_actives=int(d.active.sum()),
            n_clusters_spanned=len(vc), largest_cluster_size=int(vc.iloc[0]), series_members_in_largest=int(vc.iloc[0]),
            largest_cluster_total_size=int((d[f'cl{c}'] == vc.index[0]).sum()), largest_cluster_non_series_members=int(((d[f'cl{c}'] == vc.index[0]) & ~d.compound_id.isin(kdb)).sum()),
            series_test_actives_caught_by_all24=int((held.loc[ta].n_active_calls == 24).sum()), series_test_actives_missed_by_all=int((held.loc[ta].n_active_calls == 0).sum()), series_test_actives_le2of24=int((held.loc[ta].n_active_calls <= 2).sum()),
            series_test_actives_mean_calls=float(held.loc[ta].n_active_calls.mean())))
KR = pd.DataFrame(kr); KR.to_csv(f"{OUT}/tables/kdb_3747_3775_series.csv", index=False); print(KR.T.to_string())

# union clustering across the six datasets (primary cutoff)
u = []
for nek in NEKS:
    d = ds[nek][['compound_id', 'base_rdkit_smiles', 'subset', 'active']].copy(); d['NEK'] = nek; u.append(d)
U = pd.concat(u)
uni = U.drop_duplicates('base_rdkit_smiles')[['base_rdkit_smiles']].reset_index(drop=True)
ufps = [fp(s) for s in uni.base_rdkit_smiles]
for c in CUTOFFS:
    lab, cen = butina(ufps, c); uni[f'ucl{c}'] = lab; uni.attrs[f'cen{c}'] = cen
U = U.merge(uni, on='base_rdkit_smiles')
U.to_csv(f"{OUT}/tables/union_dataset_membership_clusters.csv", index=False)
for c in CUTOFFS:
    piv = U.pivot_table(index=f'ucl{c}', columns='NEK', values='active', aggfunc='sum', fill_value=0)[NEKS]
    cnt = U.groupby(f'ucl{c}').base_rdkit_smiles.nunique().rename('n_unique_compounds')
    ex_ids = U.groupby(f'ucl{c}').compound_id.apply(lambda s: ','.join(sorted(set(s))[:3]))
    t = piv.join(cnt).join(ex_ids.rename('example_ids'))
    t['centroid_smiles'] = [uni.base_rdkit_smiles.iloc[uni.attrs[f'cen{c}'][k]] for k in t.index]
    t = t[(piv.max(axis=1) >= 3)].sort_values(NEKS, ascending=False)
    t.index.name = 'union_cluster'; t.to_csv(f"{OUT}/tables/union_active_series_by_dataset_cut{c}.csv")
    print(f"union cutoff {c}: {uni[f'ucl{c}'].nunique()} clusters from {len(uni)} unique compounds"); print(t.drop(columns='centroid_smiles').to_string())

# ---------------- grids ----------------
def grid(items, fname, per_row=6, size=(260, 220), max_n=60):
    if not items: return
    for page, i in enumerate(range(0, len(items), max_n)):
        sub = items[i:i + max_n]
        img = Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s, _ in sub], molsPerRow=per_row, subImgSize=size, legends=[l for _, l in sub])
        img.save(fname.replace('.png', f'_p{page+1}.png' if len(items) > max_n else '.png'))
for (nek, st), g in C.groupby(['NEK', 'set']):
    for cat, tag in (('missed_le2of24', 'missed_actives_le2of24'), ('FP_in_ge18of24', 'false_positives_ge18of24')):
        sub = g[(g.category == cat) | ((cat == 'missed_le2of24') & (g.category == 'missed_by_all')) | ((cat == 'FP_in_ge18of24') & (g.category == 'FP_in_all'))].sort_values('nn_train_active_sim', ascending=False)
        grid([(r.base_rdkit_smiles, f"{r.compound_id} | y={r.true_label} | {r.n_active_calls}/24 active") for r in sub.itertuples()],
             f"{OUT}/grids/{tag}_{nek}_{st}.png")
    # missed compound next to its nearest training active
    sub = g[g.category.isin(['missed_by_all', 'missed_le2of24'])]; d = ds[nek]; tra = d[(d.subset == 'train') & (d.active == 1)].set_index('compound_id')
    items = []
    for r in sub.itertuples():
        items.append((r.base_rdkit_smiles, f"{r.compound_id} | y=1 | {r.n_active_calls}/24 ({st})"))
        items.append((tra.loc[r.nn_train_active_id].base_rdkit_smiles, f"nearest train active {r.nn_train_active_id} | sim {r.nn_train_active_sim:.2f}"))
    grid(items, f"{OUT}/grids/missed_with_nearest_train_active_{nek}_{st}.png", per_row=4, max_n=40)
# major active clusters: medoid active + its nearest other training active
for nek in NEKS:
    d = ds[nek]; sers = SER[(SER.NEK == nek) & (SER.cutoff == PRIMARY)].head(8)
    held = C[(C.NEK == nek) & (C.set == 'holdout')].set_index('compound_id')
    items = []
    for r in sers.itertuples():
        m = d[(d[f'cl{PRIMARY}'] == r.cluster) & (d.active == 1)]
        f = list(m.fp); S_ = np.array([DataStructs.BulkTanimotoSimilarity(x, f) for x in f]); rep = m.iloc[S_.mean(1).argmax()]
        trn = d[(d.subset == 'train') & (d.active == 1) & (d.compound_id != rep.compound_id)]
        s = DataStructs.BulkTanimotoSimilarity(rep.fp, list(trn.fp)); nn = trn.iloc[int(np.argmax(s))]
        st = f"{held.loc[rep.compound_id].n_active_calls}/24 calls (holdout)" if rep.compound_id in held.index else rep.subset
        items.append((rep.base_rdkit_smiles, f"cl{r.cluster}: {r.n_active} act/{r.size} | rep {rep.compound_id} {st}"))
        items.append((nn.base_rdkit_smiles, f"nearest train active {nn.compound_id} sim {max(s):.2f}"))
    grid(items, f"{OUT}/grids/active_cluster_representatives_{nek}.png", per_row=4, size=(300, 240), max_n=16)
print("done")
