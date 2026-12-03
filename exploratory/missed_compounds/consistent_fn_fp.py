"""Consistent false positives and false negatives with the 9 final models, per dataset and split.

Replaces fp_all_datasets.py (consistent-FP selection) and the earlier consistent_fn.py / one-off ADI and distance tables.

Definitions (stored default call, column `prediction`):
  models      the 12 MFP production models minus the 3 GP_RBF ones = 9 final models
              (ORIG: RF, RF_W, GP_M; UNDER: RF, GP_M; SMOTE: RF, GP_M; BRF and BRF_W are stored under strategy ORIG in the files)
  consistent FP   true inactive called ACTIVE by >= K of the 9 models (default K = 8)
  consistent FN   true active called INACTIVE by >= K of the 9 models
  ADI         stored `ADdist` (unclipped z-score Tanimoto-distance ADI, each model relative to its own training set), mean over the 9 models;
              higher = farther from the training set
  distance    1 - Tanimoto similarity (Morgan radius 2, 2048 bits) to the nearest real ORIG train active (or train inactive)
Old 12-model columns (FP at >= 10 of 12, FN at >= 8 of 12) are kept next to the 9-model ones for comparison.

Inputs  paper_results/all_{RF,GP}_prod_{external,holdout}_preds.csv (current main, after the inhibition retrain);
        datasets/ORIG/<dataset>_MFP_ORIG.csv (git-ignored; create with main/create_datasets.py).
Outputs (written to --out-dir, default exploratory/missed_compounds/tables; CSV only, not committed):
  consistent_errors_per_dataset.csv   per dataset x split x error type: n, mean ADI, mean distance / similarity to the nearest train active,
                                      n < 3 flag, and the 12-model comparison columns
  other_inactives_distance.csv        external sets: consistent FPs vs all other inactives vs all inactives, distance to the nearest train
                                      active and to the nearest train inactive
  consistent_FP_combined.csv          set, dataset, compound, n_models_active for every consistent FP (read by moe_vs_mfp/moe_fp_series.py)
  consistent_FP_counts.csv            inactives and consistent-FP counts at >= 7, 8, 9 of the 9 models
  fn_vs_fp_matched_threshold.csv      FN and FP at the same threshold k = 5..9 of the 9 models: n, mean similarity / distance to the nearest train active and
                                      mean ADI of each, and the FN-minus-FP differences ("compared" = both groups non-empty; n < 3 flagged); the k = --k rows of
                                      consistent_errors_per_dataset.csv are the same numbers
  fraction_of_actives_missed_by_group.csv  mean fraction of the true actives called inactive by the models of each group (ORIG = RF, RF_W, GP_M; UNDER = RF, GP_M,
                                      BRF, BRF_W; SMOTE = RF, GP_M) and by all 9
  histogram_models_missing_each_active.csv  number of true actives missed by exactly 0, 1, ... models, for all 9 models and for each group (no compound ids)
Also importable: pooled_clusters() and consistent_fp_table() (used by fp_scaffold_analysis.py / fp_scaffold_generic.py).
Run (from this folder):  python consistent_fn_fp.py [--k 8] [--out-dir DIR]
"""
import argparse
from rdkit.ML.Cluster import Butina
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

REPO = Path(__file__).resolve().parents[2]
MC = Path(__file__).resolve().parent
DATASETS = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
SPLITS = ['external', 'holdout']
KS = range(5, 10)                                      # thresholds of the matched FN-vs-FP sweep (of 9 models)
COLS = ['NEK', 'compound_id', 'base_rdkit_smiles', 'feat_type', 'model_spec', 'strategy', 'true_label', 'prediction', 'ADdist']
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fps(smiles):
    return [GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]


def nearest_distance(query, ref):
    """1 - Tanimoto similarity of each query fingerprint to its nearest reference fingerprint."""
    return np.array([1 - max(DataStructs.BulkTanimotoSimilarity(q, ref)) for q in query])


def load_predictions(split):
    d = pd.concat([pd.read_csv(REPO / 'paper_results' / f'all_{fam}_prod_{split}_preds.csv', usecols=COLS) for fam in ('RF', 'GP')])
    return d[d.feat_type == 'MFP']


def per_compound(preds, dataset, models):
    """One row per compound: label, number of models calling it active, mean ADI, SMILES."""
    d = preds[(preds.NEK == dataset)]
    d = d[d.model_spec != 'GP_RBF'] if models == 9 else d
    c = d.groupby('compound_id').agg(smiles=('base_rdkit_smiles', 'first'), label=('true_label', 'first'), n_active=('prediction', 'sum'),
                                     n_models=('prediction', 'size'), ADI=('ADdist', 'mean'))
    assert (c.n_models == models).all(), (dataset, models, c.n_models.unique())
    return c


def select(c, kind, k, models):
    return c[(c.label == 0) & (c.n_active >= k)] if kind == 'FP' else c[(c.label == 1) & ((models - c.n_active) >= k)]


def summarise(sel, ref_active):
    d = nearest_distance(fps(sel.smiles), ref_active) if len(sel) else np.array([])
    return dict(n=len(sel), mean_ADI=sel.ADI.mean() if len(sel) else np.nan, mean_distance=d.mean() if len(d) else np.nan,
                mean_similarity=(1 - d).mean() if len(d) else np.nan)


def model_group(strategy, model_spec):
    """ORIG / UNDER / SMOTE; BRF and BRF_W are stored under strategy ORIG but count as UNDER."""
    return 'UNDER' if model_spec in ('BRF', 'BRF_W') else strategy


def matched_threshold_rows(c, split, dataset):
    """FN (true active missed by >= k of 9) vs FP (true inactive called active by >= k of 9), same k, for k = 5..9. c needs label, n_active, ADI, dist."""
    act, ina = c[c.label == 1], c[c.label == 0]; rows = []
    for k in KS:
        fn, fp = act[(9 - act.n_active) >= k], ina[ina.n_active >= k]
        r = dict(split=split, dataset=dataset, k=k, n_FN=len(fn), n_FP=len(fp), n_actives=len(act), n_inactives=len(ina), compared=bool(len(fn) and len(fp)),
                 flag_n_lt_3=bool(len(fn) < 3 or len(fp) < 3))
        for nm, g in (('FN', fn), ('FP', fp)):
            r[f'{nm}_mean_similarity'] = (1 - g.dist).mean() if len(g) else np.nan; r[f'{nm}_mean_ADI'] = g.ADI.mean() if len(g) else np.nan
            r[f'{nm}_mean_distance'] = g.dist.mean() if len(g) else np.nan
        for nm in ('similarity', 'ADI', 'distance'):
            r[f'{nm}_FN_minus_FP'] = r[f'FN_mean_{nm}'] - r[f'FP_mean_{nm}'] if r['compared'] else np.nan
        rows.append(r)
    return rows


def group_tables(preds, c9, split, dataset):
    """Fraction of the true actives missed per model group, and the histogram of the number of models (of the group) missing each active."""
    x = preds[(preds.NEK == dataset) & (preds.model_spec != 'GP_RBF') & (preds.true_label == 1)].copy()
    x['group'] = [model_group(a, b) for a, b in zip(x.strategy, x.model_spec)]
    frac = dict(split=split, dataset=dataset, n_actives=x.compound_id.nunique())
    for g in ('ORIG', 'UNDER', 'SMOTE'): frac[f'{g}_frac_missed'] = float(1 - x[x.group == g].prediction.mean())
    frac['all9_frac_missed'] = float(1 - x.prediction.mean()); hist = []
    for g, n_g in (('all 9', 9), ('ORIG', 3), ('UNDER', 4), ('SMOTE', 2)):
        y = x if g == 'all 9' else x[x.group == g]; missed = y.groupby('compound_id').prediction.agg(lambda v: len(v) - v.sum())
        assert (y.groupby('compound_id').size() == n_g).all(), (dataset, g)
        hist.append(dict(split=split, dataset=dataset, models=g, n_models=n_g, **{str(j): int((missed == j).sum()) for j in range(10)}))
    return frac, hist


def pooled_clusters(dataset, cutoff=0.6):
    """Label-free Butina clustering (1 - Tanimoto <= cutoff) of the pooled ORIG train + holdout + external compounds, as in plots/fig_7.ipynb.
    Returns a data frame with compound_id, base_rdkit_smiles, split, label, cluster (cluster ids follow RDKit's order, so they match the notebook for cutoff 0.6)."""
    o = pd.read_csv(REPO / 'datasets' / 'ORIG' / f'{dataset}_MFP_ORIG.csv', usecols=['compound_id', 'base_rdkit_smiles', 'subset', 'active'])
    train = o[o.subset == 'train'].assign(split='train').rename(columns={'active': 'label'}).reset_index(drop=True)
    hold = o[o.subset == 'test'].assign(split='holdout').rename(columns={'active': 'label'}).reset_index(drop=True)
    P = load_predictions('external'); P = P[(P.NEK == dataset) & (P.model_spec != 'GP_RBF')]
    ext = P.drop_duplicates('compound_id')[['compound_id', 'base_rdkit_smiles', 'true_label']].rename(columns={'true_label': 'label'}).assign(split='external').reset_index(drop=True)
    pool = pd.concat([train, hold, ext])[['compound_id', 'base_rdkit_smiles', 'split', 'label']].reset_index(drop=True)
    f = fps(pool.base_rdkit_smiles); n = len(f); d = []
    for i in range(1, n): d.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(f[i], f[:i])))
    lab = np.zeros(n, int)
    for k, c in enumerate(Butina.ClusterData(d, n, cutoff, isDistData=True)): lab[list(c)] = k
    return pool.assign(cluster=lab)


def consistent_fp_table(dataset, k=8):
    """External consistent FPs of one dataset (true inactive called active by >= k of the 9 final models): compound_id, smiles, n_models_active, 0.6 cluster, NEK pIC50."""
    c = per_compound(load_predictions('external'), dataset, 9); fp = select(c, 'FP', k, 9).reset_index().rename(columns={'n_active': 'n_models_active'})
    cl = pooled_clusters(dataset).set_index('compound_id').cluster; fp['cluster_06'] = fp.compound_id.map(cl)
    pic = pd.read_csv(REPO / 'datasets' / '0_external' / '20260306_round1_final_pIC50s_for_ML.csv').drop_duplicates('compound_id').set_index('compound_id')
    col = f"{dataset.split('_')[0]}_mean_pIC50"; fp['pIC50'] = fp.compound_id.map(pic[col]) if col in pic.columns else np.nan
    return fp[['compound_id', 'smiles', 'n_models_active', 'cluster_06', 'pIC50']].rename(columns={'smiles': 'base_rdkit_smiles'})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--k', type=int, default=8, help='number of the 9 final models that must agree (default 8)')
    ap.add_argument('--out-dir', default=str(MC / 'tables'), help='output folder for the CSV files (not committed)')
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    K12 = {'FP': 10, 'FN': 8}                              # the older 12-model definitions, for comparison
    rows, other_rows, combined, counts, sweep, fracs, hists = [], [], [], [], [], [], []
    preds = {sp: load_predictions(sp) for sp in SPLITS}
    for ds in DATASETS:
        orig = pd.read_csv(REPO / 'datasets' / 'ORIG' / f'{ds}_MFP_ORIG.csv', usecols=['base_rdkit_smiles', 'subset', 'active'])
        train = orig[orig.subset == 'train']
        fa, fi = fps(train[train.active == 1].base_rdkit_smiles), fps(train[train.active == 0].base_rdkit_smiles)
        for sp in SPLITS:
            c9, c12 = per_compound(preds[sp], ds, 9), per_compound(preds[sp], ds, 12)
            for kind in ('FP', 'FN'):
                new, old = summarise(select(c9, kind, args.k, 9), fa), summarise(select(c12, kind, K12[kind], 12), fa)
                rows.append(dict(dataset=ds, split=sp, error_type=kind, K=f'{args.k} of 9', n=new['n'], mean_ADI=new['mean_ADI'],
                                 mean_distance_to_nearest_train_active=new['mean_distance'], mean_similarity_to_nearest_train_active=new['mean_similarity'],
                                 flag_n_lt_3=new['n'] < 3, n_12model=old['n'], mean_ADI_12model=old['mean_ADI'], mean_distance_12model=old['mean_distance'],
                                 definition_12model=f'{kind} at >= {K12[kind]} of 12'))
            c9 = c9.assign(dist=nearest_distance(fps(c9.smiles), fa))
            sweep += matched_threshold_rows(c9, sp, ds); fr, hi = group_tables(preds[sp], c9, sp, ds); fracs.append(fr); hists += hi
            fp = select(c9, 'FP', args.k, 9)
            for cid, r in fp.iterrows():
                combined.append(dict(set=sp, dataset=ds, compound=cid, n_models_active=int(r.n_active)))
            inact = c9[c9.label == 0]
            counts.append(dict(set=sp, dataset=ds, n_inactives=len(inact), **{f'ge{k}_of_9': int((inact.n_active >= k).sum()) for k in (7, 8, 9)}))
            if sp == 'external':                           # consistent FPs vs the other inactives
                inact = inact.assign(is_fp=inact.n_active >= args.k)
                qf = fps(inact.smiles)
                inact['d_active'], inact['d_inactive'] = nearest_distance(qf, fa), nearest_distance(qf, fi)
                g = lambda m, col: inact.loc[m, col].mean() if m.sum() else np.nan
                o = dict(dataset=ds, n_FP=int(inact.is_fp.sum()), n_other_inactives=int((~inact.is_fp).sum()), n_all_inactives=len(inact))
                for nm, m in (('FP', inact.is_fp), ('other', ~inact.is_fp), ('all', pd.Series(True, index=inact.index))):
                    o[f'dist_nearest_train_active_{nm}'], o[f'dist_nearest_train_inactive_{nm}'] = g(m, 'd_active'), g(m, 'd_inactive')
                other_rows.append(o)
    pd.DataFrame(rows).round(4).to_csv(out / 'consistent_errors_per_dataset.csv', index=False)
    pd.DataFrame(other_rows).round(4).to_csv(out / 'other_inactives_distance.csv', index=False)
    pd.DataFrame(combined).to_csv(out / 'consistent_FP_combined.csv', index=False)
    pd.DataFrame(counts).to_csv(out / 'consistent_FP_counts.csv', index=False)
    order = lambda d: d.assign(_s=d.split.map({'external': 0, 'holdout': 1}), _d=d.dataset.map({x: i for i, x in enumerate(DATASETS)}))
    pd.DataFrame(sweep).pipe(order).sort_values(['k', '_s', '_d']).drop(columns=['_s', '_d']).round(3).to_csv(out / 'fn_vs_fp_matched_threshold.csv', index=False)
    pd.DataFrame(fracs).round(3).to_csv(out / 'fraction_of_actives_missed_by_group.csv', index=False)
    pd.DataFrame(hists).to_csv(out / 'histogram_models_missing_each_active.csv', index=False)
    pd.set_option('display.width', 220)
    print(pd.DataFrame(rows).round(2).drop(columns=['definition_12model']).to_string(index=False))
    print(f'\nwrote 7 CSV files to {out}')


if __name__ == '__main__':
    main()
