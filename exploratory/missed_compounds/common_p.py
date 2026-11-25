"""Shared loader: per-compound table (calls, clusters; BRF labelled UNDER) + class-1 probabilities p per model."""
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import os
import numpy as np, pandas as pd
OUT = os.path.dirname(os.path.abspath(__file__))
CORE = f"{REPO}"
TYPE_ORDER = ['RF', 'RF_W', 'BRF', 'BRF_W', 'GP_M', 'GP_RBF']
STRAT_ORDER = ['ORIG', 'UNDER', 'SMOTE']

def mname(spec, feat, strat):
    return f"{spec}-{feat}-{'UNDER' if spec in ('BRF', 'BRF_W') else strat}"

def model_order(models):
    key = lambda m: (m.split('-')[1] != 'MFP', TYPE_ORDER.index(m.split('-')[0]), STRAT_ORDER.index(m.split('-')[2]))
    return sorted(models, key=key)

def load():
    C = pd.read_csv(f"{OUT}/tables/per_compound_calls_clusters.csv")
    parts = []
    for fam in ('RF', 'GP'):
        for st in ('holdout', 'external'):
            d = pd.read_csv(f"{CORE}/paper_results/all_{fam}_prod_{st}_preds.csv", usecols=['NEK', 'compound_id', 'feat_type', 'strategy', 'model_spec', 'pred_prob_class1'])
            d['set'] = st; parts.append(d)
    P = pd.concat(parts)
    P['m'] = [mname(a, b, c) for a, b, c in zip(P.model_spec, P.feat_type, P.strategy)]
    Pw = P.pivot_table(index=['NEK', 'set', 'compound_id'], columns='m', values='pred_prob_class1', aggfunc='first')
    models = model_order(list(Pw.columns))
    Pw = Pw[models]
    C = C.set_index(['NEK', 'set', 'compound_id'])
    assert set(models) <= set(C.columns), set(models) - set(C.columns)
    return C, Pw, models
