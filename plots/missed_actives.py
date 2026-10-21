"""Draw the true actives that the best RF and best GP both miss, and ask whether
they share structure.

Best models are chosen per NEK from k-fold results (model_agreement_utils.py);
"missed" means predicted negative at the CV-selected threshold (prediction_cv).
For every evaluated active (holdout and external) it records the Morgan
(r=2, 2048-bit) Tanimoto similarity to the nearest TRAINING active and the
nearest TRAINING inactive of that NEK, and compares missed with caught actives.
Also reports pairwise similarity among the missed ones, Butina clusters and
Bemis-Murcko scaffolds.

Run from the repo root:  .venv/bin/python plots/missed_actives.py
"""
import os
from collections import Counter

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from scipy.stats import mannwhitneyu

from model_agreement_utils import KEY, NEKS, SPLITS, best_configs_per_nek, load_preds, wide

OUT = "plots/model_agreement"
os.makedirs(OUT, exist_ok=True)
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

preds = load_preds()
best, _ = best_configs_per_nek(preds, verbose=False)
pos = wide(preds, 'prediction_cv')
score = wide(preds, 'pred_prob_class1')

# one row per (NEK, split, compound) with the best RF / best GP verdicts
rows = []
smiles = preds.drop_duplicates(KEY).set_index(KEY)['base_rdkit_smiles']
truth = preds.drop_duplicates(KEY).set_index(KEY)['true_label']
for nek in NEKS:
    rfc, gpc = best['RF'][nek], best['GP'][nek]
    for split in SPLITS:
        m = (pos.index.get_level_values('NEK') == nek) & (pos.index.get_level_values('split') == split)
        idx = pos.index[m]
        ad = preds[(preds.NEK == nek) & (preds.split == split) & (preds.config == rfc)].set_index('compound_id')['ADdist']
        for key in idx:
            if truth.loc[key] != 1:
                continue
            rf_pos, gp_pos = int(pos.loc[key, rfc]), int(pos.loc[key, gpc])
            rows.append(dict(
                NEK=nek, split=split, compound_id=key[2], smiles=smiles.loc[key],
                RF=rfc, GP=gpc, rf_score=score.loc[key, rfc], gp_score=score.loc[key, gpc],
                rf_pos=rf_pos, gp_pos=gp_pos, ADdist=ad.get(key[2], np.nan),
                status=('caught_both' if rf_pos and gp_pos else
                        'missed_both' if not rf_pos and not gp_pos else
                        'missed_RF_only' if not rf_pos else 'missed_GP_only')))
act = pd.DataFrame(rows)

# similarity to the NEK's training set
nn_act, nn_inact, nn_label, fps = [], [], [], []
train_fp = {}
for nek in NEKS:
    t = pd.read_csv(f"datasets/ORIG/{nek}_MFP_ORIG.csv", usecols=['base_rdkit_smiles', 'subset', 'active'])
    t = t[t.subset == 'train']
    f = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in t.base_rdkit_smiles]
    train_fp[nek] = (f, t.active.values)
for _, r in act.iterrows():
    fp = gen.GetFingerprint(Chem.MolFromSmiles(r.smiles))
    fps.append(fp)
    f, y = train_fp[r.NEK]
    sims = np.array(DataStructs.BulkTanimotoSimilarity(fp, f))
    nn_act.append(sims[y == 1].max())
    nn_inact.append(sims[y == 0].max())
    nn_label.append(int(y[sims.argmax()]))
act['nn_train_active_sim'] = nn_act
act['nn_train_inactive_sim'] = nn_inact
act['nearest_train_is_active'] = nn_label
act['scaffold'] = [MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s)) for s in act.smiles]
act.drop(columns=['scaffold']).assign(scaffold=act.scaffold).to_csv(f"{OUT}/actives_with_status.csv", index=False)

pd.set_option('display.width', 220)
print("Actives by status (best RF and best GP per NEK, CV threshold):")
print(act.groupby(['split', 'status']).size().unstack(fill_value=0).to_string(), "\n")

miss = act[act.status == 'missed_both']
caught = act[act.status == 'caught_both']
print(f"missed by both: {len(miss)}   caught by both: {len(caught)}\n")
print("Similarity to the training set (median [IQR]); Mann-Whitney p for missed vs caught:")
for col in ['nn_train_active_sim', 'nn_train_inactive_sim', 'nearest_train_is_active', 'ADdist']:
    a, b = miss[col].dropna(), caught[col].dropna()
    p = mannwhitneyu(a, b).pvalue
    q = lambda s: f"{s.median():.2f} [{s.quantile(.25):.2f}-{s.quantile(.75):.2f}]"
    print(f"  {col:26s} missed {q(a)}   caught {q(b)}   p={p:.2g}")
print("\nPer NEK (missed_both / all actives scored):")
print(act.assign(missed=act.status == 'missed_both').groupby(['NEK', 'split'])
      .agg(actives=('missed', 'size'), missed=('missed', 'sum'),
           nn_act_missed=('nn_train_active_sim', lambda s: np.nan),).drop(columns='nn_act_missed').to_string())

# similarity among the missed actives
mi = miss.index.tolist()
mfp = [fps[i] for i in mi]
sim = np.array([DataStructs.BulkTanimotoSimilarity(f, mfp) for f in mfp])
iu = np.triu_indices(len(mi), 1)
rng = np.random.default_rng(0)
cidx = caught.index.tolist()
rand = []
for _ in range(2000):
    i, j = rng.choice(cidx, 2, replace=False)
    rand.append(DataStructs.TanimotoSimilarity(fps[i], fps[j]))
same_nek = np.array([[miss.NEK.iloc[a] == miss.NEK.iloc[b] for b in range(len(mi))] for a in range(len(mi))])[iu]
print(f"\nPairwise Tanimoto among the {len(mi)} missed actives: median {np.median(sim[iu]):.2f} "
      f"(same NEK {np.median(sim[iu][same_nek]):.2f}); random pairs of caught actives: median {np.median(rand):.2f}")
dist = [1 - sim[i, j] for i in range(1, len(mi)) for j in range(i)]
clusters = Butina.ClusterData(dist, len(mi), 0.5, isDistData=True)  # similarity >= 0.5
multi = [c for c in clusters if len(c) > 1]
print(f"Butina clusters (Tanimoto >= 0.5): {len(clusters)} clusters, {len(multi)} with >1 member, "
      f"{sum(len(c) for c in multi)} compounds in them")
for c in multi:
    print("   cluster:", [f"{miss.NEK.iloc[k]}/{miss.split.iloc[k]}/{miss.compound_id.iloc[k]}" for k in c])
sc = Counter(s for s in miss.scaffold if s)
print("Bemis-Murcko scaffolds shared by >1 missed active:",
      {k: v for k, v in sc.items() if v > 1} or "none")
cs = Counter(caught.scaffold)
print(f"Scaffold diversity: missed {len(sc)} distinct of {len(miss)}; caught {len(cs)} distinct of {len(caught)}")

# ------------------------------------------------------------------- the grid
mols = [Chem.MolFromSmiles(s) for s in miss.smiles]
legends = [f"{r.NEK.replace('_', ' ')} | {r.split}\n{r.compound_id}  "
           f"NNact {r.nn_train_active_sim:.2f} NNinact {r.nn_train_inactive_sim:.2f}\n"
           f"RF {r.rf_score:.2f}  GP {r.gp_score:.3f}" for r in miss.itertuples()]
ordr = [int(i) for i in np.lexsort((miss.split.values, miss.NEK.values))]
mols = [mols[i] for i in ordr]
legends = [legends[i] for i in ordr]
img = Draw.MolsToGridImage(mols, molsPerRow=6, subImgSize=(330, 290), legends=legends)
img.save(f"{OUT}/missed_actives_grid.png")
miss.iloc[ordr].drop(columns=['scaffold']).to_csv(f"{OUT}/missed_actives.csv", index=False)
print(f"\nwrote {OUT}/missed_actives_grid.png ({len(mols)} molecules) and tables")
