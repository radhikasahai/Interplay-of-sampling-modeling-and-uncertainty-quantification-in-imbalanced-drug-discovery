"""Actives that the UNDER models miss but the ORIG models catch: are they a series?

For the NEKs where UNDER loses recall (NEK2_binding, NEK9_inhibition): actives (holdout + external,
MFP, CV threshold) missed by at least one UNDER model (RF-UNDER, GP_M-UNDER) and caught by both
ORIG models (RF-ORIG, GP_M-ORIG). Reports clusters (Morgan Tanimoto >= 0.5), shared Bemis-Murcko
scaffolds, membership of the anilino-pyrazolopyrimidine core / trimethoxyanilino fragment, library
of origin, similarity to the NEK's training actives, and draws them (red = core, blue = fragment).
Run from the repo root:  .venv/bin/python plots/under_specific_misses.py
"""
from collections import Counter

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
QA = Chem.MolFromSmarts('c-[NX3;H1]-c1ncc2[#7]:[#7]:c(-a):c2n1')
QB = Chem.MolFromSmarts('c-[NX3;H1]-c1ncc2c(-a)[#7]:[#7]c2n1')
TMP = Chem.MolFromSmarts('c1c(OC)c(OC)c(OC)cc1[NX3;H1]-c')
RED, BLUE = (1.0, 0.55, 0.55), (0.55, 0.7, 1.0)
CFG = ['RF-ORIG', 'GP_M-ORIG', 'RF-UNDER', 'GP_M-UNDER']
cols = ['NEK', 'compound_id', 'base_rdkit_smiles', 'feat_type', 'strategy', 'model_spec', 'true_label',
        'prediction_cv', 'pred_prob_class1', 'ADdist']
d = pd.concat([pd.read_csv(f"results/all_{f}_prod_{s}_preds.csv", usecols=cols).assign(split=s)
               for f in ('RF', 'GP') for s in ('holdout', 'external')])
d = d[d.feat_type == 'MFP'].copy()
d['config'] = d.model_spec + '-' + d.strategy
d = d[d.config.isin(CFG) & (d.true_label == 1)]
call = d.pivot_table(index=['NEK', 'split', 'compound_id'], columns='config', values='prediction_cv', aggfunc='first')[CFG]
smi = d.drop_duplicates(['NEK', 'split', 'compound_id']).set_index(['NEK', 'split', 'compound_id']).base_rdkit_smiles


def annotate(m):
    return dict(core=m.HasSubstructMatch(QA) or m.HasSubstructMatch(QB), frag=m.HasSubstructMatch(TMP))


for nek in ['NEK2_binding', 'NEK9_inhibition']:
    c = call.loc[nek].astype(bool)
    sel = c[(c['RF-ORIG'] & c['GP_M-ORIG']) & (~c['RF-UNDER'] | ~c['GP_M-UNDER'])]
    allact = c
    print("=" * 100, f"\n{nek}: {len(allact)} actives; {len(sel)} are missed by >=1 UNDER model but caught by both ORIG models "
          f"(RF-UNDER misses {(~c['RF-UNDER']).sum()}, GP_M-UNDER misses {(~c['GP_M-UNDER']).sum()}, both {(~c['RF-UNDER'] & ~c['GP_M-UNDER']).sum()})\n")
    # training set
    t = pd.read_csv(f"datasets/ORIG/{nek}_MFP_ORIG.csv", usecols=['base_rdkit_smiles', 'subset', 'active'])
    t = t[t.subset == 'train']
    act_fp = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in t[t.active == 1].base_rdkit_smiles]
    print(f"training actives: {len(act_fp)}; UNDER training set size = 2 x {len(act_fp)} = {2 * len(act_fp)} of {len(t)} compounds\n")
    recs = []
    for (split, cid), r in sel.iterrows():
        m = Chem.MolFromSmiles(smi.loc[(nek, split, cid)])
        fp = gen.GetFingerprint(m)
        recs.append(dict(split=split, compound_id=cid, smiles=Chem.MolToSmiles(m),
                         RF_UNDER_missed=not r['RF-UNDER'], GP_UNDER_missed=not r['GP_M-UNDER'],
                         nn_train_active=max(DataStructs.BulkTanimotoSimilarity(fp, act_fp)),
                         scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=m), fp=fp, mol=m, **annotate(m)))
    R = pd.DataFrame(recs)
    if R.empty:
        continue
    print(R.groupby('split').size().rename('count by split').to_string(), "\n")
    print(f"core members: {int(R.core.sum())}/{len(R)};  trimethoxyanilino: {int(R.frag.sum())}/{len(R)};  "
          f"median nearest-training-active Tanimoto {R.nn_train_active.median():.2f}")
    others = [r for r in call.loc[nek].index if r not in set(zip(sel.index.get_level_values(0), sel.index.get_level_values(1)))]
    base = [annotate(Chem.MolFromSmiles(smi.loc[(nek, s, cid)])) for s, cid in others]
    print(f"for comparison, all OTHER actives of this NEK: core {sum(b['core'] for b in base)}/{len(base)}, "
          f"fragment {sum(b['frag'] for b in base)}/{len(base)}")
    fps = list(R.fp)
    dist = [1 - DataStructs.TanimotoSimilarity(fps[i], fps[j]) for i in range(1, len(fps)) for j in range(i)]
    cl = Butina.ClusterData(dist, len(fps), 0.5, isDistData=True) if len(fps) > 1 else []
    multi = [x for x in cl if len(x) > 1]
    print(f"Butina clusters (Tanimoto >= 0.5): {len(cl)} clusters, {len(multi)} with >1 member, "
          f"{sum(len(x) for x in multi)} compounds in them")
    for x in multi:
        print("   cluster:", [R.compound_id.iloc[k] for k in x])
    sc = Counter(s for s in R.scaffold if s)
    print("scaffolds shared by >1 compound:", {k: v for k, v in sc.items() if v > 1} or 'none', "\n")
    mols, hl, hc, leg = [], [], [], []
    for r in R.sort_values(['core', 'split'], ascending=False).itertuples():
        atoms, colr = [], {}
        for q, col in ((QA, RED), (QB, RED), (TMP, BLUE)):
            for a in r.mol.GetSubstructMatch(q):
                atoms.append(a)
                colr.setdefault(a, col)
        mols.append(r.mol), hl.append(sorted(set(atoms))), hc.append(colr)
        who = ('RF+GP' if r.RF_UNDER_missed and r.GP_UNDER_missed else 'RF' if r.RF_UNDER_missed else 'GP')
        leg.append(f"{r.split} {r.compound_id}\nUNDER misses: {who}  NNact {r.nn_train_active:.2f}")
    ncol = 5
    nrow = -(-len(mols) // ncol)
    dr = rdMolDraw2D.MolDraw2DCairo(ncol * 340, nrow * 300, 340, 300)
    dr.drawOptions().legendFontSize = 13
    dr.DrawMolecules(mols, highlightAtoms=hl, highlightAtomColors=hc, legends=leg)
    dr.FinishDrawing()
    open(f"plots/model_agreement/under_specific_misses_{nek}.png", 'wb').write(dr.GetDrawingText())
    R.drop(columns=['fp', 'mol']).to_csv(f"plots/model_agreement/under_specific_misses_{nek}.csv", index=False)
