"""Draw the anilino-pyrazolopyrimidine cores and the 3,4,5-trimethoxyanilino
fragment used in the missed-actives analysis, and show them highlighted on
example missed actives.  Run from the repo root."""
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

CORE_A = Chem.MolFromSmarts('c-[NX3;H1]-c1ncc2[#7]:[#7]:c(-a):c2n1')   # pyrazolo[4,3-d]pyrimidine
CORE_B = Chem.MolFromSmarts('c-[NX3;H1]-c1ncc2c(-a)[#7]:[#7]c2n1')     # pyrazolo[3,4-d]pyrimidine
TMP = Chem.MolFromSmarts('c1c(OC)c(OC)c(OC)cc1[NX3;H1]-c')            # 3,4,5-trimethoxyanilino
RED, BLUE = (1.0, 0.55, 0.55), (0.55, 0.7, 1.0)


def colour(mol, hits):
    atoms, cols = [], {}
    for q, c in hits:
        m = mol.GetSubstructMatch(q)
        for a in m:
            atoms.append(a)
            cols.setdefault(a, c)
    return sorted(set(atoms)), cols


# key structures: a representative member of each class, motif highlighted
keys = [
    ('Core A: 5-anilino-3-aryl-1H-pyrazolo[4,3-d]pyrimidine', 'c1ccc(Nc2ncc3[nH]nc(-c4ccccc4)c3n2)cc1', CORE_A, RED),
    ('Core B: 6-anilino-3-aryl-pyrazolo[3,4-d]pyrimidine', 'c1ccc(Nc2ncc3c(-c4ccccc4)n[nH]c3n2)cc1', CORE_B, RED),
    ('Fragment: 3,4,5-trimethoxyanilino (any core)', 'COc1cc(Nc2ccccc2)cc(OC)c1OC', TMP, BLUE),
]
mols, hl, hc, leg = [], [], [], []
for name, smi, q, col in keys:
    m = Chem.MolFromSmiles(smi)
    a, c = colour(m, [(q, col)])
    mols.append(m), hl.append(a), hc.append(c), leg.append(name)

# example missed actives, core (red) and trimethoxyanilino fragment (blue) highlighted
act = pd.read_csv('plots/model_agreement/actives_with_status.csv')
miss = act[act.status == 'missed_both']
want = [('NEK2_binding', 'SMDC_1191212'), ('NEK5_binding', 'SMDC_1191231'),
        ('NEK9_inhibition', 'SMDC_1191440')]
for nek, cid in want:
    r = miss[(miss.NEK == nek) & (miss.compound_id == cid)].iloc[0]
    m = Chem.MolFromSmiles(r.smiles)
    a, c = colour(m, [(CORE_A, RED), (CORE_B, RED), (TMP, BLUE)])
    mols.append(m), hl.append(a), hc.append(c)
    leg.append(f"missed: {cid} ({nek.replace('_', ' ')})")

W, H = 400, 330
d = rdMolDraw2D.MolDraw2DCairo(3 * W, 2 * H, W, H)
d.drawOptions().legendFontSize = 15
d.DrawMolecules(mols, highlightAtoms=hl, highlightAtomColors=hc, legends=leg)
d.FinishDrawing()
open('plots/model_agreement/core_and_fragment.png', 'wb').write(d.GetDrawingText())
print('wrote plots/model_agreement/core_and_fragment.png')


# ------------------------------------------- all actives missed by both models
miss = miss.sort_values(['NEK', 'split', 'compound_id']).reset_index(drop=True)
mols, hl, hc, leg = [], [], [], []
n_core = n_frag = 0
for r in miss.itertuples():
    m = Chem.MolFromSmiles(r.smiles)
    a, c = colour(m, [(CORE_A, RED), (CORE_B, RED), (TMP, BLUE)])
    n_core += m.HasSubstructMatch(CORE_A) or m.HasSubstructMatch(CORE_B)
    n_frag += m.HasSubstructMatch(TMP)
    mols.append(m), hl.append(a), hc.append(c)
    leg.append(f"{r.NEK.replace('_', ' ')} | {r.split}\n{r.compound_id}  "
               f"NNact {r.nn_train_active_sim:.2f} NNinact {r.nn_train_inactive_sim:.2f}\n"
               f"RF {r.rf_score:.2f}  GP {r.gp_score:.3f}")
cols = 6
rows = -(-len(mols) // cols)
d = rdMolDraw2D.MolDraw2DCairo(cols * 330, rows * 290, 330, 290)
d.drawOptions().legendFontSize = 13
d.DrawMolecules(mols, highlightAtoms=hl, highlightAtomColors=hc, legends=leg)
d.FinishDrawing()
open('plots/model_agreement/missed_actives_grid_highlighted.png', 'wb').write(d.GetDrawingText())
print(f"wrote missed_actives_grid_highlighted.png: {len(mols)} molecules, "
      f"{n_core} with a pyrazolopyrimidine core (red), {n_frag} with the trimethoxyanilino fragment (blue)")
