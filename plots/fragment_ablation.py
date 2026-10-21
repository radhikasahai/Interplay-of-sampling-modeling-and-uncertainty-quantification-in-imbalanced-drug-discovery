"""Does the 3,4,5-trimethoxyanilino fragment drive the scores?

1. Training-set association: for each NEK, how enriched in actives are training
   compounds carrying the fragment, relative to the NEK's base rate.
2. Observational comparison inside the external anilino-pyrazolopyrimidine
   class: scores of compounds with vs without the fragment (and how many true
   matched pairs - same core side, different aniline - exist).
3. In-silico ablation with the REAL prod models: for every external compound
   that carries the fragment, clear the Morgan bits that come from the
   fragment (a) centred on its atoms ("centre") or (b) whose whole
   environment lies inside it ("pure"), rescore, and look at the shift in score
   and in the call at the CV threshold. A control clears the same NUMBER of
   random other set bits, so a shift larger than the control is specific to the
   fragment.

Run from the repo root:  .venv/bin/python plots/fragment_ablation.py
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

sys.path.insert(0, "main")
from GP_functions import Trainer  # noqa: E402,F401  (pickles need the module importable)

OUT = "plots/model_agreement"
NEKS = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
N_CONTROL, N_MC = 10, 4096
rng = np.random.default_rng(0)
pd.set_option('display.width', 230)

QA = Chem.MolFromSmarts('c-[NX3;H1]-c1ncc2[#7]:[#7]:c(-a):c2n1')
QB = Chem.MolFromSmarts('c-[NX3;H1]-c1ncc2c(-a)[#7]:[#7]c2n1')
TMP = Chem.MolFromSmarts('c1c(OC)c(OC)c(OC)cc1[NX3;H1]-c')
FRAG_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]      # ring carbons, 3 x OMe; not the anilino N or the other aryl
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def has_core(m):
    return m.HasSubstructMatch(QA) or m.HasSubstructMatch(QB)


# ------------------------------------------------ 1. training-set association
print("=" * 100, "\n1. Training compounds carrying the fragment, relative to each NEK's base rate\n")
rows = []
for nek in NEKS:
    t = pd.read_csv(f"datasets/ORIG/{nek}_MFP_ORIG.csv", usecols=['base_rdkit_smiles', 'subset', 'active'])
    t = t[t.subset == 'train']
    has = np.array([Chem.MolFromSmiles(s).HasSubstructMatch(TMP) for s in t.base_rdkit_smiles])
    base = t.active.mean()
    rows.append(dict(NEK=nek, train_n=len(t), base_rate=base, with_fragment=int(has.sum()),
                     active_with_fragment=int(t.active[has].sum()),
                     rate_with_fragment=t.active[has].mean(), lift=t.active[has].mean() / base))
assoc = pd.DataFrame(rows)
print(assoc.round(3).to_string(index=False), "\n")

# ------------------------------------- external compounds and prod predictions
ext = {}
for nek in NEKS:
    d = pd.read_csv(f"datasets/0_external/{nek}_MFP_external.csv")
    ext[nek] = d
fcols = [c for c in ext[NEKS[0]].columns if c.isdigit()]
smiles = ext[NEKS[0]].set_index('compound_id').base_rdkit_smiles
mols = {cid: Chem.MolFromSmiles(s) for cid, s in smiles.items()}
tmp_ids = [cid for cid, m in mols.items() if m.HasSubstructMatch(TMP)]
core_tmp_ids = [cid for cid in tmp_ids if has_core(mols[cid])]
print(f"external compounds with the fragment: {len(tmp_ids)} ({len(core_tmp_ids)} also with the core)\n")

preds = pd.concat([pd.read_csv(f"results/all_{f}_prod_external_preds.csv") for f in ('RF', 'GP')], ignore_index=True)
preds = preds[preds.feat_type == 'MFP'].copy()
preds['config'] = preds.model_spec + '-' + preds.strategy
configs = sorted(preds.config.unique())

# ------------------------------------------- 2. observational with / without
print("=" * 100, "\n2. Inside the external core class: score with vs without the fragment (median over configs)\n")
rows = []
core_ids = [cid for cid, m in mols.items() if has_core(m)]
p = preds[preds.compound_id.isin(core_ids)].copy()
p['frag'] = p.compound_id.map(lambda c: mols[c].HasSubstructMatch(TMP))
p['family'] = np.where(p.modeling_type == 'RF', 'RF', 'GP')
for (nek, fam), g in p.groupby(['NEK', 'family']):
    a = g[g.frag].groupby('config').pred_prob_class1.mean()
    b = g[~g.frag].groupby('config').pred_prob_class1.mean()
    act = g.drop_duplicates('compound_id').set_index('compound_id').true_label
    rows.append(dict(NEK=nek, family=fam, n_with=g[g.frag].compound_id.nunique(), n_without=g[~g.frag].compound_id.nunique(),
                     actives_with=int(act[[c for c in act.index if mols[c].HasSubstructMatch(TMP)]].sum()),
                     actives_without=int(act[[c for c in act.index if not mols[c].HasSubstructMatch(TMP)]].sum()),
                     score_with=a.median(), score_without=b.median(), diff=(a - b).median()))
obs = pd.DataFrame(rows)
print(obs.round(3).to_string(index=False))
obs.to_csv(f"{OUT}/fragment_with_vs_without_observational.csv", index=False)
# real matched pairs: same core side, different aniline
pairs = {}
for cid in core_ids:
    m = mols[cid]
    for q in (QA, QB):
        mt = m.GetSubstructMatch(q)
        if mt:
            b = m.GetBondBetweenAtoms(mt[0], mt[1]).GetIdx()
            fm = Chem.FragmentOnBonds(m, [b], addDummies=True)
            fr = Chem.GetMolFrags(fm)
            sm = Chem.GetMolFrags(fm, asMols=True)
            for x in sm:
                for a in x.GetAtoms():
                    a.SetIsotope(0)
            side = [i for i, f in enumerate(fr) if mt[0] in f][0]
            pairs.setdefault(Chem.MolToSmiles(sm[1 - side]), []).append((cid, mols[cid].HasSubstructMatch(TMP)))
            break
matched = [v for v in pairs.values() if any(t for _, t in v) and any(not t for _, t in v)]
print(f"\nTrue matched pairs (same core side, one aniline with and one without the fragment): {len(matched)} groups\n")

# ---------------------------------------------------------- 3. the ablation
def frag_atoms(m):
    s = set()
    for mt in m.GetSubstructMatches(TMP):
        s |= {mt[i] for i in FRAG_IDX}
    return s


def env_atoms(m, atom, radius):
    if radius == 0:
        return {atom}
    bonds = Chem.FindAtomEnvironmentOfRadiusN(m, radius, atom)
    s = {atom}
    for bi in bonds:
        b = m.GetBondWithIdx(bi)
        s |= {b.GetBeginAtomIdx(), b.GetEndAtomIdx()}
    return s


def make_variants(cid):
    m = mols[cid]
    ao = rdFingerprintGenerator.AdditionalOutput()
    ao.AllocateBitInfoMap()
    fp = gen.GetFingerprintAsNumPy(m, additionalOutput=ao).astype(np.float32)
    bi = ao.GetBitInfoMap()
    F = frag_atoms(m)
    centre, pure, touching = [], [], []
    for bit, envs in bi.items():
        if all(a in F for a, _ in envs):
            centre.append(bit)
            if all(env_atoms(m, a, r) <= F for a, r in envs):
                pure.append(bit)
        if any(a in F for a, _ in envs):
            touching.append(bit)
    base = fp.copy()
    v_centre, v_pure = base.copy(), base.copy()
    v_centre[centre] = 0
    v_pure[pure] = 0
    others = [b for b in np.flatnonzero(fp) if b not in set(touching)]
    ctrl = []
    for _ in range(N_CONTROL):
        v = base.copy()
        k = min(len(centre), len(others))
        v[rng.choice(others, k, replace=False)] = 0
        ctrl.append(v)
    return base, v_centre, v_pure, ctrl, len(centre), len(pure)


V = {cid: make_variants(cid) for cid in tmp_ids}
print(f"bits cleared per compound (median): centre {np.median([v[4] for v in V.values()]):.0f}, "
      f"pure {np.median([v[5] for v in V.values()]):.0f}")
# the rebuilt fingerprint must equal the dataset row
chk = ext[NEKS[0]].set_index('compound_id').loc[tmp_ids, fcols].values.astype(np.float32)
assert np.array_equal(chk, np.vstack([V[c][0] for c in tmp_ids])), "fingerprint mismatch"


def load(nek, config):
    spec, strat = config.split('-')
    root = f"models/{nek}_MFP_{strat}"
    if spec.startswith('GP'):
        with open(f"{root}_{spec}.pkl", 'rb') as f:
            model = pickle.load(f)
        with open(f"{root}_{spec}_likelihood.pkl", 'rb') as f:
            lik = pickle.load(f)
        tr = Trainer(model, lik, 300)
        def score(X):
            _, pr, _, _, _ = tr.predict(torch.as_tensor(X, dtype=torch.float32), n_samples=N_MC, mc_seed=42)
            return pr[1].numpy()
        return score
    with open(f"{root}_{spec}.pkl", 'rb') as f:
        model = pickle.load(f)
    return lambda X: model.predict_proba(X)[:, 1]


rows = []
for nek in NEKS:
    thr = preds[preds.NEK == nek].drop_duplicates('config').set_index('config').threshold_cv
    act = ext[nek].set_index('compound_id').active
    for config in configs:
        sc = load(nek, config)
        blocks = [np.vstack([V[c][0] for c in tmp_ids]), np.vstack([V[c][1] for c in tmp_ids]),
                  np.vstack([V[c][2] for c in tmp_ids])] + \
                 [np.vstack([V[c][3][k] for c in tmp_ids]) for k in range(N_CONTROL)]
        s = sc(np.vstack(blocks)).reshape(len(blocks), len(tmp_ids))
        t = thr[config]
        orig, cen, pur, ctl = s[0], s[1], s[2], s[3:]
        core_mask = np.array([c in set(core_tmp_ids) for c in tmp_ids])
        for sub, mask in [('all with fragment', np.ones(len(tmp_ids), bool)), ('core + fragment', core_mask)]:
            rows.append(dict(
                NEK=nek, family='GP' if config.startswith('GP') else 'RF', config=config, subset=sub, n=int(mask.sum()),
                d_centre=(cen - orig)[mask].mean(), d_pure=(pur - orig)[mask].mean(),
                d_control=(ctl - orig).mean(1)[:, None].repeat(1, 1).mean() if False else np.mean([(c - orig)[mask].mean() for c in ctl]),
                d_control_sd=np.std([(c - orig)[mask].mean() for c in ctl], ddof=1),
                flip_centre=((cen > t) != (orig > t))[mask].mean(),
                flip_control=np.mean([((c > t) != (orig > t))[mask].mean() for c in ctl]),
                pos_to_neg_centre=((orig > t) & ~(cen > t))[mask].mean(),
                neg_to_pos_centre=(~(orig > t) & (cen > t))[mask].mean()))
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/fragment_ablation_by_config.csv", index=False)

print("=" * 100, "\n3. In-silico ablation of the fragment bits, mean shift in score (ablated - original), mean over configs\n")
for sub in ['all with fragment', 'core + fragment']:
    r = res[res['subset'] == sub].groupby(['NEK', 'family'])[
        ['d_centre', 'd_pure', 'd_control', 'flip_centre', 'flip_control', 'pos_to_neg_centre', 'neg_to_pos_centre']].mean()
    r['d_control_sd'] = res[res['subset'] == sub].groupby(['NEK', 'family']).d_control_sd.mean()
    print(f"--- compounds: {sub} ---")
    print(r.round(3).to_string(), "\n")
summ = (res[res['subset'] == 'all with fragment'].groupby(['NEK', 'family'])[['d_centre', 'd_control']].mean().unstack())
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ = summ.join(assoc.set_index('NEK')[['rate_with_fragment', 'base_rate', 'lift']])
print("Shift vs the fragment's training association:\n", summ.round(3).to_string())
summ.to_csv(f"{OUT}/fragment_ablation_summary.csv")
