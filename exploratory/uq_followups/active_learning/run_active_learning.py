"""Simulated active learning on the NanoBRET external set (MFP features only).

For each dataset the 387 shared external compounds are split 50/50 into a pool
and a test set, stratified on that NEK's NanoBRET label (5 split seeds; NEK2
and NEK9 binding/inhibition share labels, so they share splits). Starting from
the original 80% training set, each strategy picks 10 pool compounds per round
for 5 rounds; after each round the picks are added with their NanoBRET labels,
the model is retrained and scored on the test set.

Models reuse the production configs: ORIG RF and UNDER RF are
RandomForestClassifier(bootstrap=True, n_estimators=100, random_state=42) fit
through RF_functions.rf_models; UNDER GP_M is GP_functions.gp_models with the
Matern kernel, 300 iterations, 4096 MC draws, random_state 42 and GPyTorch's
default lengthscale start, as in run_prod_GP.py. UNDER is redone each round
with RandomUnderSampler(random_state=42) on the augmented training set, as in
create_datasets.under_sampling.

Strategies: random; uncertainty (pred_prob_std_class1, highest first); ADI
(calc_AD_kmean_dist_new, k=7, distance of each pool compound to the current
full labelled training set, i.e. before undersampling, recomputed each round;
highest first); exploit (pred_prob_class1, highest first). Ties are broken by
a seeded random key, not by row order.

Only threshold-free metrics are recorded: test ROC-AUC, test PR-AUC (average
precision) and the cumulative number of actives acquired. ROC-AUC/PR-AUC on the
original biochemical holdout are recorded as a side check.

Usage:
    python run_active_learning.py --time-one          # time a single cell
    python run_active_learning.py --seeds 0 1 2 3 4   # full grid
"""
from pathlib import Path
import argparse
import contextlib
import io
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# Repo root, found by walking up rather than by a fixed number of parents: this folder
# has already moved once (paper_results/active_learning -> exploratory/uq_followups/active_learning).
REPO = next(q for q in (HERE, *HERE.parents) if (q / 'main').is_dir() and (q / 'plots').is_dir())
sys.path.insert(0, str(REPO / "main"))
sys.path.insert(0, str(REPO / "plots"))

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from imblearn.under_sampling import RandomUnderSampler

from create_datasets import get_arrays
from RF_functions import rf_models, rf_results
from distance_distributions import calc_AD_kmean_dist_new, ad_dist_metric

DATASETS = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding',
            'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
MODELS = ['ORIG_RF', 'UNDER_RF', 'UNDER_GP_M']
STRATEGIES = ['random', 'uncertainty', 'ADI', 'exploit']
ID_COLS = ['NEK', 'compound_id', 'base_rdkit_smiles', 'subset', 'active']
N_ROUNDS = 5
BATCH = 10
RANDOM_STATE = 42


# The derived per-dataset CSVs are gitignored build products, so they may live in
# another checkout of the repo. --data-root points at the one that has them; it is
# passed to the worker processes through the environment, since they re-import this
# module rather than inheriting its globals.
DATA_ROOT = Path(os.environ.get("ATOM_AL_DATA_ROOT") or (REPO / "datasets"))


def load_dataset(nek):
    ds = DATA_ROOT
    orig = pd.read_csv(ds / "ORIG" / f"{nek}_MFP_ORIG.csv")
    orig = orig.drop(columns=[c for c in ['pct_binding', 'pct_inhibition'] if c in orig.columns])
    ext = pd.read_csv(ds / "0_external" / f"{nek}_MFP_external.csv")
    ext = ext.drop(columns=[c for c in ['pct_binding', 'pct_inhibition'] if c in ext.columns])
    ext['subset'] = 'external'
    ext = ext[orig.columns]
    arr = get_arrays(df=orig, subsets=['train', 'test'], nonfeat_cols=ID_COLS)
    extX, exty = get_arrays(df=ext, subsets=['external'], nonfeat_cols=ID_COLS)['external']
    a = lambda v: np.asarray(v, dtype=float)
    return dict(trainX=a(arr["train"][0]), trainy=a(arr["train"][1]).ravel().astype(int),
                holdX=a(arr["test"][0]), holdy=a(arr["test"][1]).ravel().astype(int),
                extX=a(extX), exty=a(exty).ravel().astype(int), ext_ids=ext['compound_id'].to_numpy())


def split_external(exty, seed):
    idx = np.arange(len(exty))
    pool, test = train_test_split(idx, test_size=0.5, stratify=exty, random_state=seed)
    return np.sort(pool), np.sort(test)


def undersample(X, y):
    rus = RandomUnderSampler(random_state=RANDOM_STATE)
    rus.fit_resample(X, y)
    keep = rus.sample_indices_
    return X[keep], y[keep]


def fit_predict(model_name, X, y, evals):
    """Fit one model on (X, y); return {name: (prob1, std1)} for each eval matrix."""
    if model_name.startswith('UNDER'):
        X, y = undersample(X, y)
    out = {}
    if model_name.endswith('RF'):
        rf = RandomForestClassifier(bootstrap=True, random_state=RANDOM_STATE, n_estimators=100)
        rf, *_ = rf_models(rf, X, y, X[:2], y[:2], score_train=False)
        for k, (eX, ey) in evals.items():
            _, p = rf_results(rf, eX, ey)
            out[k] = (p['pred_prob_class1'], p['pred_prob_std_class1'])
    else:
        import torch
        from GP_functions import gp_models
        tX = torch.as_tensor(X, dtype=torch.float32)
        ty = torch.as_tensor(y, dtype=torch.float32)
        names = list(evals)
        allX = torch.as_tensor(np.vstack([evals[k][0] for k in names]), dtype=torch.float32)
        ally = torch.as_tensor(np.concatenate([evals[k][1] for k in names]), dtype=torch.float32)
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, _, _, _, p = gp_models(tX, ty, allX, ally, 'GP_M', n_iterations=300,
                                         threshold=0.5, random_state=RANDOM_STATE,
                                         score_train=False)
        start = 0
        for k in names:
            n = len(evals[k][1])
            out[k] = (np.asarray(p['pred_prob_class1'][start:start + n]),
                      np.asarray(p['pred_prob_std_class1'][start:start + n]))
            start += n
    return out


def ranked_pick(score, rng, n):
    """Indices of the n highest scores; ties broken by a seeded random key."""
    tie = rng.random(len(score))
    order = np.lexsort((tie, -np.asarray(score)))
    return order[:n]


def safe_auc(fn, y, s):
    return float(fn(y, s)) if 0 < y.sum() < len(y) else np.nan


def run_cell(nek, model_name, strategy, seed, data=None):
    d = data or load_dataset(nek)
    pool, test = split_external(d['exty'], seed)
    rng = np.random.default_rng(1000 + seed)   # same random stream for every model and strategy
    X, y = d['trainX'], d['trainy']
    testX, testy = d['extX'][test], d['exty'][test]
    pool = list(pool)
    rows, n_act, picked_ids = [], 0, []
    for rnd in range(N_ROUNDS + 1):
        t0 = time.time()
        poolX, pooly = d['extX'][pool], d['exty'][pool]
        evals = {'test': (testX, testy), 'hold': (d['holdX'], d['holdy'])}
        if rnd < N_ROUNDS:
            evals['pool'] = (poolX, pooly)
        preds = fit_predict(model_name, X, y, evals)
        pt = preds['test'][0]
        ph = preds['hold'][0]
        rows.append(dict(dataset=nek, model=model_name, strategy=strategy, seed=seed, round=rnd,
                         n_train=len(y), n_train_actives=int(y.sum()),
                         n_acquired=rnd * BATCH, cum_actives_acquired=n_act,
                         n_test=len(testy), n_test_actives=int(testy.sum()),
                         test_ROC_AUC=safe_auc(roc_auc_score, testy, pt),
                         test_PR_AUC=safe_auc(average_precision_score, testy, pt),
                         holdout_ROC_AUC=safe_auc(roc_auc_score, d['holdy'], ph),
                         holdout_PR_AUC=safe_auc(average_precision_score, d['holdy'], ph),
                         picked_ids=';'.join(picked_ids), fit_seconds=time.time() - t0))
        if rnd == N_ROUNDS:
            break
        p1, sd1 = preds['pool']
        if strategy == 'random':
            sel = rng.choice(len(pool), BATCH, replace=False)
        elif strategy == 'uncertainty':
            sel = ranked_pick(sd1, rng, BATCH)
        elif strategy == 'exploit':
            sel = ranked_pick(p1, rng, BATCH)
        elif strategy == 'ADI':
            adi, _, _ = calc_AD_kmean_dist_new(X, poolX, k=7, dist_metric=ad_dist_metric("MFP"))
            sel = ranked_pick(adi, rng, BATCH)
        else:
            raise ValueError(strategy)
        chosen = [pool[i] for i in sel]
        picked_ids = list(d['ext_ids'][chosen])
        n_act += int(d['exty'][chosen].sum())
        X = np.vstack([X, d['extX'][chosen]])
        y = np.concatenate([y, d['exty'][chosen]])
        pool = [p for i, p in enumerate(pool) if i not in set(sel)]
    return rows


def _worker(args):
    import torch
    torch.set_num_threads(1)
    nek, model_name, strategy, seed = args
    return run_cell(nek, model_name, strategy, seed)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--time-one', action='store_true')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--datasets', nargs='+', default=DATASETS)
    ap.add_argument('--models', nargs='+', default=MODELS)
    ap.add_argument('--strategies', nargs='+', default=STRATEGIES)
    ap.add_argument('--n-jobs', type=int, default=10)
    ap.add_argument('--data-root', default=None,
                    help="directory holding ORIG/ and 0_external/. Defaults to the repo's "
                         "datasets/, which in a fresh checkout is missing the gitignored "
                         "derived CSVs; point it at a checkout that has them.")
    ap.add_argument('--out', default=str(HERE / 'al_rounds.csv'))
    args = ap.parse_args()

    if args.data_root:
        os.environ['ATOM_AL_DATA_ROOT'] = str(Path(args.data_root).resolve())
        DATA_ROOT = Path(os.environ['ATOM_AL_DATA_ROOT'])
    print(f'data root: {DATA_ROOT}', flush=True)

    if args.time_one:
        for m in args.models:
            t0 = time.time()
            rows = run_cell(args.datasets[0], m, args.strategies[0], args.seeds[0])
            print(m, f'{time.time() - t0:.1f}s for 6 fits')
            print(pd.DataFrame(rows)[['round', 'n_train', 'cum_actives_acquired', 'test_ROC_AUC',
                                      'test_PR_AUC', 'holdout_ROC_AUC', 'fit_seconds']].round(3).to_string())
        sys.exit()

    from concurrent.futures import ProcessPoolExecutor
    tasks = [(n, m, s, sd) for n in args.datasets for m in args.models
             for s in args.strategies for sd in args.seeds]
    print(f'{len(tasks)} cells', flush=True)
    t0 = time.time()
    all_rows = []
    with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
        for i, rows in enumerate(ex.map(_worker, tasks), 1):
            all_rows.extend(rows)
            if i % 20 == 0:
                print(f'{i}/{len(tasks)} done, {time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(all_rows).to_csv(args.out, index=False)
    print(f'total {time.time() - t0:.0f}s')
