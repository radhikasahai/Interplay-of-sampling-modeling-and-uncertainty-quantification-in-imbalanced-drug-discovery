"""
Claude Opus 5 High 9/13/2026
Regenerate out-of-fold GP validation predictions from the saved pickles.

Why this exists
---------------
run_GP_kfold.py names its pickles `{nek}_{feat}_{samp}_{fold}_{kernel}.pkl`
with no iteration index, so all 10 iterations overwrite the same file and
what survives on disk is iteration 9. That is still a COMPLETE repeat: every
compound in the 80% training partition is held out in exactly one of the five
folds, so iteration 9 alone gives a full out-of-fold prediction set. Enough
for threshold selection; what it cannot give is the across-repeat threshold
spread.

This script does no training. It rebuilds iteration 9's fold split, loads each
fitted model and likelihood, and scores the validation fold with MC sampling,
which the old run_GP_kfold.py skipped.

Two deliberate differences from the old run_GP_kfold.py:

  1. MC probabilities. The old compute_uq=False branch in Trainer.predict
     (since removed) normalized `observed_pred.mean`, which is a latent mean
     in log-Dirichlet-parameter space, not a probability. It is mostly
     negative, so clamp_min(1e-12) flattened it and the normalization
     returned ~0.5. Any ROC_AUC computed from that path is not a real ROC-AUC.

  2. `prediction` is taken as probabilities.argmax(0) rather than
     dist.loc.max(0)[1]. The latter is argmax of the latent posterior mean,
     which disagrees with the MC-averaged probability by Jensen's inequality
     wherever the posterior is wide. The threshold you select here must apply
     to the same score definition you threshold in production.

Set N_SAMPLES to whatever production uses. If prod stays at 256 and this runs
at 4096, the threshold is selected against less MC noise than prod emits.
Raise both.

Usage
-----
    python regen_GP_kfold_preds.py
    python regen_GP_kfold_preds.py --feats MFP --kernels matern --iteration 9
"""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path
from time import time

import numpy as np
import pandas as pd
import torch

from create_datasets import create_kfolds, over_sampling, under_sampling
from GP_functions import Trainer, make_torch_tens_float
from model_utils import to_numpy

# Must match run_GP_kfold.py exactly.
ID_COLS = ["NEK", "compound_id", "base_rdkit_smiles", "subset", "active", "fold"]
RANDOM_STATE = 42
N_ITERATIONS_TRAINED = 300  # only used to construct Trainer; no training happens


def iteration_seeds(size: int = 10) -> np.ndarray:
    """Reproduce the per-iteration fold seeds from run_GP_kfold.py."""
    rng = np.random.default_rng(seed=42)
    return rng.integers(low=0, high=1_000_000, size=size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iteration", type=int, default=9,
                    help="which iteration's pickles survived on disk")
    ap.add_argument("--n-samples", type=int, default=4096)
    ap.add_argument("--neks", nargs="+", default=[
        "NEK2_binding", "NEK2_inhibition", "NEK3_binding",
        "NEK5_binding", "NEK9_binding", "NEK9_inhibition"])
    ap.add_argument("--feats", nargs="+", default=["MOE", "MFP"])
    ap.add_argument("--samps", nargs="+", default=["ORIG", "UNDER", "SMOTE"])
    ap.add_argument("--kernels", nargs="+", default=["RBF", "matern"])
    ap.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    args = ap.parse_args()

    t0 = time()
    repo_root = Path(__file__).resolve().parents[1]
    orig_datapath = repo_root / "datasets" / "ORIG"
    models_path = repo_root / "models"
    results_path = repo_root / "results"
    results_path.mkdir(parents=True, exist_ok=True)

    num = int(iteration_seeds(10)[args.iteration])
    print(f"iteration {args.iteration}: create_kfolds random_state={num}")

    rows, skipped = [], []

    for nek in args.neks:
        for feat in args.feats:
            src = orig_datapath / f"{nek}_{feat}_ORIG.csv"
            split_df = pd.read_csv(src)
            split_df = split_df.drop(columns=[
                c for c in ("pct_binding", "pct_inhibition") if c in split_df.columns])
            train = split_df.loc[split_df["subset"] == "train"].copy()
            folded = create_kfolds(train.copy(), num_splits=5, random_state=num)

            for fold in args.folds:
                fold_df = folded.copy()
                fold_df.loc[:, "subset"] = fold_df["fold"].apply(
                    lambda x: "test" if x == fold else "train")

                for samp in args.samps:
                    # Run the resampler exactly as training did, so the feature
                    # columns the model sees are built the same way. Only the
                    # 'test' rows are used below.
                    if samp == "SMOTE":
                        sampled_df = over_sampling(df=fold_df, random_state=RANDOM_STATE)
                    elif samp == "UNDER":
                        sampled_df = under_sampling(df=fold_df, random_state=RANDOM_STATE)
                    elif samp == "ORIG":
                        sampled_df = fold_df
                    else:
                        raise ValueError(samp)

                    # Guard: resampling must never touch the validation fold.
                    n_val = int((sampled_df["subset"] == "test").sum())
                    n_val_expected = int((fold_df["subset"] == "test").sum())
                    val_prev = float(
                        sampled_df.loc[sampled_df.subset == "test", "active"].mean())
                    assert n_val == n_val_expected, (
                        f"{nek} {feat} {samp} fold {fold}: validation fold changed "
                        f"from {n_val_expected} to {n_val} rows after resampling")
                    if val_prev > 0.25:
                        print(f"  WARNING {nek} {feat} {samp} fold {fold}: "
                              f"validation prevalence {val_prev:.2f} looks resampled")

                    tensor_dict = make_torch_tens_float(
                        df=sampled_df, subsets=["train", "test"], nonfeat_cols=ID_COLS)
                    val_X, val_y = tensor_dict["test"]

                    meta = (sampled_df.loc[sampled_df["subset"] == "test"]
                            .reset_index(drop=True)[ID_COLS])

                    for kernel in args.kernels:
                        stem = f"{nek}_{feat}_{samp}_{fold}_{kernel}"
                        mp = models_path / f"{stem}.pkl"
                        lp = models_path / f"{stem}_likelihood.pkl"
                        if not (mp.exists() and lp.exists()):
                            skipped.append(stem)
                            continue

                        with open(mp, "rb") as f:
                            model = pickle.load(f)
                        with open(lp, "rb") as f:
                            likelihood = pickle.load(f)

                        # Sanity: the unpickled ExactGP carries its own training
                        # inputs, so feature dimensionality must line up.
                        d_train = model.train_inputs[0].shape[-1]
                        assert d_train == val_X.shape[-1], (
                            f"{stem}: model expects {d_train} features, "
                            f"validation fold has {val_X.shape[-1]}")

                        torch.manual_seed(RANDOM_STATE)
                        np.random.seed(RANDOM_STATE)

                        trainer = Trainer(model, likelihood, N_ITERATIONS_TRAINED)
                        _, probabilities, prob_stds, entropy, _ = trainer.predict(
                            val_X, n_samples=args.n_samples)

                        probs = to_numpy(probabilities)
                        stds = to_numpy(prob_stds)
                        p1 = probs[1, :]
                        # Recast: Bayes decision under the posterior predictive,
                        # consistent with p1 >= 0.5 by construction.
                        pred = probs.argmax(0)
                        y = val_y.detach().cpu().numpy().astype(int).reshape(-1)

                        out = meta.copy()
                        out["model"] = f"{stem}_it{args.iteration}"
                        out["feat_type"] = feat
                        out["strategy"] = samp
                        out["model_spec"] = kernel
                        out["modeling_type"] = "GP"
                        out["set"] = "foldvalidation"
                        out["iteration"] = args.iteration
                        out["true_label"] = y
                        out["prediction"] = pred
                        out["pred_prob_class0"] = probs[0, :]
                        out["pred_prob_class1"] = p1
                        out["pred_prob_std_class1"] = stds[1, :]
                        out["pred_entropy"] = to_numpy(entropy)
                        out["mc_se_class1"] = stds[1, :] / np.sqrt(args.n_samples)
                        out["prediction_type"] = np.select(
                            [(pred == 1) & (y == 1), (pred == 1) & (y == 0),
                             (pred == 0) & (y == 1)],
                            ["TP", "FP", "FN"], default="TN")
                        rows.append(out)

                        print(f"  {stem}: n={len(out)} actives={y.sum()} "
                              f"recall@0.5={((pred == 1) & (y == 1)).sum() / max(y.sum(), 1):.2f} "
                              f"meanUQ={stds[1, :].mean():.3f}")

    preds = pd.concat(rows, ignore_index=True)
    out_path = results_path / f"all_GP_kfold_oof_preds_it{args.iteration}.csv"
    preds.to_csv(out_path, index=False)

    # Coverage check: within one iteration each compound must appear exactly
    # once per (NEK, feat, strategy, kernel). If not, the fold split did not
    # reproduce and the threshold would be selected on the wrong data.
    cov = (preds.groupby(["NEK", "feat_type", "strategy", "model_spec"])
                .agg(n=("compound_id", "size"),
                     n_unique=("compound_id", "nunique"),
                     n_folds=("fold", "nunique"),
                     prevalence=("true_label", "mean")))
    cov["complete_oof"] = cov["n"] == cov["n_unique"]
    print("\n=== coverage (n must equal n_unique) ===")
    print(cov.round(3).to_string())
    if not cov["complete_oof"].all():
        print("\nWARNING: duplicate compounds within an iteration. The fold "
              "split did not reproduce; check create_kfolds and the seed.")

    if skipped:
        print(f"\nskipped {len(skipped)} missing pickles, e.g. {skipped[:5]}")
    print(f"\nwrote {out_path}  ({len(preds)} rows, {time() - t0:.1f}s)")


if __name__ == "__main__":
    main()