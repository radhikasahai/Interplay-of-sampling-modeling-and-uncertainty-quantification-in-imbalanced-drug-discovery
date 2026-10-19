from create_datasets import create_kfolds, over_sampling, under_sampling
from GP_functions import *
from threshold_utils import (CRITERIA, CRITERIA_INPUTS, KEY_COLS, METRIC_COLS,
                             build_thresholded_rows, implied_cost_ratio,
                             thresholds_from_oof)
from pathlib import Path
import argparse
import json
import os
import pickle
import pandas as pd
from time import time

# create kfold datasets (use 80% train and sample from 4 folds
# at a time and leave 1 for validation)
# train GP models for validation
#
# repeat for kfold calling 80% train and loop through folds
#
# Differences from the previous version:
#   - class probabilities always come from MC sampling (the old compute_uq=False
#     path produced ~0.5 for most compounds, so its ROC_AUC was not real)
#   - score_train=False: the training metrics were discarded anyway, and scoring
#     the (SMOTE-inflated) training set was where the time actually went
#   - model pickles carry the iteration index, so the repeats no longer
#     overwrite each other, plus a JSON manifest of the exact feature columns
#   - the validation fold is asserted to be untouched by resampling
#
# Threshold analysis, on top of that:
#   - Per-fold validation PREDICTIONS are saved, not just scalar metrics, so
#     out-of-fold thresholds can be selected later without refitting.
#   - Decision thresholds are selected from the pooled out-of-fold predictions
#     and written to GP_kfold_thresholds.csv, which run_prod_GP.py and
#     run_external_GP.py read so that every model is also scored at its own
#     operating point rather than only at a common 0.5.
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--iterations", nargs="+", type=int, default=None,
                        help="subset of repeat indices to run, e.g. --iterations 0 1 2")
    parser.add_argument("--vary-resampler-seed", action="store_true",
                        help="seed over/under sampling per repeat instead of fixing it at 42. "
                             "Off by default, which reproduces prior behaviour: the fold split "
                             "varies across repeats while the resampler seed does not, so the "
                             "repeats measure split sensitivity and NOT undersampling "
                             "realization variance. Turn on to measure the latter.")
    parser.add_argument("--feats", nargs="+", default=None,
                        help="override the featurisations to run, e.g. --feats MFP")
    parser.add_argument("--kernels", nargs="+", default=None,
                        help="override the GP kernels to run, e.g. --kernels matern")
    parser.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES,
                        help="MC draws. MUST match run_prod_GP.py.")
    parser.add_argument("--no-individual-preds", action="store_true",
                        help="skip the per-fold prediction CSVs and keep only the concatenated file")
    parser.add_argument("--target-recall", type=float, default=0.80,
                        help="required sensitivity for the target_recall criterion. "
                             "You declare the recall; the testing burden falls out.")
    parser.add_argument("--target-ppr", type=float, default=0.20,
                        help="testing budget as a fraction of the set, for the "
                             "target_ppr criterion. You declare the burden; the "
                             "recall falls out. The dual of --target-recall.")
    parser.add_argument("--cost-ratio", type=float, default=None,
                        help="C_FN/C_FP for the cost_ratio criterion. Omit to derive "
                             "it from the inverse class ratio of each model's own "
                             "training set, which is what class_weight='balanced' "
                             "assumes and which makes the threshold equal the "
                             "training prevalence.")
    parser.add_argument("--emit-criteria", nargs="+", default=["balanced_accuracy"],
                        choices=list(CRITERIA_INPUTS),
                        help="which CV criteria get their own metric rows in the "
                             "thresholded results file. All of them are always "
                             "written to the threshold table, so switching criterion "
                             "later needs no refit.")
    args = parser.parse_args()

    start_time = time()
    repo_root = Path(__file__).resolve().parents[1]
    datasets_root = repo_root / "datasets"
    orig_datapath = str(datasets_root / "ORIG")

    id_cols = ['NEK', 'compound_id', 'base_rdkit_smiles', 'subset', 'active', "fold"]
    # Column list built from groups rather than hand-listed, so a metric added
    # to calculate_binary_classification_metrics is not silently dropped on the
    # way out. The previous hand-written list predated average_precision,
    # enrichment_over_base, precision_defined, prevalence and the confusion
    # counts, all of which were computed and then discarded by the subset.
    ID_RESULT_COLS = ['NEK', 'model', 'strategy', 'feat_type', 'model_spec',
                      'modeling_type', 'fold', 'iteration', 'set']
    GP_EXTRA_COLS = ['threshold', 'threshold_source', 'implied_cost_ratio',
                     'implied_cost_ratio_model_scale', 'train_prevalence',
                     'n_mc_samples', 'n_mc_fragile', 'frac_mc_fragile',
                     'fit_loss_init', 'fit_loss_final', 'fit_loss_rel_change_last_100',
                     'fit_lengthscale_init', 'fit_lengthscale_final', 'fit_noise_final',
                     'fit_n_iterations_run']
    final_cols = ID_RESULT_COLS + METRIC_COLS + GP_EXTRA_COLS
    pred_meta_cols = ['NEK', 'compound_id', 'base_rdkit_smiles', 'subset', 'active', 'fold']

    random_state = 42

    test = args.test
    if test:
        size = 1
        pickled_model_path = str(repo_root / "models_test/")
        results_path = str(repo_root / "results_test/")
        neks = ['NEK2_binding', 'NEK2_inhibition']
        feats = ['MFP']
        folds = [1]
        samps = ['ORIG', 'SMOTE']
        kernel_type = ['matern']
    else:
        size = 10
        pickled_model_path = str(repo_root / "models/")
        results_path = str(repo_root / "results/")
        neks = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding',
                'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition']
        feats = ['MOE', 'MFP']
        folds = [1, 2, 3, 4, 5]
        samps = ['ORIG', 'UNDER', 'SMOTE']
        kernel_type = ['RBF', 'matern']

    # The k-fold grid must stay a SUPERSET of the production grid: a production
    # configuration with no k-fold counterpart has no CV threshold to apply.
    # Restrict here only to re-run a subset.
    if args.feats:
        feats = args.feats
    if args.kernels:
        kernel_type = args.kernels

    rng = np.random.default_rng(seed=42)  # Create a Generator object with a seed
    numbers = rng.integers(low=0, high=1_000_000, size=size)  # Generate random numbers
    print(numbers)

    iterations_to_run = args.iterations if args.iterations is not None else list(range(size))

    for p in (pickled_model_path, results_path):
        if not os.path.exists(p):
            os.makedirs(p)
    preds_dir = os.path.join(results_path, "kfold_preds_GP")
    if not args.no_individual_preds and not os.path.exists(preds_dir):
        os.makedirs(preds_dir)

    all_validation_results = []
    all_validation_preds = []
    count = 0
    for i, num in enumerate(list(numbers)):
        if i not in iterations_to_run:
            continue
        # Resampler seed: fixed at 42 by default (see --vary-resampler-seed).
        samp_seed = int(num) if args.vary_resampler_seed else random_state

        for nek in neks:
            for feat in feats:
                split_df = pd.read_csv(os.path.join(orig_datapath, f"{nek}_{feat}_ORIG.csv"))
                cols_to_drop = [c for c in ['pct_binding', 'pct_inhibition'] if c in split_df.columns]
                split_df = split_df.drop(columns=cols_to_drop)
                train = split_df.loc[split_df['subset'] == 'train'].copy()  # take only the training data (80%)
                folded_train_df = create_kfolds(train.copy(), num_splits=5, random_state=num)  # 5 fold split

                for fold in folds:  # then use these 5 folds for train/validation
                    fold_df = folded_train_df.copy()
                    fold_df.loc[:, "subset"] = fold_df["fold"].apply(lambda x: "test" if x == fold else "train")
                    n_val_expected = int((fold_df["subset"] == "test").sum())

                    for samp in samps:
                        if samp == "SMOTE":
                            sampled_df = over_sampling(df=fold_df, random_state=samp_seed)
                        elif samp == 'UNDER':
                            sampled_df = under_sampling(df=fold_df, random_state=samp_seed)
                        elif samp == 'ORIG':
                            sampled_df = fold_df
                        else:
                            raise ValueError(f"Unsupported sampling strategy: {samp}")

                        # Resampling must touch the training rows only. If the
                        # validation fold changes size or its prevalence jumps
                        # to ~50%, the validation data has been resampled and
                        # every metric from this fold is invalid.
                        n_val = int((sampled_df["subset"] == "test").sum())
                        val_prev = float(sampled_df.loc[sampled_df.subset == "test", "active"].mean())
                        if n_val != n_val_expected:
                            raise AssertionError(
                                f"{nek} {feat} {samp} fold {fold}: validation fold went from "
                                f"{n_val_expected} to {n_val} rows after resampling")
                        if val_prev > 0.25:
                            raise AssertionError(
                                f"{nek} {feat} {samp} fold {fold}: validation prevalence "
                                f"{val_prev:.2f} looks resampled")

                        tensor_dict = make_torch_tens_float(df=sampled_df, subsets=['train', 'test'], nonfeat_cols=id_cols)
                        trainX, train_y = tensor_dict['train']
                        testX, test_y = tensor_dict['test']
                        feat_names = tensor_dict['feature_names']
                        # Prevalence of the TRAINING portion this fold's model
                        # saw: ~0.04-0.11 for ORIG, 0.5 after UNDER or SMOTE.
                        # Recorded per row because the cost_ratio criterion needs
                        # it, and it is not recoverable from the validation fold,
                        # which stays at the natural rate.
                        train_prev = float(train_y.detach().cpu().numpy().mean())
                        # Natural (deployment) prevalence of the validation fold.
                        test_y_prev = float(test_y.detach().cpu().numpy().mean())

                        val_meta = (sampled_df.loc[sampled_df['subset'] == 'test']
                                    .reset_index(drop=True)[pred_meta_cols])

                        for kernel in kernel_type:
                            count += 1
                            root_name = f'{nek}_{feat}_{samp}_{fold}_it{i}'

                            print(f'{count}. {nek} {feat} {samp} {kernel} {fold} (it: {i})')
                            print(sampled_df['subset'].value_counts())

                            model, likelihood, _, test_metrics, _, test_preds = gp_models(
                                trainX,
                                train_y,
                                testX,
                                test_y,
                                kernel,
                                n_iterations=300,
                                n_samples=args.n_samples,
                                printout=False,
                                random_state=random_state,
                                score_train=False,
                            )
                            with open(os.path.join(pickled_model_path, f"{root_name}_{kernel}.pkl"), 'wb') as f:
                                pickle.dump(model, f)
                            with open(os.path.join(pickled_model_path, f"{root_name}_{kernel}_likelihood.pkl"), 'wb') as f:
                                pickle.dump(likelihood, f)
                            # Feature manifest: lets a later script verify that
                            # its feature matrix matches what this model saw,
                            # instead of discovering a width mismatch at
                            # predict time.
                            with open(os.path.join(pickled_model_path, f"{root_name}_{kernel}_features.json"), 'w') as f:
                                json.dump({
                                    "n_features": len(feat_names),
                                    "feature_names": feat_names,
                                    "nonfeat_cols": id_cols,
                                    "nek": nek, "feat_type": feat, "strategy": samp,
                                    "model_spec": kernel, "fold": fold, "iteration": i,
                                    "fold_seed": int(num), "resampler_seed": int(samp_seed),
                                    "n_mc_samples": args.n_samples,
                                    "n_train": int(trainX.shape[0]), "n_val": int(testX.shape[0]),
                                }, f, indent=2)

                            model_id = f'{nek}_{feat}_{samp}_{fold}_{kernel}_it{i}'

                            validation_results = pd.DataFrame(test_metrics, index=[0])
                            validation_results['NEK'] = nek
                            validation_results['model'] = model_id
                            validation_results['feat_type'] = feat
                            validation_results['strategy'] = samp
                            validation_results['model_spec'] = kernel
                            validation_results['fold'] = fold
                            validation_results['iteration'] = i
                            validation_results['modeling_type'] = 'GP'
                            validation_results['set'] = 'foldvalidation'
                            # The GP label is the argmax of the posterior
                            # predictive, which for two classes is exactly
                            # (pred_prob_class1 >= 0.5). Recording that makes
                            # the row directly comparable to the CV-threshold
                            # rows written after the loop.
                            validation_results['threshold'] = 0.5
                            validation_results['threshold_source'] = 'fixed_0.5'
                            # 0.5 on this model's own scale. The deployment-scale
                            # value differs for a resampled model, so record both.
                            validation_results['implied_cost_ratio_model_scale'] = (
                                implied_cost_ratio(0.5))
                            validation_results['train_prevalence'] = train_prev
                            validation_results['implied_cost_ratio'] = implied_cost_ratio(
                                0.5, train_prevalence=train_prev,
                                deployment_prevalence=float(test_y_prev))
                            all_validation_results.append(
                                validation_results.reindex(columns=final_cols))

                            # Per-compound out-of-fold predictions.
                            pred_df = val_meta.copy()
                            pred_df['model'] = model_id
                            pred_df['feat_type'] = feat
                            pred_df['strategy'] = samp
                            pred_df['model_spec'] = kernel
                            pred_df['modeling_type'] = 'GP'
                            pred_df['set'] = 'foldvalidation'
                            pred_df['iteration'] = i
                            pred_df['train_prevalence'] = train_prev
                            pred_df = pred_df.join(pd.DataFrame(test_preds))
                            all_validation_preds.append(pred_df)

                            if not args.no_individual_preds:
                                pred_df.to_csv(os.path.join(
                                    preds_dir, f"{model_id}_val_preds.csv"), index=False)

                            if count > 0 and count % 100 == 0:
                                print(f"Completed {count} models. Saving intermediate results...")
                                intermediate_results = pd.concat(all_validation_results, ignore_index=True)
                                current_intermediate_file = os.path.join(results_path, f"intermediate_GP_kfold_val_results_{count}.csv")
                                for existing_file in Path(results_path).glob("intermediate_GP_kfold_val_results_*.csv"):
                                    if str(existing_file) != current_intermediate_file:
                                        existing_file.unlink()
                                intermediate_results.to_csv(current_intermediate_file, index=False)
                                # Predictions too: a long run should not be able
                                # to lose everything on the last fold.
                                intermediate_preds = pd.concat(all_validation_preds, ignore_index=True)
                                current_pred_file = os.path.join(results_path, f"intermediate_GP_kfold_val_preds_{count}.csv")
                                for existing_file in Path(results_path).glob("intermediate_GP_kfold_val_preds_*.csv"):
                                    if str(existing_file) != current_pred_file:
                                        existing_file.unlink()
                                intermediate_preds.to_csv(current_pred_file, index=False)

    all_validation_results = pd.concat(all_validation_results, ignore_index=True)
    all_validation_results = all_validation_results.reindex(columns=final_cols)
    all_validation_results.to_csv(os.path.join(results_path, "all_GP_kfold_val_results.csv"), index=False)

    all_validation_preds = pd.concat(all_validation_preds, ignore_index=True)
    all_validation_preds.to_csv(os.path.join(results_path, "all_GP_kfold_val_preds.csv"), index=False)

    # Out-of-fold coverage check. Within one iteration, each compound must be
    # held out exactly once per (NEK, feat, strategy, kernel). n != n_unique
    # means the fold split did not partition cleanly and any threshold picked
    # from these predictions would be selected on duplicated data.
    cov = (all_validation_preds
           .groupby(['iteration', 'NEK', 'feat_type', 'strategy', 'model_spec'])
           .agg(n=('compound_id', 'size'), n_unique=('compound_id', 'nunique'),
                n_folds=('fold', 'nunique'), prevalence=('true_label', 'mean')))
    cov['complete_oof'] = cov['n'] == cov['n_unique']
    cov.to_csv(os.path.join(results_path, "all_GP_kfold_oof_coverage.csv"))
    if not cov['complete_oof'].all():
        print("\nWARNING: duplicate compounds within an iteration; see "
              "all_GP_kfold_oof_coverage.csv")
    else:
        print(f"\nOOF coverage OK across {len(cov)} configuration/iteration cells")

    # ------------------------------------------------------------------
    # Decision thresholds from the out-of-fold predictions
    # ------------------------------------------------------------------
    # Selection happens on each iteration's pooled five folds, which together
    # cover every training compound exactly once. The value carried forward is
    # the median across iterations. Thresholds are selected ONLY here, never on
    # the holdout or external sets.
    thr_summary, thr_per_iter = thresholds_from_oof(
        all_validation_preds, key_cols=KEY_COLS, criteria=CRITERIA,
        target_recall=args.target_recall, target_ppr=args.target_ppr,
        cost_ratio=args.cost_ratio)
    thr_summary.to_csv(os.path.join(results_path, "GP_kfold_thresholds.csv"), index=False)
    thr_per_iter.to_csv(os.path.join(
        results_path, "GP_kfold_thresholds_per_iteration.csv"), index=False)

    # Metrics at 0.5 and at each emitted CV threshold, per fold and for the
    # pooled out-of-fold set. Written separately from the per-fold fit results
    # above so neither file contains duplicated rows: that one is authoritative
    # for the fit diagnostics, this one for comparing operating points.
    thresholded = build_thresholded_rows(
        all_validation_preds, thr_summary, emit_criteria=args.emit_criteria,
        key_cols=KEY_COLS, modeling_type='GP')
    thresholded.to_csv(os.path.join(
        results_path, "all_GP_kfold_val_results_thresholded.csv"), index=False)

    print("\n=== CV-selected thresholds (median across iterations) ===")
    for crit in args.emit_criteria:
        sub = thr_summary[thr_summary.criterion == crit]
        if sub.empty:
            continue
        print(f"\ncriterion = {crit}")
        print(sub.groupby(['feat_type', 'strategy', 'model_spec'])
              [['threshold', 'threshold_iqr', 'threshold_min', 'threshold_max',
                'train_prevalence', 'elkan_threshold',
                'threshold_minus_train_prevalence', 'implied_cost_ratio']]
              .mean().round(4).to_string())

    pooled = thresholded[thresholded.aggregation == 'oof_pooled']
    if len(pooled):
        print("\n=== pooled out-of-fold performance: 0.5 vs CV threshold ===")
        print("(ROC_AUC and average_precision are threshold-free, so they are "
              "identical across rows for one model by construction)")
        print(pooled.groupby(['feat_type', 'strategy', 'model_spec', 'threshold_source'])
              [['threshold', 'recall', 'specificity', 'precision_defined',
                'enrichment_over_base', 'MCC', 'balanced_accuracy',
                'ROC_AUC', 'average_precision']].mean().round(3).to_string())

    # Fit-to-fit spread of recall, which is the number §5.1 needs: ORIG and
    # UNDER see the SAME 50 data partitions, so the split contribution is
    # common to both arms and a comparable spread bounds how much variance the
    # undersampling realization itself adds.
    per_fold = thresholded[thresholded.aggregation == 'fold']
    if len(per_fold):
        spread = (per_fold[per_fold.prevalence > 0]
                  .groupby(['feat_type', 'strategy', 'model_spec', 'threshold_source'])
                  ['recall'].agg(['mean', 'std', 'size']).round(3))
        spread.to_csv(os.path.join(results_path, "GP_kfold_fit_to_fit_spread.csv"))
        print("\n=== fit-to-fit recall spread across folds (empty folds excluded) ===")
        print(spread.to_string())

    end_time = time()
    elapsed_time = end_time - start_time
    print(f"Total execution time: {elapsed_time:.2f} seconds")
