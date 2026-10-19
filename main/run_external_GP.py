from create_datasets import get_arrays
from GP_functions import *
from threshold_utils import (CRITERIA_INPUTS, KEY_COLS, implied_cost_ratio,
                             labels_at, lookup_threshold, metrics_at,
                             normalize_criterion)
from pathlib import Path
import argparse
import json
import os
import pickle
import numpy as np
import pandas as pd
from time import time

import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "plots"))
from distance_distributions import calc_AD_kmean_dist_new

ID_RESULT_COLS = [
    'NEK', 'model', 'strategy', 'feat_type', 'model_spec', 'modeling_type', 'set',
]
METRIC_COLS = [
    'cm', 'TN', 'FP', 'FN', 'TP',
    'recall', '1-specificity', 'specificity', 'accuracy',
    'precision', 'precision_defined', 'n_predicted_positive', 'prevalence',
    'enrichment_over_base',
    'f1', 'MCC', 'balanced_accuracy',
    'ROC_AUC', 'average_precision', 'average_precision_over_base',
]
GP_EXTRA_COLS = ['threshold', 'threshold_source', 'threshold_criterion',
                 'implied_cost_ratio', 'implied_cost_ratio_model_scale', 'train_prevalence',
                 'n_distinct_scores', 'n_tied_at_threshold',
                 'n_mc_samples', 'n_mc_fragile', 'frac_mc_fragile']
FINAL_COLS = ID_RESULT_COLS + METRIC_COLS + GP_EXTRA_COLS


def verify_features(manifest_path, feat_names, label, skip=False):
    """Check that the external feature matrix matches what the model was fit on.

    A pickled ExactGP carries its own training inputs, so predicting on a matrix
    whose columns are a different SET or a different ORDER does not raise: it
    silently returns numbers computed against the wrong features. The external
    CSV is built by a separate process from the training CSVs, so column order
    agreement is an assumption, not a guarantee.

    The manifest is written by run_prod_GP.py alongside each pickle. If it is
    missing, the pickle predates the manifest and should be regenerated rather
    than trusted.
    """
    if skip:
        return
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(
            f"{label}: no feature manifest at {manifest_path}. The pickle predates "
            f"the manifest, so its feature list cannot be verified. Re-run "
            f"run_prod_GP.py, or pass --skip-manifest-check to proceed unverified.")
    with open(manifest_path) as f:
        man = json.load(f)
    train_feats = man["feature_names"]
    if len(train_feats) != len(feat_names):
        raise AssertionError(
            f"{label}: model was fit on {len(train_feats)} features, external set "
            f"has {len(feat_names)}.")
    if train_feats != list(feat_names):
        first = next(i for i, (a, b) in enumerate(zip(train_feats, feat_names)) if a != b)
        raise AssertionError(
            f"{label}: feature columns differ at position {first} "
            f"(model expects {train_feats[first]!r}, external set has "
            f"{feat_names[first]!r}). Same names in a different order silently "
            f"produces wrong predictions.")


def load_and_predict(model_path, likelihood_path, testX, testy, kernel='matern', n_samples=DEFAULT_N_SAMPLES, mc_seed=None):
    """
    Get pickled model+likelihood and run predictions new datasets

    @args:
        model_path (str): path topickled model file
        likelihood_path (str): Path to the pickled likelihood file.
        testX (torch.Tensor), testy (torch.Tensor)
        kernel (str): Kernel type RBF or matern
        n_samples (int): MC draws for the class probabilities
        mc_seed (int, optional): seeds the MC draw so reruns reproduce
    @returns
        test_perf_df (pd.DataFrame): Prediction results and metrics on test data.
    """
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(likelihood_path, 'rb') as f:
        likelihood = pickle.load(f)

    # The pickle carries its own training inputs, so the width it expects is
    # directly checkable.
    d_train = model.train_inputs[0].shape[-1]
    if d_train != testX.shape[-1]:
        raise AssertionError(
            f"{model_path}: model expects {d_train} features, external set has "
            f"{testX.shape[-1]}.")

    trainer = Trainer(model, likelihood, iterations=300)
    metrics_dict, pred_dict = trainer.gp_results(testX, testy, n_samples=n_samples, printout=True, mc_seed=mc_seed)

    return metrics_dict, pred_dict

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES,
                        help="MC draws for the class probabilities. Keep identical to run_prod_GP.py.")
    parser.add_argument("--kernels", "--kernel", dest="kernels", nargs="+", default=["matern"],
                        help="GP kernel(s) to evaluate externally, e.g. --kernel RBF or "
                             "--kernels RBF matern. Default matern only, matching the "
                             "manuscript's external column.")
    parser.add_argument("--skip-manifest-check", action="store_true")
    parser.add_argument("--thresholds", default=None,
                        help="path to GP_kfold_thresholds.csv. Defaults to the one "
                             "in results_path. Without it only the fixed-0.5 rows "
                             "are written.")
    parser.add_argument("--threshold-criterion", default="balanced_accuracy", choices=list(CRITERIA_INPUTS),
                        help="which CV criterion's threshold to apply alongside 0.5")
    args = parser.parse_args()
    args.threshold_criterion = normalize_criterion(args.threshold_criterion)

    start_time = time()
    repo_root = Path(__file__).resolve().parents[1]
    datasets_root = repo_root / "datasets"

    id_cols = ['NEK', 'compound_id', 'base_rdkit_smiles', 'subset','active']

    random_state = 42

    if args.test:
        pickled_model_path = str(repo_root / "models_test")
        results_path = str(repo_root / "results_test")
        neks = ['NEK2_binding','NEK5_binding', 'NEK2_inhibition']
        samps = ['ORIG', 'UNDER', "SMOTE"]
    else:
        pickled_model_path = str(repo_root / "models")
        results_path = str(repo_root / "results")
        neks = [
            'NEK2_binding', 'NEK2_inhibition', 'NEK3_binding',
            'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition'
        ]
        samps = ['ORIG', 'UNDER', 'SMOTE']
        # kernel_type = ['RBF', 'matern']

    if not os.path.exists(pickled_model_path):
        os.makedirs(pickled_model_path)

    if not os.path.exists(results_path):
        os.makedirs(results_path)

    # Thresholds selected on the k-fold out-of-fold predictions of the
    # matching configuration. This is the one evaluation where the threshold is
    # genuinely out of sample twice over: it was chosen on CV folds of the
    # training partition, and it is applied to compounds that are neither in
    # the training data nor drawn from the same assay modality.
    thr_path = args.thresholds or os.path.join(results_path, "GP_kfold_thresholds.csv")
    if os.path.exists(thr_path):
        thr_table = pd.read_csv(thr_path)
        print(f"loaded {len(thr_table)} CV thresholds from {thr_path}")
    else:
        thr_table = None
        print(f"NOTE: no threshold table at {thr_path}; writing fixed-0.5 rows only. "
              f"Run run_GP_kfold.py first to produce it.")
    missing_thresholds = []

    all_test_results = []
    all_test_preds = []
    count = 0

    for nek in neks:
        for samp in samps:
            holdout_root_name = f'{nek}_MFP_{samp}'
            holdout_train_df = pd.read_csv(datasets_root / samp / f'{holdout_root_name}.csv')
            # Drop the label columns, or they enter the ADdist feature space.
            holdout_train_df = holdout_train_df.drop(columns=[
                c for c in ['pct_binding', 'pct_inhibition'] if c in holdout_train_df.columns])
            root_name = f'{nek}_MFP_external'
            samp_dir = '0_external'
            data_path = os.path.join(datasets_root, '0_external', f"{root_name}.csv")
            data_df = pd.read_csv(data_path)
            cols_to_drop = [c for c in ['pct_binding', 'pct_inhibition'] if c in data_df.columns]
            nb_data_df = data_df.drop(columns=cols_to_drop)
            nb_data_df['subset'] = 'external'

            # Prevalence of the training set this model saw: natural rate for
            # ORIG, 0.5 after UNDER or SMOTE. Needed to express a threshold as a
            # cost ratio on the deployment prior.
            train_prev = float(
                holdout_train_df.loc[holdout_train_df['subset'] == 'train', 'active'].mean())

            tensor_dict = make_torch_tens_float(df=nb_data_df, subsets=['external'], nonfeat_cols=id_cols)
            testX, testy = tensor_dict['external']
            feat_names = tensor_dict['feature_names']

            array_dict = get_arrays(df=holdout_train_df, subsets=['train'], nonfeat_cols=id_cols)
            trainX_np, _ = array_dict['train']
            array_dict = get_arrays(df=nb_data_df, subsets=['external'], nonfeat_cols=id_cols)
            testX_np, _ = array_dict['external']
            test_dist,_,_ = calc_AD_kmean_dist_new(trainX_np, testX_np, k=7)

            for kernel in args.kernels:
                count += 1
                label = f'{holdout_root_name}_{kernel}'
                print(f'{count}. {nek} MFP {samp} {kernel}')

                verify_features(f'{pickled_model_path}/{label}_features.json',
                                feat_names, label, args.skip_manifest_check)
                external_metrics, external_pred = load_and_predict(
                    f'{pickled_model_path}/{label}.pkl',
                    f'{pickled_model_path}/{label}_likelihood.pkl', testX, testy, kernel=kernel,
                    n_samples=args.n_samples, mc_seed=random_state)

                meta = {
                    'NEK': nek, 'model': label, 'feat_type': 'MFP',
                    'strategy': samp, 'model_spec': kernel,
                    'modeling_type': 'GP', 'set': 'external',
                }
                t_cv, thr_note = (None, "no threshold table")
                if thr_table is not None:
                    t_cv, thr_note = lookup_threshold(
                        thr_table, args.threshold_criterion, key_cols=KEY_COLS,
                        NEK=nek, modeling_type='GP', feat_type='MFP',
                        strategy=samp, model_spec=kernel)
                    if t_cv is None:
                        missing_thresholds.append(thr_note)
                        print(f"   WARNING: {thr_note}; fixed-0.5 row only")

                # Row 1: the library-default operating point.
                row05 = pd.DataFrame(external_metrics, index=[0])
                for k, v in meta.items():
                    row05[k] = v
                row05['threshold'] = 0.5
                row05['threshold_source'] = 'fixed_0.5'
                row05['threshold_criterion'] = ''
                # A 0.5 cutoff on this model's own scale asserts a missed active and
                # a wasted test cost the same. Set explicitly because this row comes
                # from the model function, not from metrics_at. The deployment-scale
                # value differs for a resampled model.
                row05['implied_cost_ratio_model_scale'] = implied_cost_ratio(0.5)
                row05['train_prevalence'] = train_prev
                row05['implied_cost_ratio'] = implied_cost_ratio(
                    0.5, train_prevalence=train_prev,
                    deployment_prevalence=row05['prevalence'].iloc[0])
                all_test_results.append(row05.reindex(columns=FINAL_COLS))

                # Row 2: the CV-selected operating point.
                if t_cv is not None:
                    row_cv = metrics_at(
                        external_pred['true_label'], external_pred['pred_prob_class1'],
                        t_cv, f'cv_{args.threshold_criterion}',
                        train_prevalence=train_prev,
                        extra={**meta,
                               'threshold_criterion': args.threshold_criterion,
                               'n_mc_samples': args.n_samples})
                    all_test_results.append(pd.DataFrame([row_cv]).reindex(columns=FINAL_COLS))

                pred_df = nb_data_df[id_cols].reset_index(drop=True).copy()
                pred_df['model']=label
                pred_df['feat_type']='MFP'
                pred_df['strategy']=samp
                pred_df['model_spec']=kernel
                pred_df['modeling_type']='GP'
                pred_df['set']='external'
                pred_df['ADdist'] = test_dist
                test_preds = pred_df.join(pd.DataFrame(external_pred))
                # Labels at the CV threshold alongside the 0.5 labels, so a
                # per-compound file supports either operating point without
                # re-scoring the model.
                test_preds['threshold_cv'] = t_cv if t_cv is not None else np.nan
                if t_cv is not None:
                    yp, pt = labels_at(test_preds['true_label'],
                                       test_preds['pred_prob_class1'], t_cv)
                    test_preds['prediction_cv'] = yp
                    test_preds['prediction_type_cv'] = pt
                all_test_preds.append(test_preds)

                test_preds.to_csv(os.path.join(results_path, f"{holdout_root_name}_GP_{kernel}_prod_external_preds.csv"), index=False)

    all_test_results = pd.concat(all_test_results, ignore_index=True).reindex(columns=FINAL_COLS)
    all_test_results.to_csv(os.path.join(results_path, "all_GP_prod_external_results.csv"), index=False)
    all_test_preds = pd.concat(all_test_preds, ignore_index=True)
    all_test_preds.to_csv(os.path.join(results_path, "all_GP_prod_external_preds.csv"), index=False)

    # Composition check: n must be identical across every configuration for a
    # given NEK, since they all score the same external compounds.
    comp = (all_test_preds.drop_duplicates(['NEK', 'strategy', 'model_spec', 'compound_id'])
            .groupby(['NEK', 'strategy', 'model_spec'])
            .agg(n=('active', 'size'), n_actives=('active', 'sum')))
    comp['prevalence'] = comp['n_actives'] / comp['n']
    print("\n=== external composition (n must be constant within a NEK) ===")
    print(comp.round(3).to_string())
    per_nek_n = comp.reset_index().groupby('NEK')['n'].nunique()
    if (per_nek_n > 1).any():
        print("\nWARNING: external n varies by configuration within a NEK:",
              list(per_nek_n[per_nek_n > 1].index))
    print("\nCross-check these counts against Table 1. NEK2 and NEK9 reuse the "
          "same external compounds for binding and inhibition, so a mean across "
          "six datasets double-counts two label sets.")

    if missing_thresholds:
        print(f"\nWARNING: {len(missing_thresholds)} configurations had no CV "
              f"threshold and were written at 0.5 only:")
        for note in missing_thresholds[:10]:
            print(f"  {note}")

    print("\n=== external performance: 0.5 vs CV threshold ===")
    print("(ROC_AUC and average_precision are threshold-free, so they are "
          "identical across the two rows for one model by construction)")
    print(all_test_results
          .groupby(['strategy', 'model_spec', 'threshold_source'])
          [['threshold', 'recall', 'specificity', 'precision_defined',
            'enrichment_over_base', 'MCC', 'balanced_accuracy',
            'ROC_AUC', 'average_precision']].mean().round(3).to_string())

    end_time = time()
    elapsed_time = end_time - start_time
    print(f"Total execution time: {elapsed_time:.2f} seconds")
