from create_datasets import get_arrays
from GP_functions import *
from threshold_utils import (CRITERIA_INPUTS, THRESHOLD_RESULT_COLS,
                             add_cv_label_columns, annotate_default_row,
                             cv_threshold_row, load_threshold_table,
                             lookup_cv_threshold, normalize_criterion,
                             print_threshold_comparison,
                             report_missing_thresholds)
from pathlib import Path
import argparse
import itertools
import json
import os
import pickle
import pandas as pd
from time import time

import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "plots"))
from distance_distributions import calc_AD_kmean_dist_new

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


def load_and_predict(model_path, likelihood_path, testX, testy, kernel='GP_M', n_samples=DEFAULT_N_SAMPLES, mc_seed=None):
    """
    Get pickled model+likelihood and run predictions new datasets

    @args:
        model_path (str): path topickled model file
        likelihood_path (str): Path to the pickled likelihood file.
        testX (torch.Tensor), testy (torch.Tensor)
        kernel (str): Kernel label GP_M or GP_RBF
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
    parser.add_argument("--kernels", "--kernel", dest="kernels", nargs="+", default=["GP_M"],
                        help="GP kernel(s) to evaluate externally, e.g. --kernel GP_RBF or "
                             "--kernels GP_RBF GP_M. Default GP_M only, matching the "
                             "manuscript's external column.")
    parser.add_argument("--skip-manifest-check", action="store_true")
    parser.add_argument("--thresholds", default=None,
                        help="path to GP_kfold_thresholds.csv. Defaults to the one "
                             "in results_path. Without it only the fixed-0.5 rows "
                             "are written.")
    parser.add_argument("--threshold-criterion", default="balanced_accuracy", choices=list(CRITERIA_INPUTS),
                        help="which CV criterion's threshold to apply alongside 0.5")
    parser.add_argument("--feats", nargs="+", default=["MFP"],
                        help="featurisations to score, e.g. --feats MFP MOE. A NEK without an "
                             "external file for a featurisation is skipped (prep_external.py "
                             "builds MOE external files for the binding NEKs only).")
    parser.add_argument("--neks", nargs="+", default=None,
                        help="override the datasets to run, e.g. --neks NEK2_inhibition NEK9_inhibition")
    args = parser.parse_args()
    args.threshold_criterion = normalize_criterion(args.threshold_criterion)

    start_time = time()
    repo_root = Path(__file__).resolve().parents[1]
    datasets_root = repo_root / "datasets"

    id_cols = ['NEK', 'compound_id', 'base_rdkit_smiles', 'subset','active']
    # Column list built from groups rather than hand-listed, so a metric added
    # to calculate_binary_classification_metrics is not silently dropped on the
    # way out.
    ID_RESULT_COLS = ['NEK', 'model', 'strategy', 'feat_type', 'model_spec',
                      'modeling_type', 'set']
    GP_EXTRA_COLS = ['threshold', 'n_mc_samples', 'n_prob_fragile', 'frac_prob_fragile']
    final_cols = ID_RESULT_COLS + METRIC_COLS + GP_EXTRA_COLS
    final_cols += [c for c in THRESHOLD_RESULT_COLS if c not in final_cols]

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
        # kernel_type = ['GP_RBF', 'GP_M']

    if args.neks:
        neks = args.neks

    if not os.path.exists(pickled_model_path):
        os.makedirs(pickled_model_path)

    if not os.path.exists(results_path):
        os.makedirs(results_path)

    # Thresholds selected on the k-fold out-of-fold predictions of the
    # matching configuration. This is the one evaluation where the threshold is
    # genuinely out of sample twice over: it was chosen on CV folds of the
    # training partition, and it is applied to compounds that are neither in
    # the training data nor drawn from the same assay modality.
    thr_table = load_threshold_table(
        args.thresholds or os.path.join(results_path, "GP_kfold_thresholds.csv"),
        "run_GP_kfold.py")
    missing_thresholds = []

    all_test_results = []
    all_test_preds = []
    count = 0

    for nek, feat in itertools.product(neks, args.feats):
        for samp in samps:
            holdout_root_name = f'{nek}_{feat}_{samp}'
            ext_path = os.path.join(datasets_root, '0_external', f'{nek}_{feat}_external.csv')
            if not os.path.exists(ext_path):
                print(f'skip {nek} {feat}: no external file {ext_path}')
                continue
            holdout_train_df = pd.read_csv(datasets_root / samp / f'{holdout_root_name}.csv')
            # Drop the label columns, or they enter the ADdist feature space.
            holdout_train_df = holdout_train_df.drop(columns=[
                c for c in ['pct_binding', 'pct_inhibition'] if c in holdout_train_df.columns])
            root_name = f'{nek}_{feat}_external'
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
                print(f'{count}. {nek} {feat} {samp} {kernel}')

                verify_features(f'{pickled_model_path}/{label}_features.json',
                                feat_names, label, args.skip_manifest_check)
                external_metrics, external_pred = load_and_predict(
                    f'{pickled_model_path}/{label}.pkl',
                    f'{pickled_model_path}/{label}_likelihood.pkl', testX, testy, kernel=kernel,
                    n_samples=args.n_samples, mc_seed=random_state)

                test_results = pd.DataFrame(external_metrics, index=[0])
                test_results['NEK'] = nek
                test_results['model'] = label
                test_results['feat_type'] = feat
                test_results['strategy'] = samp
                test_results['model_spec'] = kernel
                test_results['modeling_type'] = 'GP'
                test_results['set'] = 'external'
                annotate_default_row(test_results, train_prev)
                all_test_results.append(test_results.reindex(columns=final_cols))

                t_cv = lookup_cv_threshold(
                    thr_table, args.threshold_criterion, missing_thresholds,
                    NEK=nek, modeling_type='GP', feat_type=feat,
                    strategy=samp, model_spec=kernel)
                if t_cv is not None:
                    meta = {k: test_results[k].iloc[0] for k in ID_RESULT_COLS}
                    meta['n_mc_samples'] = args.n_samples
                    all_test_results.append(cv_threshold_row(
                        external_pred['true_label'], external_pred['pred_prob_class1'],
                        t_cv, args.threshold_criterion, train_prev, meta
                    ).reindex(columns=final_cols))

                pred_df = nb_data_df[id_cols].reset_index(drop=True).copy()
                pred_df['model'] = label
                pred_df['feat_type'] = feat
                pred_df['strategy'] = samp
                pred_df['model_spec'] = kernel
                pred_df['modeling_type'] = 'GP'
                pred_df['set'] = 'external'
                pred_df['ADdist'] = test_dist
                test_preds = pred_df.join(pd.DataFrame(external_pred))
                add_cv_label_columns(test_preds, t_cv)
                all_test_preds.append(test_preds)

                test_preds.to_csv(os.path.join(results_path, f"{holdout_root_name}_{kernel}_prod_external_preds.csv"), index=False)

    all_test_results = pd.concat(all_test_results, ignore_index=True).reindex(columns=final_cols)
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

    report_missing_thresholds(missing_thresholds)
    print_threshold_comparison(all_test_results, ['strategy', 'model_spec'],
                               'external performance')

    end_time = time()
    elapsed_time = end_time - start_time
    print(f"Total execution time: {elapsed_time:.2f} seconds")
