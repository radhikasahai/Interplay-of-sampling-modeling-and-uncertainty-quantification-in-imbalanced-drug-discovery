from create_datasets import get_arrays
from GP_functions import *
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
from distance_distributions import calc_AD_kmean_dist_new, ad_dist_metric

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
    parser.add_argument("--feats", nargs="+", default=["MFP"],
                        help="featurisations to score, e.g. --feats MFP MOE. A NEK without an "
                             "external file for a featurisation is skipped (prep_external.py "
                             "builds MOE external files for the binding NEKs only).")
    parser.add_argument("--neks", nargs="+", default=None,
                        help="override the datasets to run, e.g. --neks NEK2_inhibition NEK9_inhibition")
    args = parser.parse_args()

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

            tensor_dict = make_torch_tens_float(df=nb_data_df, subsets=['external'], nonfeat_cols=id_cols)
            testX, testy = tensor_dict['external']
            feat_names = tensor_dict['feature_names']

            array_dict = get_arrays(df=holdout_train_df, subsets=['train'], nonfeat_cols=id_cols)
            trainX_np, _ = array_dict['train']
            array_dict = get_arrays(df=nb_data_df, subsets=['external'], nonfeat_cols=id_cols)
            testX_np, _ = array_dict['external']
            test_dist,_,_ = calc_AD_kmean_dist_new(trainX_np, testX_np, k=7, dist_metric=ad_dist_metric(feat))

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
                all_test_results.append(test_results.reindex(columns=final_cols))

                pred_df = nb_data_df[id_cols].reset_index(drop=True).copy()
                pred_df['model'] = label
                pred_df['feat_type'] = feat
                pred_df['strategy'] = samp
                pred_df['model_spec'] = kernel
                pred_df['modeling_type'] = 'GP'
                pred_df['set'] = 'external'
                pred_df['ADdist'] = test_dist
                test_preds = pred_df.join(pd.DataFrame(external_pred))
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

    end_time = time()
    elapsed_time = end_time - start_time
    print(f"Total execution time: {elapsed_time:.2f} seconds")
