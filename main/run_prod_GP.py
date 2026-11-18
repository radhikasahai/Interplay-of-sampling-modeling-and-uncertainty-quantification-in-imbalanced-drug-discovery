from GP_functions import make_torch_tens_float, gp_models, DEFAULT_N_SAMPLES, parse_lengthscale_init
from model_utils import METRIC_COLS
from create_datasets import get_arrays
from pathlib import Path
import argparse
import json
import os
import pickle
import pandas as pd
from time import time

import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "plots"))
from distance_distributions import calc_AD_kmean_dist_new, ad_dist_metric


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES,
                        help="MC draws for the class probabilities. Keep identical to run_GP_kfold.py.")
    parser.add_argument("--lengthscale-init", default=None,
                        help="starting kernel lengthscale: 'median' (median pairwise training distance) or a "
                             "number. Default keeps GPyTorch's start (0.693), which can leave the RBF kernel stuck "
                             "on small resampled training sets. Results are written to the usual files, so combine "
                             "with --feats / --kernels and keep the default run's outputs elsewhere.")
    parser.add_argument("--feats", nargs="+", default=None,
                        help="override the featurisations, e.g. --feats MFP. The "
                             "paper narrows to MFP after cross-validation, so the "
                             "production grid is deliberately smaller than the "
                             "k-fold grid.")
    parser.add_argument("--kernels", nargs="+", default=None,
                        help="override the GP kernels, e.g. --kernels GP_M. The "
                             "paper retains the Matern kernel only for the final "
                             "models used in the UQ analysis.")
    parser.add_argument("--neks", nargs="+", default=None,
                        help="override the datasets to run, e.g. --neks NEK2_inhibition NEK9_inhibition")
    args = parser.parse_args()
    lengthscale_init = parse_lengthscale_init(args.lengthscale_init)

    start_time = time()
    repo_root = Path(__file__).resolve().parents[1]
    datasets_root = repo_root / "datasets"

    id_cols = ['NEK', 'compound_id', 'base_rdkit_smiles', 'subset', 'active']
    # Column list built from groups rather than hand-listed, so a metric added
    # to calculate_binary_classification_metrics is not silently dropped on the
    # way out.
    ID_RESULT_COLS = ['NEK', 'model', 'strategy', 'feat_type', 'model_spec',
                      'modeling_type', 'set']
    GP_EXTRA_COLS = ['threshold', 'n_mc_samples', 'n_prob_fragile', 'frac_prob_fragile',
                     'fit_loss_init', 'fit_loss_final', 'fit_loss_rel_change_last_100',
                     'fit_lengthscale_init', 'fit_lengthscale_final', 'fit_noise_final',
                     'fit_n_iterations_run']
    final_cols = ID_RESULT_COLS + METRIC_COLS + GP_EXTRA_COLS

    random_state = 42

    if args.test:
        pickled_model_path = str(repo_root / "models_test")
        results_path = str(repo_root / "results_test")
        neks = ['NEK2_binding','NEK5_binding', 'NEK2_inhibition']
        feats = ['MFP']
        samps = ['ORIG', 'UNDER', "SMOTE"]
        kernel_type = ['GP_M']
    else:
        pickled_model_path = str(repo_root / "models")
        results_path = str(repo_root / "results")
        neks = [
            'NEK2_binding', 'NEK2_inhibition', 'NEK3_binding',
            'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition'
        ]
        feats = ['MOE', 'MFP']
        samps = ['ORIG', 'UNDER', 'SMOTE']
        kernel_type = ['GP_RBF', 'GP_M']

    if args.feats:
        feats = args.feats
    if args.kernels:
        kernel_type = args.kernels

    if args.neks:
        neks = args.neks

    if not os.path.exists(pickled_model_path):
        os.makedirs(pickled_model_path)

    if not os.path.exists(results_path):
        os.makedirs(results_path)

    all_train_results = []
    all_test_results = []
    all_train_preds = []
    all_test_preds = []
    count = 0

    for nek in neks:
        for feat in feats:
            for samp in samps:
                for kernel in kernel_type:
                    count += 1
                    root_name = f'{nek}_{feat}_{samp}'

                    data_path = os.path.join(datasets_root, samp, f"{root_name}.csv")
                    data_df = pd.read_csv(data_path)
                    cols_to_drop = [c for c in ['pct_binding', 'pct_inhibition'] if c in data_df.columns]
                    data_df = data_df.drop(columns=cols_to_drop)
                    print(data_df.subset.value_counts())

                    print(f'{count}. {nek} {feat} {samp} {kernel}')
                    tensor_dict = make_torch_tens_float(df=data_df, subsets=['train', 'test'], nonfeat_cols=id_cols)
                    trainX, trainy = tensor_dict['train']
                    testX, testy = tensor_dict['test']
                    feat_names = tensor_dict['feature_names']

                    model, likelihood, train_metrics, test_metrics, train_preds, test_preds = gp_models(
                        trainX,
                        trainy,
                        testX,
                        testy,
                        kernel,
                        n_iterations=300,
                        n_samples=args.n_samples,
                        threshold=0.5,
                        printout=False,
                        random_state=random_state,
                        lengthscale_init=lengthscale_init,
                    )
                    with open(os.path.join(pickled_model_path, f"{root_name}_{kernel}.pkl"), 'wb') as f: 
                        pickle.dump(model,f)
                    with open(os.path.join(pickled_model_path, f"{root_name}_{kernel}_likelihood.pkl"), 'wb') as f: 
                        pickle.dump(likelihood,f)
                    # Feature manifest: records the exact feature list and width
                    # this model was fit on, so a later script can verify its
                    # matrix matches instead of discovering a mismatch at
                    # predict time.
                    with open(os.path.join(pickled_model_path, f"{root_name}_{kernel}_features.json"), 'w') as f:
                        json.dump({
                            "n_features": len(feat_names),
                            "feature_names": feat_names,
                            "nonfeat_cols": id_cols,
                            "nek": nek, "feat_type": feat, "strategy": samp,
                            "model_spec": kernel, "n_mc_samples": args.n_samples,
                            "n_train": int(trainX.shape[0]), "n_test": int(testX.shape[0]),
                        }, f, indent=2)

                    array_dict = get_arrays(df=data_df, subsets=['train', 'test'], nonfeat_cols=id_cols)
                    trainX_np, _ = array_dict['train']
                    testX_np, _ = array_dict['test']
                    if testX_np.shape[1] != len(feat_names):
                        raise AssertionError(
                            f"{root_name}: get_arrays produced {testX_np.shape[1]} features, "
                            f"make_torch_tens_float produced {len(feat_names)}. The ADdist "
                            f"values would describe a different feature space than the model.")
                    train_dist,_,_ = calc_AD_kmean_dist_new(trainX_np, trainX_np, k=7, dist_metric=ad_dist_metric(feat), exclude_self=True)
                    test_dist, _,_ = calc_AD_kmean_dist_new(trainX_np, testX_np, k=7, dist_metric=ad_dist_metric(feat))
                
                    train_results = pd.DataFrame(train_metrics, index=[0])
                    train_results['model'] = f'{root_name}_{kernel}'
                    train_results['NEK'] = nek
                    train_results['feat_type'] = feat
                    train_results['strategy'] = samp
                    train_results['model_spec'] = kernel
                    train_results['modeling_type'] = 'GP'
                    train_results['set'] = 'train'
                    all_train_results.append(train_results.reindex(columns=final_cols))

                    test_results = pd.DataFrame(test_metrics, index=[0])
                    test_results['NEK'] = nek
                    test_results['model'] = f'{root_name}_{kernel}'
                    test_results['feat_type'] = feat
                    test_results['strategy'] = samp
                    test_results['model_spec'] = kernel
                    test_results['modeling_type'] = 'GP'
                    test_results['set'] = 'holdout'
                    all_test_results.append(test_results.reindex(columns=final_cols))

                    train_df=data_df[data_df['subset']=='train'].reset_index(drop=True)[id_cols]
                    train_df['model']=f'{root_name}_{kernel}'
                    train_df['feat_type']=feat
                    train_df['strategy']=samp
                    train_df['model_spec']=kernel
                    train_df['modeling_type']='GP'
                    train_df['set']='train'
                    train_df['ADdist'] = train_dist
                    train_preds=train_df.join(pd.DataFrame(train_preds))
                    all_train_preds.append(train_preds)
                    
                    test_df=data_df[data_df['subset']=='test'].reset_index(drop=True)[id_cols]
                    test_df['model']=f'{root_name}_{kernel}'
                    test_df['feat_type']=feat
                    test_df['strategy']=samp
                    test_df['model_spec']=kernel
                    test_df['modeling_type']='GP'
                    test_df['set']='holdout'
                    test_df['ADdist'] = test_dist
                    test_preds=test_df.join(pd.DataFrame(test_preds))
                    all_test_preds.append(test_preds)

                    train_preds.to_csv(os.path.join(results_path, f"{root_name}_{kernel}_prod_train_preds.csv"), index=False)
                    test_preds.to_csv(os.path.join(results_path, f"{root_name}_{kernel}_prod_holdout_preds.csv"), index=False)

    all_test_results = pd.concat(all_test_results, ignore_index=True).reindex(columns=final_cols)
    all_train_results = pd.concat(all_train_results, ignore_index=True).reindex(columns=final_cols)
    all_test_preds = pd.concat(all_test_preds, ignore_index=True)
    all_train_preds = pd.concat(all_train_preds, ignore_index=True)
    all_test_results.to_csv(os.path.join(results_path, "all_GP_prod_holdout_results.csv"), index=False)
    all_train_results.to_csv(os.path.join(results_path, "all_GP_prod_train_results.csv"), index=False)
    all_test_preds.to_csv(os.path.join(results_path, "all_GP_prod_holdout_preds.csv"), index=False)
    all_train_preds.to_csv(os.path.join(results_path, "all_GP_prod_train_preds.csv"), index=False)

    # Composition check. n must be constant across configurations within a
    # (NEK, set) cell and prevalence must match the dataset's own active rate.
    # A SMOTE row showing ~50% prevalence or an inflated n means resampled rows
    # reached an evaluation set.
    comp = (all_test_preds.drop_duplicates(['NEK', 'set', 'strategy', 'model_spec', 'compound_id'])
            .groupby(['NEK', 'set', 'strategy', 'model_spec'])
            .agg(n=('active', 'size'), n_actives=('active', 'sum')))
    comp['prevalence'] = comp['n_actives'] / comp['n']
    print("\n=== holdout composition (n must be constant within a NEK) ===")
    print(comp.round(3).to_string())
    if (comp['prevalence'] > 0.25).any():
        print("\nWARNING: a holdout set shows >25% actives; check for resampled rows")

    end_time = time()
    elapsed_time = end_time - start_time
    print(f"Total execution time: {elapsed_time:.2f} seconds")
