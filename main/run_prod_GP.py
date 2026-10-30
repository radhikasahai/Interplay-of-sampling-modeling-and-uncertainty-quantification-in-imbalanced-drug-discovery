from GP_functions import make_torch_tens_float, gp_models, DEFAULT_N_SAMPLES, parse_lengthscale_init
from model_utils import METRIC_COLS
from threshold_utils import (CRITERIA_INPUTS, THRESHOLD_RESULT_COLS,
                             add_cv_label_columns, annotate_default_row,
                             cv_threshold_row, load_threshold_table,
                             lookup_cv_threshold, normalize_criterion,
                             print_threshold_comparison,
                             report_missing_thresholds)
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
from distance_distributions import calc_AD_kmean_dist_new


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
    parser.add_argument("--thresholds", default=None,
                        help="path to GP_kfold_thresholds.csv. Defaults to the one "
                             "in results_path. Without it only the fixed-0.5 rows "
                             "are written.")
    parser.add_argument("--threshold-criterion", default="balanced_accuracy", choices=list(CRITERIA_INPUTS),
                        help="which CV criterion's threshold to apply alongside 0.5")
    parser.add_argument("--neks", nargs="+", default=None,
                        help="override the datasets to run, e.g. --neks NEK2_inhibition NEK9_inhibition")
    args = parser.parse_args()
    args.threshold_criterion = normalize_criterion(args.threshold_criterion)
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
    final_cols += [c for c in THRESHOLD_RESULT_COLS if c not in final_cols]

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


    # Thresholds selected on the k-fold out-of-fold predictions. Each model is
    # scored twice: at the default 0.5 cutoff and at its own CV-selected
    # operating point. The two rows differ only in the threshold, so every
    # threshold-free metric is identical between them by construction.
    #
    # The CV models were fit on four fifths of this training partition while
    # these models use all of it, so transferring the threshold assumes
    # comparable score distributions between the two fits. Worth one sentence
    # in the Methods, and more load-bearing for UNDER, where the CV fits see
    # four fifths of an already small active set.
    thr_table = load_threshold_table(
        args.thresholds or os.path.join(results_path, "GP_kfold_thresholds.csv"),
        "run_GP_kfold.py")
    missing_thresholds = []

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
                    # Prevalence of the training set as this model saw it:
                    # natural rate for ORIG, 0.5 after UNDER or SMOTE. Needed to
                    # express a threshold as a cost ratio on the deployment prior.
                    train_prev = float(trainy.detach().cpu().numpy().mean())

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
                    train_dist,_,_ = calc_AD_kmean_dist_new(trainX_np, trainX_np, k=7, exclude_self=True)
                    test_dist, _,_ = calc_AD_kmean_dist_new(trainX_np, testX_np, k=7)
                
                    train_results = pd.DataFrame(train_metrics, index=[0])
                    train_results['model'] = f'{root_name}_{kernel}'
                    train_results['NEK'] = nek
                    train_results['feat_type'] = feat
                    train_results['strategy'] = samp
                    train_results['model_spec'] = kernel
                    train_results['modeling_type'] = 'GP'
                    train_results['set'] = 'train'
                    annotate_default_row(train_results, train_prev)
                    all_train_results.append(train_results.reindex(columns=final_cols))

                    test_results = pd.DataFrame(test_metrics, index=[0])
                    test_results['NEK'] = nek
                    test_results['model'] = f'{root_name}_{kernel}'
                    test_results['feat_type'] = feat
                    test_results['strategy'] = samp
                    test_results['model_spec'] = kernel
                    test_results['modeling_type'] = 'GP'
                    test_results['set'] = 'holdout'
                    annotate_default_row(test_results, train_prev)
                    all_test_results.append(test_results.reindex(columns=final_cols))

                    t_cv = lookup_cv_threshold(
                        thr_table, args.threshold_criterion, missing_thresholds,
                        NEK=nek, modeling_type='GP', feat_type=feat,
                        strategy=samp, model_spec=kernel)
                    if t_cv is not None:
                        # The same configuration at its CV-selected threshold.
                        for results, preds_d, bucket, set_name in (
                                (train_results, train_preds, all_train_results, 'train'),
                                (test_results, test_preds, all_test_results, 'holdout')):
                            meta = {k: results[k].iloc[0] for k in ID_RESULT_COLS}
                            meta['n_mc_samples'] = args.n_samples
                            bucket.append(cv_threshold_row(
                                preds_d['true_label'], preds_d['pred_prob_class1'],
                                t_cv, args.threshold_criterion, train_prev, meta
                            ).reindex(columns=final_cols))

                    train_df=data_df[data_df['subset']=='train'].reset_index(drop=True)[id_cols]
                    train_df['model']=f'{root_name}_{kernel}'
                    train_df['feat_type']=feat
                    train_df['strategy']=samp
                    train_df['model_spec']=kernel
                    train_df['modeling_type']='GP'
                    train_df['set']='train'
                    train_df['ADdist'] = train_dist
                    train_preds=train_df.join(pd.DataFrame(train_preds))
                    add_cv_label_columns(train_preds, t_cv)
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
                    add_cv_label_columns(test_preds, t_cv)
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

    report_missing_thresholds(missing_thresholds)
    print_threshold_comparison(all_test_results, ['feat_type', 'strategy', 'model_spec'],
                               'holdout performance')

    end_time = time()
    elapsed_time = end_time - start_time
    print(f"Total execution time: {elapsed_time:.2f} seconds")
