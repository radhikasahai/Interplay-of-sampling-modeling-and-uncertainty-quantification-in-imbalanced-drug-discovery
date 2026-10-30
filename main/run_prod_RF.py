from create_datasets import get_arrays
from RF_functions import rf_models, feature_columns
from model_utils import METRIC_COLS
from threshold_utils import (CRITERIA_INPUTS, THRESHOLD_RESULT_COLS,
                             add_cv_label_columns, annotate_default_row,
                             cv_threshold_row, load_threshold_table,
                             lookup_cv_threshold, normalize_criterion,
                             print_threshold_comparison,
                             report_missing_thresholds)
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.ensemble import RandomForestClassifier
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



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--feats", nargs="+", default=None,
                        help="override the featurisations, e.g. --feats MFP. The "
                             "paper narrows to MFP after cross-validation, so the "
                             "production grid is deliberately smaller than the "
                             "k-fold grid.")
    parser.add_argument("--n-estimators", type=int, default=100,
                        help="trees per forest (default 100, sklearn's default; pass 500 for finer-grained "
                             "probabilities). Keep identical to run_RF_kfold.py.")
    parser.add_argument("--thresholds", default=None,
                        help="path to RF_kfold_thresholds.csv. Defaults to the one "
                             "in results_path. Without it only the fixed-0.5 rows "
                             "are written.")
    parser.add_argument("--threshold-criterion", default="balanced_accuracy", choices=list(CRITERIA_INPUTS),
                        help="which CV criterion's threshold to apply alongside 0.5")
    parser.add_argument("--neks", nargs="+", default=None,
                        help="override the datasets to run, e.g. --neks NEK2_inhibition NEK9_inhibition")
    args = parser.parse_args()
    args.threshold_criterion = normalize_criterion(args.threshold_criterion)

    start_time = time()
    repo_root = Path(__file__).resolve().parents[1]
    datasets_root = repo_root / "datasets"

    id_cols = ['NEK', 'compound_id', 'base_rdkit_smiles', 'subset', 'active']

    # Column list built from groups rather than hand-listed, so a metric added
    # to calculate_binary_classification_metrics is not silently dropped on the
    # way out.
    ID_RESULT_COLS = ['NEK', 'model', 'strategy', 'feat_type', 'model_spec',
                      'modeling_type', 'set']
    RF_EXTRA_COLS = ['threshold', 'n_estimators', 'n_prob_fragile', 'frac_prob_fragile',
                     'n_distinct_scores', 'n_tied_at_threshold']
    final_cols = ID_RESULT_COLS + METRIC_COLS + RF_EXTRA_COLS
    final_cols += [c for c in THRESHOLD_RESULT_COLS if c not in final_cols]

    random_state = 42

    # Number of trees. The sklearn default of 100 gives probabilities in steps
    # of 0.01, which creates exact ties at the decision boundary and coarsens
    # the per-tree UQ dispersion. Keep identical to run_RF_kfold.py.
    N_ESTIMATORS = args.n_estimators

    if args.test:
        pickled_model_path = str(repo_root / "models_test")
        results_path = str(repo_root / "results_test")
        neks = ['NEK2_binding']
        feats = ['MFP']
        samps = ['SMOTE']
    else:
        pickled_model_path = str(repo_root / "models")
        results_path = str(repo_root / "results")
        neks = [
            'NEK2_binding', 'NEK2_inhibition', 'NEK3_binding',
            'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition'
        ]
        feats = ['MOE', 'MFP']
        samps = ['ORIG', 'UNDER', 'SMOTE']

    if args.feats:
        feats = args.feats

    if args.neks:
        neks = args.neks

    if not os.path.exists(pickled_model_path):
        os.makedirs(pickled_model_path)

    if not os.path.exists(results_path):
        os.makedirs(results_path)

    def make_rf_dicts():
        """Fresh, unfitted estimators per dataset.

        Rebuilt each time because `model.fit` mutates in place: holding one
        dict of estimators across the whole loop means every iteration refits
        the same objects, and anything that reads them between fits sees the
        previous dataset's model.
        """
        orig = {
            'RF': RandomForestClassifier(
                bootstrap=True, random_state=random_state, n_estimators=N_ESTIMATORS),
            'RF_W': RandomForestClassifier(
                bootstrap=True, class_weight='balanced', random_state=random_state,
                n_estimators=N_ESTIMATORS),
            'BRF': BalancedRandomForestClassifier(
                bootstrap=False, replacement=True, sampling_strategy='all',
                random_state=random_state, n_estimators=N_ESTIMATORS),
            'BRF_W': BalancedRandomForestClassifier(
                bootstrap=False, replacement=True, class_weight='balanced',
                sampling_strategy='all', random_state=random_state,
                n_estimators=N_ESTIMATORS),
        }
        smote_under = {
            'RF': RandomForestClassifier(
                bootstrap=True, random_state=random_state, n_estimators=N_ESTIMATORS),
        }
        return orig, smote_under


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
        args.thresholds or os.path.join(results_path, "RF_kfold_thresholds.csv"),
        "run_RF_kfold.py")
    if thr_table is not None and 'n_estimators' in thr_table.columns:
        kf_trees = sorted(thr_table['n_estimators'].dropna().unique())
        if kf_trees and [int(t) for t in kf_trees] != [N_ESTIMATORS]:
            print(f"WARNING: thresholds were selected with n_estimators="
                  f"{kf_trees} but these models use {N_ESTIMATORS}. Score "
                  f"granularity is 1/n_estimators, so the thresholds do not "
                  f"transfer cleanly. Re-run one of the two to match.")
    missing_thresholds = []

    all_test_results = []
    all_train_results = []
    all_test_preds = []
    all_train_preds = []
    count = 0

    for nek in neks:
        for feat in feats:
            for samp in samps:
                root_name = f'{nek}_{feat}_{samp}'
                samp_dir = 'ORIG' if samp == 'ORIG' else samp
                data_path = datasets_root / samp_dir / f"{root_name}.csv"
                data_df = pd.read_csv(data_path)
                cols_to_drop = [c for c in ['pct_binding', 'pct_inhibition'] if c in data_df.columns]
                data_df = data_df.drop(columns=cols_to_drop)

                rf_type_dict_orig, rf_type_dict_smote_under = make_rf_dicts()
                if samp == 'ORIG':
                    rf_type_dict = rf_type_dict_orig
                elif samp in {'UNDER', 'SMOTE'}:
                    rf_type_dict = rf_type_dict_smote_under
                else:
                    raise ValueError(f"Unsupported sampling strategy: {samp}")

                # Leakage and width guard: raises if pct_binding/pct_inhibition,
                # active, fold or subset would be used as a feature, or if any
                # surviving column is non-numeric.
                feat_names = feature_columns(data_df, id_cols)

                array_dict = get_arrays(df=data_df, subsets=['train', 'test'], nonfeat_cols=id_cols)
                trainX, train_y = array_dict['train']
                testX, test_y = array_dict['test']
                # Prevalence of the training set as these models saw it: natural
                # rate for ORIG, 0.5 after UNDER or SMOTE. Needed to express a
                # threshold as a cost ratio on the deployment prior.
                train_prev = float(np.mean(train_y))
                if testX.shape[1] != len(feat_names):
                    raise AssertionError(
                        f"{root_name}: get_arrays produced {testX.shape[1]} features, "
                        f"feature_columns says {len(feat_names)}. Check nonfeat_cols "
                        f"handling in create_datasets.get_arrays.")

                train_dist,_,_ = calc_AD_kmean_dist_new(trainX, trainX, k=7, exclude_self=True)
                test_dist,_,_ = calc_AD_kmean_dist_new(trainX, testX, k=7)

                for rf_name, rf_model in rf_type_dict.items():
                    count += 1
                    
                    print(f'{count}. {nek} {feat} {samp} {rf_name}')
                    print(data_df['subset'].value_counts())

                    rf_model, train_metrics, test_metrics, train_preds, test_preds = rf_models(rf_model, trainX, train_y, testX, test_y, printout=False, threshold=0.5)

                    with open(os.path.join(pickled_model_path, f"{root_name}_{rf_name}.pkl"), 'wb') as f:
                        pickle.dump(rf_model, f)
                    with open(os.path.join(pickled_model_path, f"{root_name}_{rf_name}_features.json"), 'w') as f:
                        json.dump({
                            "n_features": len(feat_names),
                            "feature_names": feat_names,
                            "nonfeat_cols": id_cols,
                            "nek": nek, "feat_type": feat, "strategy": samp,
                            "model_spec": rf_name, "n_estimators": int(len(rf_model.estimators_)),
                            "n_train": int(trainX.shape[0]), "n_test": int(testX.shape[0]),
                        }, f, indent=2)

                    train_results = pd.DataFrame(train_metrics, index=[0])
                    train_results['model'] = f'{root_name}_{rf_name}'
                    train_results['NEK'] = nek
                    train_results['feat_type'] = feat
                    train_results['strategy'] = samp
                    train_results['model_spec'] = rf_name
                    train_results['modeling_type'] = 'RF'
                    train_results['set'] = 'train'
                    annotate_default_row(train_results, train_prev)
                    all_train_results.append(train_results.reindex(columns=final_cols))

                    test_results = pd.DataFrame(test_metrics, index=[0])
                    test_results['model'] = f'{root_name}_{rf_name}'
                    test_results['NEK'] = nek
                    test_results['feat_type'] = feat
                    test_results['strategy'] = samp
                    test_results['model_spec'] = rf_name
                    test_results['modeling_type'] = 'RF'
                    test_results['set'] = 'holdout'
                    annotate_default_row(test_results, train_prev)
                    all_test_results.append(test_results.reindex(columns=final_cols))

                    t_cv = lookup_cv_threshold(
                        thr_table, args.threshold_criterion, missing_thresholds,
                        NEK=nek, modeling_type='RF', feat_type=feat,
                        strategy=samp, model_spec=rf_name)
                    if t_cv is not None:
                        # The same configuration at its CV-selected threshold.
                        for results, preds_d, bucket in (
                                (train_results, train_preds, all_train_results),
                                (test_results, test_preds, all_test_results)):
                            meta = {k: results[k].iloc[0] for k in ID_RESULT_COLS}
                            meta['n_estimators'] = N_ESTIMATORS
                            bucket.append(cv_threshold_row(
                                preds_d['true_label'], preds_d['pred_prob_class1'],
                                t_cv, args.threshold_criterion, train_prev, meta
                            ).reindex(columns=final_cols))

                    train_df=data_df[data_df['subset']=='train'].reset_index(drop=True)[id_cols]
                    train_df['model']=f'{root_name}_{rf_name}'
                    train_df['feat_type']=feat
                    train_df['strategy']=samp
                    train_df['model_spec']=rf_name
                    train_df['modeling_type']='RF'
                    train_df['set']='train'
                    train_df['ADdist'] = train_dist
                    train_preds=train_df.join(pd.DataFrame(train_preds))
                    add_cv_label_columns(train_preds, t_cv)
                    all_train_preds.append(train_preds)
                    
                    test_df=data_df[data_df['subset']=='test'].reset_index(drop=True)[id_cols]
                    test_df['model']=f'{root_name}_{rf_name}'
                    test_df['feat_type']=feat
                    test_df['strategy']=samp
                    test_df['model_spec']=rf_name
                    test_df['modeling_type']='RF'
                    test_df['set']='holdout'
                    test_df['ADdist'] = test_dist
                    test_preds=test_df.join(pd.DataFrame(test_preds))
                    add_cv_label_columns(test_preds, t_cv)
                    all_test_preds.append(test_preds)

                    train_preds.to_csv(os.path.join(results_path, f"{root_name}_{rf_name}_prod_train_preds.csv"),index=False,)
                    test_preds.to_csv(os.path.join(results_path, f"{root_name}_{rf_name}_prod_holdout_preds.csv"),index=False,)

    all_test_results = pd.concat(all_test_results, ignore_index=True).reindex(columns=final_cols)
    all_train_results = pd.concat(all_train_results, ignore_index=True).reindex(columns=final_cols)
    all_test_preds = pd.concat(all_test_preds, ignore_index=True)
    all_train_preds = pd.concat(all_train_preds, ignore_index=True)
    all_test_results.to_csv(os.path.join(results_path, "all_RF_prod_holdout_results.csv"), index=False)
    all_train_results.to_csv(os.path.join(results_path, "all_RF_prod_train_results.csv"), index=False)
    all_test_preds.to_csv(os.path.join(results_path, "all_RF_prod_holdout_preds.csv"), index=False)
    all_train_preds.to_csv(os.path.join(results_path, "all_RF_prod_train_preds.csv"), index=False)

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