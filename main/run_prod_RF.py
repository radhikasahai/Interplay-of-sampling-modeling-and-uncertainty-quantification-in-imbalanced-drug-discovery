from create_datasets import get_arrays
from RF_functions import rf_models, feature_columns
from threshold_utils import (CRITERIA_INPUTS, KEY_COLS, implied_cost_ratio,
                             labels_at, lookup_threshold, metrics_at,
                             normalize_criterion)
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


# Columns kept in the results CSVs. Built from groups so a metric added to
# calculate_binary_classification_metrics is not silently dropped on the way
# out by the column subset.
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
RF_EXTRA_COLS = [
    'threshold', 'threshold_source', 'threshold_criterion',
    'implied_cost_ratio', 'implied_cost_ratio_model_scale', 'train_prevalence',
    'n_estimators', 'n_distinct_scores', 'n_tied_at_threshold',
]
FINAL_COLS = ID_RESULT_COLS + METRIC_COLS + RF_EXTRA_COLS


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--feats", nargs="+", default=None,
                        help="override the featurisations, e.g. --feats MFP. The "
                             "paper narrows to MFP after cross-validation, so the "
                             "production grid is deliberately smaller than the "
                             "k-fold grid.")
    parser.add_argument("--thresholds", default=None,
                        help="path to RF_kfold_thresholds.csv. Defaults to the one "
                             "in results_path. Without it only the fixed-0.5 rows "
                             "are written.")
    parser.add_argument("--threshold-criterion", default="balanced_accuracy", choices=list(CRITERIA_INPUTS),
                        help="which CV criterion's threshold to apply alongside 0.5")
    parser.add_argument("--n-estimators", type=int, default=500,
                        help="trees per forest. MUST match run_RF_kfold.py; the "
                             "threshold table records what it was fit with and a "
                             "mismatch is reported below.")
    args = parser.parse_args()
    args.threshold_criterion = normalize_criterion(args.threshold_criterion)

    start_time = time()
    repo_root = Path(__file__).resolve().parents[1]
    datasets_root = repo_root / "datasets"

    id_cols = ['NEK', 'compound_id', 'base_rdkit_smiles', 'subset', 'active']

    random_state = 42

    # Must match N_ESTIMATORS in run_RF_kfold.py. With the sklearn default of
    # 100 the probabilities come in 0.01 steps, which creates exact ties at the
    # decision boundary and in the top-k of the ranking, and coarsens the
    # per-tree UQ dispersion.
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
            'RF_BalWeight': RandomForestClassifier(
                bootstrap=True, class_weight='balanced', random_state=random_state,
                n_estimators=N_ESTIMATORS),
            'Bstrp_Under_RF': BalancedRandomForestClassifier(
                bootstrap=False, replacement=True, sampling_strategy='all',
                random_state=random_state, n_estimators=N_ESTIMATORS),
            'Bstrp_Under_RF_BalWeight': BalancedRandomForestClassifier(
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
    # then scored twice: at the common 0.5 cutoff (what library defaults give,
    # and what the original tables reported) and at its own CV-selected
    # operating point. The two rows differ only in the threshold, so every
    # threshold-free metric is identical between them by construction.
    #
    # The CV models were fit on four fifths of this training partition while
    # these models use all of it, so transferring the threshold assumes
    # comparable score distributions between the two fits. Worth one sentence
    # in the Methods, and more load-bearing for UNDER, where the CV fits see
    # four fifths of an already small active set.
    thr_path = args.thresholds or os.path.join(results_path, "RF_kfold_thresholds.csv")
    if os.path.exists(thr_path):
        thr_table = pd.read_csv(thr_path)
        print(f"loaded {len(thr_table)} CV thresholds from {thr_path}")
        if 'n_estimators' in thr_table.columns:
            kf_trees = sorted(thr_table['n_estimators'].dropna().unique())
            if kf_trees and [int(t) for t in kf_trees] != [N_ESTIMATORS]:
                print(f"WARNING: thresholds were selected with n_estimators="
                      f"{kf_trees} but these models use {N_ESTIMATORS}. Score "
                      f"granularity is 1/n_estimators, so the thresholds do not "
                      f"transfer cleanly. Re-run one of the two to match.")
    else:
        thr_table = None
        print(f"NOTE: no threshold table at {thr_path}; writing fixed-0.5 rows only. "
              f"Run run_RF_kfold.py first to produce it.")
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

                train_dist,_,_ = calc_AD_kmean_dist_new(trainX, trainX, k=7)
                test_dist,_,_ = calc_AD_kmean_dist_new(trainX, testX, k=7)

                for rf_name, rf_model in rf_type_dict.items():
                    count += 1

                    print(f'{count}. {nek} {feat} {samp} {rf_name}')
                    print(data_df['subset'].value_counts())

                    rf_model, train_metrics, test_metrics, train_preds, test_preds = rf_models(
                        rf_model, trainX, train_y, testX, test_y,
                        printout=False, threshold=0.5, score_train=True)

                    with open(os.path.join(pickled_model_path, f"{root_name}_{rf_name}.pkl"), 'wb') as f:
                        pickle.dump(rf_model, f)
                    with open(os.path.join(pickled_model_path, f"{root_name}_{rf_name}_features.json"), 'w') as f:
                        json.dump({
                            "n_features": len(feat_names),
                            "feature_names": feat_names,
                            "nonfeat_cols": id_cols,
                            "nek": nek, "feat_type": feat, "strategy": samp,
                            "model_spec": rf_name, "n_estimators": N_ESTIMATORS,
                            "n_train": int(trainX.shape[0]), "n_test": int(testX.shape[0]),
                        }, f, indent=2)

                    meta = {
                        'NEK': nek, 'model': f'{root_name}_{rf_name}',
                        'feat_type': feat, 'strategy': samp,
                        'model_spec': rf_name, 'modeling_type': 'RF',
                    }
                    t_cv, thr_note = (None, "no threshold table")
                    if thr_table is not None:
                        t_cv, thr_note = lookup_threshold(
                            thr_table, args.threshold_criterion, key_cols=KEY_COLS,
                            NEK=nek, modeling_type='RF', feat_type=feat,
                            strategy=samp, model_spec=rf_name)
                        if t_cv is None:
                            missing_thresholds.append(thr_note)
                            print(f"   WARNING: {thr_note}; fixed-0.5 row only")

                    for set_name, metrics_05, preds_d, bucket in (
                        ('train', train_metrics, train_preds, all_train_results),
                        ('holdout', test_metrics, test_preds, all_test_results),
                    ):
                        # Row 1: the library-default operating point.
                        row05 = pd.DataFrame(metrics_05, index=[0])
                        for k, v in meta.items():
                            row05[k] = v
                        row05['set'] = set_name
                        row05['threshold_source'] = 'fixed_0.5'
                        row05['threshold_criterion'] = ''
                        # A 0.5 cutoff on this model's own scale asserts a
                        # missed active and a wasted test cost the same. Set
                        # explicitly because this row comes from the model
                        # function, not from metrics_at. The deployment-scale
                        # value differs for a resampled model.
                        row05['implied_cost_ratio_model_scale'] = implied_cost_ratio(0.5)
                        row05['train_prevalence'] = train_prev
                        row05['implied_cost_ratio'] = implied_cost_ratio(
                            0.5, train_prevalence=train_prev,
                            deployment_prevalence=row05['prevalence'].iloc[0])
                        bucket.append(row05.reindex(columns=FINAL_COLS))

                        # Row 2: the CV-selected operating point, recomputed
                        # from the saved probabilities so it uses the same
                        # scoring path as every other threshold in the study.
                        if t_cv is not None:
                            row_cv = metrics_at(
                                preds_d['true_label'], preds_d['pred_prob_class1'],
                                t_cv, f'cv_{args.threshold_criterion}',
                                train_prevalence=train_prev,
                                extra={**meta, 'set': set_name,
                                       'threshold_criterion': args.threshold_criterion,
                                       'n_estimators': N_ESTIMATORS})
                            bucket.append(pd.DataFrame([row_cv]).reindex(columns=FINAL_COLS))

                    train_df=data_df[data_df['subset']=='train'].reset_index(drop=True)[id_cols]
                    train_df['model']=f'{root_name}_{rf_name}'
                    train_df['feat_type']=feat
                    train_df['strategy']=samp
                    train_df['model_spec']=rf_name
                    train_df['modeling_type']='RF'
                    train_df['set']='train'
                    train_df['ADdist'] = train_dist
                    train_preds=train_df.join(pd.DataFrame(train_preds))
                    # Labels at the CV threshold alongside the 0.5 labels, so a
                    # per-compound file supports either operating point without
                    # re-scoring the model.
                    train_preds['threshold_cv'] = t_cv if t_cv is not None else np.nan
                    if t_cv is not None:
                        yp, pt = labels_at(train_preds['true_label'],
                                           train_preds['pred_prob_class1'], t_cv)
                        train_preds['prediction_cv'] = yp
                        train_preds['prediction_type_cv'] = pt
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
                    test_preds['threshold_cv'] = t_cv if t_cv is not None else np.nan
                    if t_cv is not None:
                        yp, pt = labels_at(test_preds['true_label'],
                                           test_preds['pred_prob_class1'], t_cv)
                        test_preds['prediction_cv'] = yp
                        test_preds['prediction_type_cv'] = pt
                    all_test_preds.append(test_preds)

                    train_preds.to_csv(os.path.join(results_path, f"{root_name}_{rf_name}_prod_train_preds.csv"),index=False,)
                    test_preds.to_csv(os.path.join(results_path, f"{root_name}_{rf_name}_prod_holdout_preds.csv"),index=False,)

    all_test_results = pd.concat(all_test_results, ignore_index=True).reindex(columns=FINAL_COLS)
    all_train_results = pd.concat(all_train_results, ignore_index=True).reindex(columns=FINAL_COLS)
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

    if missing_thresholds:
        print(f"\nWARNING: {len(missing_thresholds)} configurations had no CV "
              f"threshold and were written at 0.5 only:")
        for note in missing_thresholds[:10]:
            print(f"  {note}")

    print("\n=== holdout performance: 0.5 vs CV threshold ===")
    print("(ROC_AUC and average_precision are threshold-free, so they are "
          "identical across the two rows for one model by construction)")
    print(all_test_results
          .groupby(['feat_type', 'strategy', 'model_spec', 'threshold_source'])
          [['threshold', 'recall', 'specificity', 'precision_defined',
            'enrichment_over_base', 'MCC', 'balanced_accuracy',
            'ROC_AUC', 'average_precision']].mean().round(3).to_string())

    end_time = time()
    elapsed_time = end_time - start_time
    print(f"Total execution time: {elapsed_time:.2f} seconds")
