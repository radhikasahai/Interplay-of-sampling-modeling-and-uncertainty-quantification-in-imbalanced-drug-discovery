from create_datasets import create_kfolds, over_sampling, under_sampling, get_arrays, load_unscaled_moe, scale_fold
from RF_functions import *
from threshold_utils import (THRESHOLD_RESULT_COLS, add_threshold_cli_args,
                             annotate_default_row, run_threshold_analysis)
from pathlib import Path
import argparse
import json
import os
import pickle
import pandas as pd
from time import time

# create kfold datasets (use 80% train and sample from 4 folds
# at a time and leave 1 for validation)
# train Rf models for validation
##
# repeat for kfold calling 80% train adn loop through folds
#
# Differences from the previous version:
#   - tree-dispersion uncertainty is always computed (no compute_uq switch);
#     score_train=False keeps that cheap, since scoring the SMOTE-inflated
#     training set was the expensive part and its metrics were discarded
#   - model pickles carry the iteration index, so the repeats no longer
#     overwrite each other, plus a JSON manifest of the exact feature columns
#   - the validation fold is asserted to be untouched by resampling
if __name__ =="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--no-individual-preds", action="store_true",
                        help="skip the per-fold prediction CSVs and keep only the concatenated file")
    parser.add_argument("--iterations", nargs="+", type=int, default=None,
                        help="subset of repeat indices to run, e.g. --iterations 0 1 2")
    parser.add_argument("--vary-resampler-seed", action="store_true",
                        help="seed over/under sampling per repeat instead of fixing it at 42. "
                             "Off by default, reproducing prior behaviour: the fold split varies "
                             "across repeats while the resampler seed does not, so the repeats "
                             "measure split sensitivity and NOT undersampling realization "
                             "variance. Turn on to measure the latter.")
    parser.add_argument("--feats", nargs="+", default=None,
                        help="override the featurisations to run, e.g. --feats MFP")
    parser.add_argument("--n-estimators", type=int, default=100,
                        help="trees per forest (default 100, sklearn's default; pass 500 for finer-grained "
                             "probabilities). Keep identical to run_prod_RF.py.")
    add_threshold_cli_args(parser)
    parser.add_argument("--neks", nargs="+", default=None,
                        help="override the datasets to run, e.g. --neks NEK2_inhibition NEK9_inhibition")
    args = parser.parse_args()

    start_time= time()
    repo_root = Path(__file__).resolve().parents[1]
    datasets_root = repo_root / "datasets"
    orig_datapath = str(datasets_root / "ORIG")
    
    id_cols = ['NEK', 'compound_id','base_rdkit_smiles','subset', 'active', "fold"]
    # Column list built from groups rather than hand-listed, so a metric added
    # to calculate_binary_classification_metrics is not silently dropped on the
    # way out.
    ID_RESULT_COLS = ['NEK', 'model', 'strategy', 'feat_type', 'model_spec',
                      'modeling_type', 'fold', 'iteration', 'set']
    RF_EXTRA_COLS = ['threshold', 'n_estimators', 'n_prob_fragile', 'frac_prob_fragile',
                     'n_distinct_scores', 'n_tied_at_threshold']
    final_cols = ID_RESULT_COLS + METRIC_COLS + RF_EXTRA_COLS
    final_cols += [c for c in THRESHOLD_RESULT_COLS if c not in final_cols]
    
    random_state= 42
    test_fold = 1

    test = args.test
    if test:
        size=3
        pickled_model_path = str(repo_root / "models_test/")
        results_path = str(repo_root / "results_test/")
        neks= ['NEK2_binding', 'NEK9_inhibition' ]
        feats = ['MFP']
        folds= [1,2,3,4,5]
        samps = ['UNDER','SMOTE','ORIG']
    else:
        size=10
        pickled_model_path = str(repo_root / "models/")
        results_path = str(repo_root / "results/")
        neks = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 
                'NEK5_binding','NEK9_binding','NEK9_inhibition']
        feats = ['MOE','MFP']
        folds= [1,2,3,4,5]
        samps = ['ORIG', 'UNDER', 'SMOTE']

    # The k-fold grid should stay a SUPERSET of the production grid. Restrict
    # here only to re-run a subset.
    if args.feats:
        feats = args.feats

    # Number of trees. The sklearn default of 100 gives probabilities in steps
    # of 0.01, which creates many exact ties and coarsens both the ranking
    # metrics and the per-tree UQ dispersion. Keep identical to run_prod_RF.py.
    N_ESTIMATORS = args.n_estimators

    rng = np.random.default_rng(seed=42) # Create a Generator object with a seed 
    numbers = rng.integers(low=0, high=1_000_000, size=size)  # Generate random numbers
    print(numbers)

    iterations_to_run = args.iterations if args.iterations is not None else list(range(size))
    
    if args.neks:
        neks = args.neks

    if not os.path.exists(pickled_model_path):
        os.makedirs(pickled_model_path)
    
    if not os.path.exists(results_path):
        os.makedirs(results_path)

    def make_rf_dicts():
        """Fresh, unfitted estimators. Rebuilt per fold so no fitted state leaks."""
        orig = {
            'RF': RandomForestClassifier(
                n_estimators=N_ESTIMATORS, bootstrap=True, random_state=random_state),
            'RF_W': RandomForestClassifier(
                n_estimators=N_ESTIMATORS, bootstrap=True, class_weight='balanced',
                random_state=random_state),
            'BRF': BalancedRandomForestClassifier(
                n_estimators=N_ESTIMATORS, bootstrap=False, replacement=True,
                sampling_strategy="all", random_state=random_state),
            'BRF_W': BalancedRandomForestClassifier(
                n_estimators=N_ESTIMATORS, bootstrap=False, replacement=True,
                class_weight="balanced", sampling_strategy="all",
                random_state=random_state),
            'noBstrp_Under_RF': BalancedRandomForestClassifier(
                n_estimators=N_ESTIMATORS, bootstrap=False, replacement=False,
                sampling_strategy="all", random_state=random_state),
        }
        smote_under = {
            'RF': RandomForestClassifier(
                n_estimators=N_ESTIMATORS, bootstrap=True, random_state=random_state),
            'RF_W': RandomForestClassifier(
                n_estimators=N_ESTIMATORS, bootstrap=True, class_weight='balanced',
                random_state=random_state),
        }
        return orig, smote_under

    pred_meta_cols = ['NEK', 'compound_id', 'base_rdkit_smiles', 'subset', 'active', 'fold']
    preds_dir = os.path.join(results_path, "kfold_preds_RF")
    if not args.no_individual_preds and not os.path.exists(preds_dir):
        os.makedirs(preds_dir)

    all_validation_results=[]
    all_validation_preds = []
    count=0
    for i, num in enumerate(list(numbers)):
        if i not in iterations_to_run:
            continue
        # Resampler seed: fixed at 42 by default (see --vary-resampler-seed).
        samp_seed = int(num) if args.vary_resampler_seed else random_state

        for nek in neks: 
            for feat in feats: 
                # MOE: raw descriptors, scaled inside each fold below. The
                # ORIG MOE file was scaled on the whole 80% train split, so
                # using it here would leak the validation fold's statistics.
                if feat == 'MOE':
                    split_df = load_unscaled_moe(nek, datasets_root)
                else:
                    split_df = pd.read_csv(os.path.join(orig_datapath, f"{nek}_{feat}_ORIG.csv"))
                cols_to_drop = [c for c in ['pct_binding', 'pct_inhibition'] if c in split_df.columns]
                split_df = split_df.drop(columns=cols_to_drop)
                train = split_df.loc[split_df['subset'] == 'train'].copy()  # take only the training data (80%)
                folded_train_df = create_kfolds(train.copy(), num_splits=5, random_state=num) # 5 fold split
                
                for fold in folds: # then use these 5 folds for train/validation 
                    fold_df = folded_train_df.copy()
                    fold_df.loc[:, "subset"] = fold_df["fold"].apply(lambda x: "test" if x == fold else "train")
                    n_val_expected = int((fold_df["subset"] == "test").sum())
                    if feat == 'MOE':
                        # fit on the 4 training folds only, before resampling
                        fold_df, _ = scale_fold(fold_df, id_cols)
                    
                    for samp in samps:
                        rf_type_dict_orig, rf_type_dict_SMOTE_UNDER = make_rf_dicts()
                        rf_type_dict = rf_type_dict_orig
                        if samp == "SMOTE":
                            rf_type_dict= rf_type_dict_SMOTE_UNDER
                            sampled_df=over_sampling(df=fold_df, random_state=samp_seed) 
                        elif samp == 'UNDER': 
                            rf_type_dict= rf_type_dict_SMOTE_UNDER
                            sampled_df = under_sampling(df=fold_df, random_state=samp_seed)  
                        elif samp == 'ORIG': 
                            rf_type_dict = rf_type_dict_orig
                            sampled_df = fold_df
                        else:
                            raise ValueError(f"Unsupported sampling strategy: {samp}")
                         
                        # Resampling must touch the training rows only.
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

                        # Leakage / width guard, mirroring make_torch_tens_float.
                        feat_names = feature_columns(sampled_df, id_cols)

                        array_dict=get_arrays(df=sampled_df,nonfeat_cols=id_cols)
                        trainX, train_y = array_dict['train']
                        testX, test_y = array_dict['test']

                        # Prevalence of the TRAINING portion this fold's model
                        # saw: ~0.04-0.11 for ORIG, 0.5 after UNDER or SMOTE.
                        # Recorded per row because the cost_ratio criterion needs
                        # it, and it is not recoverable from the validation fold,
                        # which stays at the natural rate.
                        train_prev = float(np.mean(train_y))
                        val_meta = (sampled_df.loc[sampled_df['subset'] == 'test']
                                    .reset_index(drop=True)[pred_meta_cols])
                        if testX.shape[1] != len(feat_names):
                            raise AssertionError(
                                f"{nek} {feat} {samp} fold {fold}: get_arrays produced "
                                f"{testX.shape[1]} features, feature_columns says "
                                f"{len(feat_names)}. Check the nonfeat_cols handling in "
                                f"create_datasets.get_arrays.")

                        for rf_name, rf_model in rf_type_dict.items(): 
                            count+=1
                            root_name = f'{nek}_{feat}_{samp}_{fold}_it{i}'
    
                            print(f'{count}. {nek} {feat} {samp} {rf_name} {fold} (it: {i})')
                            print(sampled_df['subset'].value_counts())

                            rf_model, _, test_results, _, test_preds = rf_models(rf_model, trainX, train_y, testX, test_y, printout=False, threshold=0.5, score_train=False)
                            
                            with open(os.path.join(pickled_model_path, f"{root_name}_{rf_name}.pkl"), "wb") as f:
                                pickle.dump(rf_model, f)
                            with open(os.path.join(pickled_model_path, f"{root_name}_{rf_name}_features.json"), "w") as f:
                                json.dump({
                                    "n_features": len(feat_names),
                                    "feature_names": feat_names,
                                    "nonfeat_cols": id_cols,
                                    "nek": nek, "feat_type": feat, "strategy": samp,
                                    "model_spec": rf_name, "fold": fold, "iteration": i,
                                    "fold_seed": int(num), "resampler_seed": int(samp_seed),
                                    "n_estimators": int(len(rf_model.estimators_)),
                                    "n_train": int(trainX.shape[0]), "n_val": int(testX.shape[0]),
                                }, f, indent=2)

                            model_id = f'{nek}_{feat}_{samp}_{rf_name}_{fold}_it{i}'

                            validation_results=pd.DataFrame(test_results, index=[0])
                            validation_results['NEK'] =nek
                            validation_results['model'] = model_id
                            validation_results['feat_type'] = feat
                            validation_results['strategy'] = samp
                            validation_results['model_spec'] = rf_name
                            validation_results['fold']=fold 
                            validation_results['iteration']=i
                            validation_results['modeling_type'] = 'RF'
                            validation_results['set'] = 'foldvalidation'
                            # Keep first result row as a one-row DataFrame for clean concat later.
                            annotate_default_row(validation_results, train_prev)
                            all_validation_results.append(validation_results.reindex(columns=final_cols))

                            # Per-compound out-of-fold predictions.
                            pred_df = val_meta.copy()
                            pred_df['model'] = model_id
                            pred_df['feat_type'] = feat
                            pred_df['strategy'] = samp
                            pred_df['model_spec'] = rf_name
                            pred_df['modeling_type'] = 'RF'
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
                                current_intermediate_file = os.path.join(results_path, f"intermediate_RF_kfold_val_results_{count}.csv")
                                for existing_file in Path(results_path).glob("intermediate_RF_kfold_val_results_*.csv"):
                                    if str(existing_file) != current_intermediate_file:
                                        existing_file.unlink()
                                intermediate_results.to_csv(current_intermediate_file, index=False)
                                intermediate_preds = pd.concat(all_validation_preds, ignore_index=True)
                                current_pred_file = os.path.join(results_path, f"intermediate_RF_kfold_val_preds_{count}.csv")
                                for existing_file in Path(results_path).glob("intermediate_RF_kfold_val_preds_*.csv"):
                                    if str(existing_file) != current_pred_file:
                                        existing_file.unlink()
                                intermediate_preds.to_csv(current_pred_file, index=False)

    all_validation_results = pd.concat(all_validation_results, ignore_index=True)
    all_validation_results = all_validation_results.reindex(columns=final_cols)
    all_validation_results.to_csv(os.path.join(results_path, "all_RF_kfold_val_results.csv"), index=False)                 
           
    all_validation_preds = pd.concat(all_validation_preds, ignore_index=True)
    all_validation_preds.to_csv(os.path.join(results_path, "all_RF_kfold_val_preds.csv"), index=False)

    # Out-of-fold coverage check. Within one iteration, each compound must be
    # held out exactly once per (NEK, feat, strategy, model). n != n_unique
    # means the fold split did not partition cleanly.
    cov = (all_validation_preds
           .groupby(['iteration', 'NEK', 'feat_type', 'strategy', 'model_spec'])
           .agg(n=('compound_id', 'size'), n_unique=('compound_id', 'nunique'),
                n_folds=('fold', 'nunique'), prevalence=('true_label', 'mean')))
    cov['complete_oof'] = cov['n'] == cov['n_unique']
    cov.to_csv(os.path.join(results_path, "all_RF_kfold_oof_coverage.csv"))
    if not cov['complete_oof'].all():
        print("\nWARNING: duplicate compounds within an iteration; see "
              "all_RF_kfold_oof_coverage.csv")
    else:
        print(f"\nOOF coverage OK across {len(cov)} configuration/iteration cells")

    run_threshold_analysis(all_validation_preds, results_path, 'RF', args, stamp={'n_estimators': N_ESTIMATORS})

    end_time = time()
    elapsed_time = end_time - start_time
    print(f"Total execution time: {elapsed_time:.2f} seconds")               
