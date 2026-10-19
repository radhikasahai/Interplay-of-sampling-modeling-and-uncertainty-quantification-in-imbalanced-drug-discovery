from create_datasets import create_kfolds, over_sampling, under_sampling, get_arrays
from GP_functions import *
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
##
# repeat for kfold calling 80% train adn loop through folds
#
# Differences from the previous version:
#   - class probabilities always come from MC sampling (the old compute_uq=False
#     path produced ~0.5 for most compounds, so its ROC_AUC was not real)
#   - score_train=False: the training metrics were discarded anyway, and scoring
#     the (SMOTE-inflated) training set was where the time actually went
#   - model pickles carry the iteration index, so the repeats no longer
#     overwrite each other, plus a JSON manifest of the exact feature columns
#   - the validation fold is asserted to be untouched by resampling
if __name__ =="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES,
                        help="MC draws for the class probabilities. Keep identical to run_prod_GP.py.")
    args = parser.parse_args()

    start_time= time()
    repo_root = Path(__file__).resolve().parents[1]
    datasets_root = repo_root / "datasets"
    orig_datapath = str(datasets_root / "ORIG")
    
    id_cols = ['NEK', 'compound_id','base_rdkit_smiles','subset', 'active', "fold"]
    final_cols=['NEK','model','strategy','feat_type','model_spec', 'cm','recall', '1-specificity','specificity', 'accuracy', 'precision', 
                'f1', 'ROC_AUC', 'MCC', 'balanced_accuracy', 'modeling_type', 'fold', 'iteration', 'set']
    
    random_state= 42
    test_fold = 1

    test = args.test
    if test:
        size=1
        pickled_model_path = str(repo_root / "models_test/")
        results_path = str(repo_root / "results_test/")
        neks= ['NEK2_binding', 'NEK2_inhibition']
        feats = ['MFP']
        folds= [1]
        samps = ['ORIG', 'SMOTE']
        kernel_type = ['matern']
    else:
        size=10
        pickled_model_path = str(repo_root / "models/")
        results_path = str(repo_root / "results/")
        neks = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 
                'NEK5_binding','NEK9_binding','NEK9_inhibition']
        feats = ['MOE','MFP']
        folds= [1,2,3,4,5]
        samps = ['ORIG', 'UNDER', 'SMOTE']
        kernel_type = ['RBF','matern' ]

    rng = np.random.default_rng(seed=42) # Create a Generator object with a seed 
    numbers = rng.integers(low=0, high=1_000_000, size=size)  # Generate random numbers
    print(numbers)
    
    if not os.path.exists(pickled_model_path):
        os.makedirs(pickled_model_path)
    
    if not os.path.exists(results_path):
        os.makedirs(results_path)

    all_validation_results=[]
    count=0
    for i, num in enumerate(list(numbers)):
        for nek in neks: 
            for feat in feats: 
                split_df = pd.read_csv(os.path.join(orig_datapath, f"{nek}_{feat}_ORIG.csv"))
                cols_to_drop = [c for c in ['pct_binding', 'pct_inhibition'] if c in split_df.columns]
                split_df = split_df.drop(columns=cols_to_drop)
                train = split_df.loc[split_df['subset'] == 'train'].copy()  # take only the training data (80%)
                folded_train_df = create_kfolds(train.copy(), num_splits=5, random_state=num) # 5 fold split
                
                for fold in folds: # then use these 5 folds for train/validation 
                    fold_df = folded_train_df.copy()
                    fold_df.loc[:, "subset"] = fold_df["fold"].apply(lambda x: "test" if x == fold else "train")
                    n_val_expected = int((fold_df["subset"] == "test").sum())
                    
                    for samp in samps:
                        if samp == "SMOTE":
                            sampled_df=over_sampling(df=fold_df, random_state=random_state) 
                        elif samp == 'UNDER': 
                            sampled_df = under_sampling(df=fold_df,random_state=random_state)  
                        elif samp == 'ORIG': 
                            sampled_df =fold_df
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

                        tensor_dict = make_torch_tens_float(df = sampled_df, subsets=['train', 'test'], nonfeat_cols = id_cols)
                        trainX, train_y = tensor_dict['train']
                        testX, test_y = tensor_dict['test']
                        feat_names = tensor_dict['feature_names']
                        
                        for kernel in kernel_type: 
                            count+=1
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
                                random_state=random_state,
                                score_train=False,
                            )
                            with open(os.path.join(pickled_model_path, f"{root_name}_{kernel}.pkl"), 'wb') as f: 
                                pickle.dump(model,f)
                            with open(os.path.join(pickled_model_path, f"{root_name}_{kernel}_likelihood.pkl"), 'wb') as f: 
                                pickle.dump(likelihood,f)
                            # Feature manifest: lets a later script verify that
                            # its feature matrix matches what this model saw,
                            # instead of discovering a mismatch at predict time.
                            with open(os.path.join(pickled_model_path, f"{root_name}_{kernel}_features.json"), 'w') as f:
                                json.dump({
                                    "n_features": len(feat_names),
                                    "feature_names": feat_names,
                                    "nonfeat_cols": id_cols,
                                    "nek": nek, "feat_type": feat, "strategy": samp,
                                    "model_spec": kernel, "fold": fold, "iteration": i,
                                    "n_mc_samples": args.n_samples,
                                    "n_train": int(trainX.shape[0]), "n_val": int(testX.shape[0]),
                                }, f, indent=2)

                            validation_results = pd.DataFrame(test_metrics, index=[0])
                            validation_results['NEK'] = nek
                            validation_results['model'] = f'{nek}_{feat}_{samp}_{fold}_{kernel}_it{i}'
                            validation_results['feat_type'] = feat
                            validation_results['strategy'] = samp
                            validation_results['model_spec'] = kernel
                            validation_results['fold'] = fold
                            validation_results['iteration'] = i  
                            validation_results['modeling_type'] = 'GP'
                            validation_results['set'] = 'foldvalidation'
                            # Keep first result row as a one-row DataFrame for clean concat later.
                            all_validation_results.append(validation_results[final_cols])

                            if count > 0 and count%100==0:
                                print(f"Completed {count} models. Saving intermediate results...")
                                intermediate_results = pd.concat(all_validation_results, ignore_index=True)
                                current_intermediate_file = os.path.join(results_path, f"intermediate_GP_kfold_val_results_{count}.csv")
                                for existing_file in Path(results_path).glob("intermediate_GP_kfold_val_results_*.csv"):
                                    if str(existing_file) != current_intermediate_file:
                                        existing_file.unlink()
                                intermediate_results.to_csv(current_intermediate_file, index=False)

    all_validation_results = pd.concat(all_validation_results, ignore_index=True)
    all_validation_results = all_validation_results.reindex(columns=final_cols)
    all_validation_results.to_csv(os.path.join(results_path, "all_GP_kfold_val_results.csv"), index=False)                 
    
    end_time = time()
    elapsed_time = end_time - start_time
    print(f"Total execution time: {elapsed_time:.2f} seconds") 