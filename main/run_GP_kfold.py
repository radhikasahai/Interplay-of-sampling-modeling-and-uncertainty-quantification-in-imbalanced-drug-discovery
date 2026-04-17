from create_datasets import *
from RF_functions import *
from GP_functions import *
import sys 
import pandas as pd

# create kfold datasets (use 80% train and sample from 4 folds
# at a time and leave 1 for validation)
# train GP models for validation
## 
# repeat for kfold calling 80% train adn loop through folds
if __name__ =="__main__":
    repo_root = Path(__file__).resolve().parents[1]
    datasets_root = repo_root / "datasets"
    orig_datapath = str(datasets_root / "ORIG")
    id_cols = ['NEK', 'compound_id','base_rdkit_smiles','subset', 'active', "fold"]
    neks = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 
            'NEK5_binding','NEK9_binding','NEK9_inhibition']
    final_cols=['NEK','model','strategy','feat_type','model_spec', 'cm','recall', '1-specificity','specificity', 'accuracy', 'precision', 
                'f1', 'ROC_AUC', 'MCC', 'balanced_accuracy', 'modeling_type', 'fold', 'iteration', 'set']
    feats = ['MOE','MFP']
    random_state= 42
    test_fold = 1
    
    samps = ['Orig','UNDER', 'SMOTE']
    kernel_type = ['RBF','matern' ]

    rng = np.random.default_rng(seed=42) # Create a Generator object with a seed 
    numbers = rng.integers(low=0, high=1e6, size=1)  # Generate random numbers
    print(numbers)

    pickled_model_path = str(repo_root / "models_akp/")
    if not os.path.exists(pickled_model_path):
        os.makedirs(pickled_model_path)
    results_path = str(repo_root / "results_akp/")
    if not os.path.exists(results_path):
        os.makedirs(results_path)

    all_validation_results=[]
    count=0
    for i, num in enumerate(list(numbers)):
        # for nek in neks: 
        for nek in ['NEK2_binding']: # for testing
            # for feat in feats: 
            for feat in ['MFP']: # for testing
                split_df = pd.read_csv(os.path.join(orig_datapath, f"{nek}_{feat}_Orig.csv"))
                train = split_df.loc[split_df['subset'] == 'train'].copy()  # take only the training data (80%)
                folded_train_df = create_kfolds(train.copy(), num_splits=5, random_state=random_state) # 5 fold split
                # for fold in [1, 2, 3, 4, 5]: # then use these 5 folds for train/validation 
                for fold in [1]: # for testing
                    # kfold_df=label_subsets(folded_train_df, fold, 'test') 
                    fold_df = folded_train_df.copy()
                    fold_df.loc[:, "subset"] = fold_df["fold"].apply(lambda x: "test" if x == fold else "train")
                    # for samp in samps:
                    for samp in ['Orig']: # for testing
                        if samp == "SMOTE":
                            sampled_df=over_sampling(data_path=None, filename=None, df=folded_train_df, random_state=random_state) 
                        elif samp == 'UNDER': 
                            sampled_df = under_sampling(data_path=None,filename=None, df=folded_train_df,random_state=random_state)  
                        elif samp == 'Orig': 
                            sampled_df =fold_df
                        
                        print(sampled_df['subset'].value_counts())    
                        trainX, train_y, testX, test_y = make_torch_tens_float(df = sampled_df, nonfeat_cols = id_cols)
                        
                        for kernel in kernel_type: 
                            count+=1
                            root_name = f'{nek}_{feat}_{samp}_{fold}'
                            
                            print(f'{count}. {nek} {feat} {samp} {kernel} {fold} (it: {i})')
                            _, test_perf, model, likelihood= save_results(trainX, train_y, testX, test_y, root_name, kernel, n_iterations=300, n_samples=100)   
                            with open(os.path.join(pickled_model_path, f"{root_name}_{kernel}.pkl"), 'wb') as f: 
                                pickle.dump(model,f)
                            with open(os.path.join(pickled_model_path, f"{root_name}_{kernel}_likelihood.pkl"), 'wb') as f: 
                                pickle.dump(likelihood,f)

                            test_perf['NEK'] = nek
                            test_perf['model'] = f'{nek}_{feat}_{samp}_{fold}_{kernel}_it{i}'
                            test_perf['feat_type'] = feat
                            test_perf['strategy'] = samp
                            test_perf['model_spec'] = kernel
                            test_perf['fold'] = fold
                            test_perf['iteration'] = i  
                            test_perf['modeling_type'] = 'GP'
                            test_perf['set'] = 'foldvalidation'                                     
                            # Keep first result row as a one-row DataFrame for clean concat later.
                            all_validation_results.append(test_perf.loc[[0], final_cols])

    all_validation_results =  pd.concat(all_validation_results, ignore_index=True)
    all_validation_results = all_validation_results.reindex(columns=final_cols)
    all_validation_results.to_csv(os.path.join(results_path, "all_GP_kfold_val_results.csv"), index=False)                 
           