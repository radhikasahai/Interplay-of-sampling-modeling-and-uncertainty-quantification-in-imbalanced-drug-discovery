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
    neks = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 
            'NEK5_binding','NEK9_binding','NEK9_inhibition']
    gp_results = '.../results/'
    datapath = '.../'

    feats = ['MOE','MFP']
    samps = ['Orig','UNDER', 'SMOTE']
    kernel_type = ['RBF','matern' ]

    train_results = []
    test_results = []
    final_cols=['NEK','model','strategy','feat_type','model_spec', 'cm','recall', 'specificity','1-specificity', 'accuracy', 'precision', 
                    'f1', 'ROC_AUC', 'MCC', 'balanced_accuracy','modeling_type', 'set', 'fold',
                    'iteration'
                ]


    orig_datapath = '../datasets/Orig/'
    random_state= 42
    test_fold = 3
    rng = np.random.default_rng(seed=42) # Create a Generator object with a seed 
    numbers = rng.integers(low=0, high=1e6, size=1)  # Generate random numbers
    print(numbers)
    
    
    pickled_model_path = '../models/'
  

    all_train_validation_results=[]
    all_test_validation_results=[]
    count=0
    for i, num in enumerate(list(numbers)):
        for nek in neks: 
            for feat in feats: 
                split_df = pd.read_csv(f'{orig_datapath}{nek}_{feat}_Orig.csv')
                train=split_df[split_df['subset']=='train']  # take only the training data (80%)
                folded_train_df = create_kfolds(train, num_splits=5, random_state=random_state) # 5 fold split
                for fold in [1, 2, 3, 4,5]: # then use these 5 folds for train/validation 
                    # kfold_df=label_subsets(folded_train_df, fold, 'test') 
                    folded_train_df["subset"] = folded_train_df["fold"].apply(lambda x: "test" if x == fold else "train")
                    for samp in samps:
                        # sampled_df = pd.read_csv(f'{datapath}{samp}/{nek}_{feat}_{samp}.csv')
                        if samp == "SMOTE":
                            sampled_df=over_sampling(data_path=None, filename=None, df=folded_train_df, random_state=random_state) 
                        elif samp == 'UNDER': 
                            sampled_df = under_sampling(data_path=None,filename=None, df=folded_train_df,random_state=random_state)  
                        elif samp == 'Orig': 
                            sampled_df =folded_train_df
                            
                        id_cols = ['NEK', 'compound_id','base_rdkit_smiles','subset', 'active', "fold"] 
                        
                        trainX, train_y, testX, test_y = make_torch_tens_float(df = sampled_df, nonfeat_cols = id_cols)
                        
                        for kernel in kernel_type: 
                            count+=1
                            root_name = f'{nek}_{feat}_{samp}_{fold}'
                            print(f'{count}. {nek} {feat} {samp} {kernel} {fold} (it: {i})')
                            train_perf, test_perf, model, likelihood= save_results(trainX, train_y, testX, test_y, root_name, kernel, n_iterations=300, n_samples=100)   
                            with open(f'{pickled_model_path}{root_name}_{kernel}.pkl', 'wb') as f: 
                                pickle.dump(model,f)
                            with open(f'{pickled_model_path}{root_name}_{kernel}_likelihood.pkl', 'wb') as f: 
                                pickle.dump(likelihood,f)
                                # Rename inner loop variable to 'idx' to avoid overwriting 'i'
                                 # for i, df in enumerate(list([train_perf, test_perf])): 
                                for idx, df in enumerate([train_perf, test_perf]): 
                                    df['NEK'] = nek
                                    df['model'] = f'{nek}_{feat}_{samp}_{fold}_{kernel}_it{i}'
                                    df['feat_type'] = feat
                                    df['strategy'] = samp
                                    df['model_spec'] = kernel
                                    df['fold'] = fold
                                    df['iteration'] = i  
                                    df['modeling_type'] = 'GP'
                                    df['set'] = 'foldvalidation' 
                                    
                                    # Extract the row as a list/array
                                    result_row = df.iloc[0][final_cols].values.flatten()
                                    
                                    if idx == 0:
                                        all_train_validation_results.append(result_row)
                                    if idx == 1: 
                                        all_test_validation_results.append(result_row)
                            #     if i == 0:
                            #         train_results.append(df.iloc[[0]][final_cols].values.flatten())
                            #     if i == 1: 
                            #         test_results.append(df.iloc[[0]][final_cols].values.flatten())

                            # all_train_validation_results.append(train_results.iloc[[0]][final_cols].values.flatten())
                            # all_test_validation_results.append(test_results.iloc[[0]][final_cols].values.flatten())

      

    # all_train_validation_results =  pd.DataFrame(all_train_validation_results,columns=final_cols)
    # all_train_validation_results.to_csv('.../results/all_GP_kfold_val_train_results.csv', index=False)  
    all_test_validation_results =  pd.DataFrame(all_test_validation_results,columns=final_cols)
    all_test_validation_results.to_csv('.../results/all_GP_kfold_val_results.csv', index=False)                 
           