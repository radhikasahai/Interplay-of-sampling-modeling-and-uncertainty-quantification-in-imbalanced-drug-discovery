from create_datasets import *
from RF_functions import *
import sys 
import pandas as pd

# create kfold datasets (use 80% train and sample from 4 folds
# at a time and leave 1 for validation)
# train Rf models for validation
## 
# repeat for kfold calling 80% train adn loop through folds
if __name__ =="__main__":
    neks = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 
            'NEK5_binding','NEK9_binding','NEK9_inhibition']
    final_cols=['NEK','model','strategy','feat_type','model_spec', 'cm','recall', '1-specificity','specificity', 'accuracy', 'precision', 
                'f1', 'ROC_AUC', 'MCC', 'balanced_accuracy', 'fold', 'iteration', 'set']
    feats = ['MOE', 'MFP']
    orig_datapath = '../datasets/Orig/'
    random_state= 42
    test_fold = 1
    rng = np.random.default_rng(seed=42) # Create a Generator object with a seed 
    numbers = rng.integers(low=0, high=1e6, size=1)  # Generate random numbers
    print(numbers)
    
    
    pickled_model_path = '../models/'
    rf_type_dict_orig = {
     'RF': RandomForestClassifier(bootstrap=True,random_state = random_state),
     'RF_BalWeight':RandomForestClassifier(bootstrap=True,class_weight='balanced' ,random_state = random_state),
    'Bstrp_Under_RF':BalancedRandomForestClassifier (bootstrap=False, replacement=True,  
                    sampling_strategy = "all" ,  random_state =random_state),
    'Bstrp_Under_RF__BalWeight': BalancedRandomForestClassifier (bootstrap=False, replacement=True, 
                    class_weight ="balanced", sampling_strategy ="all", random_state =random_state)}
    
    rf_type_dict_SMOTE_UNDER = {
     'RF': RandomForestClassifier(bootstrap=True,random_state = random_state),
     'RF_BalWeight':RandomForestClassifier(bootstrap=True,class_weight='balanced' ,random_state = random_state),}

    all_validation_results=[]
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
                    for samp in ["Orig",'UNDER', 'SMOTE']:
                        if samp == "SMOTE":
                            rf_type_dict= rf_type_dict_SMOTE_UNDER
                            sampled_df=over_sampling(data_path=None, filename=None, df=folded_train_df, random_state=random_state) 
                        elif samp == 'UNDER': 
                            sampled_df = under_sampling(data_path=None,filename=None, df=folded_train_df,random_state=random_state)  
                        elif samp == 'Orig': 
                            rf_type_dict = rf_type_dict_orig
                            sampled_df =folded_train_df
                            
                        id_cols = ['NEK', 'compound_id','base_rdkit_smiles','subset', 'active', "fold"] 
                        print(sampled_df['subset'].value_counts())
                        trainX, train_y, testX, test_y=get_arrays(file_path=None, root_name=None, df=sampled_df,nonfeat_cols=id_cols)
                        
                        for rf_name, rf_model in rf_type_dict.items(): 
                            count+=1
    
                            print(f'{count}. {nek} {feat} {samp} {rf_name} {fold} (it: {i})')
                            rf_model, train_results,validation_results = rf_models(rf_model, trainX, train_y, testX, test_y, printout=False) 
                            with open(f"{pickled_model_path}{nek}_{feat}_{samp}_{rf_name}.pkl", "wb") as f:
                                pickle.dump(rf_model, f)
                            
                            validation_results['model'] = f'{nek}_{feat}_{samp}_{rf_name}_{fold}_it{i}'
                            validation_results['NEK'] =nek
                            validation_results['feat_type'] = feat
                            validation_results['strategy'] = samp
                            validation_results['model_spec'] = rf_name
                            validation_results['fold']=fold 
                            validation_results['iteration']=i
                            result_row = validation_results.iloc[0][final_cols].values.flatten()
                            all_validation_results.append(result_row)

      

    all_validation_results =  pd.DataFrame(all_validation_results,columns=final_cols)
    all_validation_results['modeling_type'] = 'RF' 
    all_validation_results['set'] = 'foldvalidation' 
    all_validation_results.to_csv('.../results/all_RF_kfold_val_results.csv', index=False)                 
           
                            
