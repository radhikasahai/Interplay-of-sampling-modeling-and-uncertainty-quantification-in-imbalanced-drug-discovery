from create_datasets import *
from RF_functions import *
import sys 

# create kfold datasets (use 80% train and sample from 4 folds
# at a time and leave 1 for validation)
# train Rf models for validation
## 
# repeat for kfold calling 80% train adn loop through folds
if __name__ =="__main__":
    neks = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 
            'NEK5_binding','NEK9_binding','NEK9_inhibition']
    final_cols=['NEK','model','strategy','feat_type','model_spec', 'cm','recall', '1-specificity','specificity', 'accuracy', 'precision', 
                'f1', 'ROC_AUC', 'MCC', 'balanced_accuracy', 'set']
    feats = ['MOE', 'MFP']
    samps = ['Orig','UNDER', 'SMOTE']
    orig_datapath = '../datasets/Orig/'
    random_state= 42
    test_fold = 1
    datapath = '../datasets/'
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

    
    all_test_results = []
    all_train_results = []
    for nek in neks: 
        for feat in feats: 
            for samp in samps:
                root_name = f'{nek}_{feat}_{samp}'
                new_path = f'../datasets/{samp}/'
                data_df = pd.read_csv(f'{new_path}{root_name}.csv')
                nonfeat_cols =['NEK','compound_id','base_rdkit_smiles','subset','active']
                if samp == "SMOTE":
                    rf_type_dict= rf_type_dict_SMOTE_UNDER
                    trainX, train_y, testX, test_y=get_arrays(df=data_df,nonfeat_cols=nonfeat_cols)
                elif samp == 'UNDER': 
                    rf_type_dict= rf_type_dict_SMOTE_UNDER
                    trainX, train_y, testX, test_y=get_arrays(df=data_df,nonfeat_cols=nonfeat_cols)
                elif samp == 'Orig': 
                    rf_type_dict = rf_type_dict_orig
                    trainX, train_y, testX, test_y=get_arrays(df=data_df,nonfeat_cols=nonfeat_cols)
                    
             
                for rf_name, rf_model in rf_type_dict.items(): 
                    print(f'{nek} {feat} {samp} {rf_name}')
                    rf_model, train_results,test_results = rf_models(rf_model, trainX, train_y, testX, test_y, printout=False) 
                    with open(f"{pickled_model_path}{nek}_{feat}_{samp}_{rf_name}_prod.pkl", "wb") as f:
                        pickle.dump(rf_model, f)
                    
                    test_results['model'] = f'{nek}_{feat}_{samp}_{rf_name}'
                    test_results['NEK'] =nek
                    test_results['feat_type'] = feat
                    test_results['strategy'] = samp
                    test_results['modeling_type']='RF'
                    test_results['model_spec'] = rf_name
                    test_results['set']='holdout'
                    test_result_row = test_results.iloc[0][final_cols].values.flatten()
                    all_test_results.append(test_result_row)

                    train_results['model'] = f'{nek}_{feat}_{samp}_{rf_name}'
                    train_results['NEK'] =nek
                    train_results['feat_type'] = feat
                    train_results['strategy'] = samp
                    train_results['modeling_type']='RF'
                    train_results['model_spec'] = rf_name
                    train_results['set']='holdout'
                    train_result_row = train_results.iloc[0][final_cols].values.flatten()
                    all_train_results.append(train_result_row)


    

all_test_results =  pd.DataFrame(all_test_results,columns=final_cols)
all_test_results.to_csv('.../results/all_RF_prod_holdout_results.csv', index=False)                 
all_train_results =  pd.DataFrame(all_test_results,columns=final_cols)
all_train_results.to_csv('.../results/all_RF_prod_train_results.csv', index=False)                 

             
