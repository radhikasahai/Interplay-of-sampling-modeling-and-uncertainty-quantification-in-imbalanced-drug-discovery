from create_datasets import *
from RF_functions import *
import pickle
import pandas as pd

if __name__ =="__main__":
    repo_root = Path(__file__).resolve().parents[1]
    datasets_root = repo_root / "datasets"
    id_cols = ['NEK', 'compound_id','base_rdkit_smiles','subset', 'active']
    neks = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding','NEK9_binding','NEK9_inhibition']
    feats = ['MOE', 'MFP']
    samps = ['Orig','UNDER', 'SMOTE']
    
    random_state= 42
    final_cols=['NEK','model','strategy','feat_type','model_spec', 'cm','recall', 'specificity', '1-specificity', 'accuracy', 'precision', 
                'f1', 'ROC_AUC', 'MCC', 'balanced_accuracy','modeling_type', 'set']

<<<<<<< Updated upstream
    # pickled_model_path = str(repo_root / "models/")
    pickled_model_path = str(repo_root / "models_akp/") # for testing
=======
    id_cols = ['NEK', 'compound_id', 'base_rdkit_smiles', 'subset', 'active']
    final_cols = [
        'NEK', 'model', 'strategy', 'feat_type', 'model_spec', 'cm', 'recall',
        '1-specificity', 'specificity', 'accuracy', 'precision', 'f1',
        'ROC_AUC', 'MCC', 'balanced_accuracy', 'modeling_type', 'set'
    ]

    random_state = 42

    if args.test:
        pickled_model_path = str(repo_root / "models_test")
        results_path = str(repo_root / "results_test")
        neks = ['NEK2_binding','NEK2_inhibition']
        feats = ['MFP']
        samps = ['SMOTE', 'ORIG','UNDER']
    else:
        pickled_model_path = str(repo_root / "models")
        results_path = str(repo_root / "results")
        neks = [
            'NEK2_binding', 'NEK2_inhibition', 'NEK3_binding',
            'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition'
        ]
        feats = ['MOE', 'MFP']
        samps = ['ORIG', 'UNDER', 'SMOTE']

>>>>>>> Stashed changes
    if not os.path.exists(pickled_model_path):
        os.makedirs(pickled_model_path)

    # results_path = str(repo_root / "results/")
    results_path = str(repo_root / "results_akp/") # for testing
    if not os.path.exists(results_path):
        os.makedirs(results_path)

    rf_type_dict_orig = {
     'RF': RandomForestClassifier(bootstrap=True,random_state = random_state),
     'RF_BalWeight':RandomForestClassifier(bootstrap=True,class_weight='balanced' ,random_state = random_state),
    'Bstrp_Under_RF':BalancedRandomForestClassifier (bootstrap=False, replacement=True,  
                    sampling_strategy = "all" ,  random_state =random_state),
    'Bstrp_Under_RF_BalWeight': BalancedRandomForestClassifier (bootstrap=False, replacement=True, 
                    class_weight ="balanced", sampling_strategy ="all", random_state =random_state)}
    
    rf_type_dict_SMOTE_UNDER = {
     'RF': RandomForestClassifier(bootstrap=True,random_state = random_state),
     'RF_BalWeight':RandomForestClassifier(bootstrap=True,class_weight='balanced' ,random_state = random_state),}

    all_test_results = []
    all_train_results = []
    count = 0

    for nek in neks: 
        for feat in feats: 
            for samp in samps:
                root_name = f'{nek}_{feat}_{samp}'
                samp_dir = 'ORIG' if samp == 'Orig' else samp
                data_path = datasets_root / samp_dir / f"{root_name}.csv"
                data_df = pd.read_csv(data_path)

                if samp == "SMOTE":
                    rf_type_dict = rf_type_dict_SMOTE_UNDER
                elif samp == 'UNDER': 
                    rf_type_dict = rf_type_dict_SMOTE_UNDER
                elif samp == 'Orig': 
                    rf_type_dict = rf_type_dict_orig
                else:
                    raise ValueError(f"Unsupported sampling strategy: {samp}")

                trainX, train_y, testX, test_y = get_arrays(df=data_df, nonfeat_cols=id_cols)

                for rf_name, rf_model in rf_type_dict.items(): 
                    count += 1
                    print(f'{count}. {nek} {feat} {samp} {rf_name}')

                    rf_model, train_results, test_results, train_preds, test_preds = rf_models(rf_model, trainX, train_y, testX, test_y, printout=False, compute_uq=True)

                    with open(os.path.join(pickled_model_path, f"{root_name}_{rf_name}.pkl"), "wb") as f:
                        pickle.dump(rf_model, f)

                    train_results = pd.DataFrame(train_results, index=[0])
                    train_results['model'] = f'{nek}_{feat}_{samp}_{rf_name}'
                    train_results['NEK'] = nek
                    train_results['feat_type'] = feat
                    train_results['strategy'] = samp
                    train_results['model_spec'] = rf_name
                    train_results['modeling_type'] = 'RF'
                    train_results['set'] = 'holdout'
                    train_result_row = train_results.iloc[0][final_cols].to_list()
                    all_train_results.append(train_result_row)
                    
                    test_results = pd.DataFrame(test_results, index=[0])
                    test_results['NEK'] = nek
                    test_results['model'] = f'{nek}_{feat}_{samp}_{rf_name}'
                    test_results['feat_type'] = feat
                    test_results['strategy'] = samp
                    test_results['model_spec'] = rf_name
                    test_results['modeling_type'] = 'RF'
                    test_results['set'] = 'holdout'
                    test_result_row = test_results.iloc[0][final_cols].to_list()
                    all_test_results.append(test_result_row)   

                    train_preds.to_csv(os.path.join(results_path, f"{root_name}_{rf_name}_holdout_train.csv"), index=False)
                    test_preds.to_csv(os.path.join(results_path, f"{root_name}_{rf_name}_holdout.csv"), index=False)    

    all_test_results = pd.DataFrame(all_test_results, columns=final_cols)
    all_train_results = pd.DataFrame(all_train_results, columns=final_cols)
    all_test_results.to_csv(os.path.join(results_path, "all_RF_prod_holdout_results.csv"), index=False)
    all_train_results.to_csv(os.path.join(results_path, "all_RF_prod_train_results.csv"), index=False)
