from create_datasets import *
# create kfold datasets (use 80% train and sample from 4 folds
# at a time and leave 1 for validation)
# train Rf models for validation
## 
# repeat for kfold calling 80% train adn loop through folds
if __name__ =="__main__":
    neks = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 
            'NEK5_binding','NEK9_binding','NEK9_inhibition']
    feats = ['MOE', 'MFP']
    orig_datapath = '../datasets/Orig/'
    random_state= 42
    test_fold = 3
    rng = np.random.default_rng(seed=42) # Create a Generator object with a seed 
    numbers = rng.integers(low=0, high=1e6, size=10)  # Generate random numbers
    print(numbers)
    count=0
    
   
    for i, num in enumerate(list(numbers)):
        for nek in neks: 
            for feat in feats: 
                split_df = pd.read_csv(f'{orig_datapath}{nek}_{feat}_Orig.csv')
                train=split_df[split_df['subset']=='train']  # take only the training data (80%)
                folded_train_df = create_kfolds(train, num_splits=5, random_state=random_state) # 5 fold split
                for fold in [1, 2, 3, 4,5]: # then use these 5 folds for train/validation 
                    # kfold_df=label_subsets(folded_train_df, fold, 'test') 
                    folded_train_df["subset"] = folded_train_df["fold"].apply(lambda x: "test" if x == i else "train")
                    for samp in ["Orig",'UNDER', 'SMOTE']:
                        if samp == "SMOTE":
                            sampled_df=over_sampling(data_path=None, filename=None, df=folded_train_df, random_state=random_state) 
                        elif samp == 'UNDER': 
                            sampled_df = under_sampling(data_path=None,filename=None, df=folded_train_df,random_state=random_state)  
                        elif samp == 'Orig': 
                            sampled_df =folded_train_df
                            
                        
                        id_cols = ['NEK', 'compound_id','base_rdkit_smiles','subset', 'active', "fold"] 
                        trainX, train_y, testX, test_y=get_arrays(file_path=None, root_name=None, df=sampled_df,nonfeat_cols=id_cols)
                        for rf in RF_types: 
                            count+=1
                            print(f'{count}. {nek} {feat} {samp} {rf} {fold} (it: {i})')
                               
                            if (rf_type == 'RF'): # bootstrap=False
                                model = RandomForestClassifier(n_estimators=n_estimators, criterion=criterion, max_depth=max_depth, min_samples_split=min_samples_split
                                                        , min_samples_leaf=min_samples_leaf, bootstrap=False, max_features=max_features, class_weight=class_weight)
                            elif (rf_type == 'RF_BCW'):  # bootstrap=False
                                model = RandomForestClassifier(n_estimators=n_estimators, criterion=criterion, max_depth=max_depth, min_samples_split=min_samples_split
                                                        , min_samples_leaf=min_samples_leaf, bootstrap=False, max_features=max_features, class_weight='balanced')
                            elif (rf_type == 'BRFC'): # bootstrap=False (was default at the time of running, but now current sklearn changed deault to True)
                                model = BalancedRandomForestClassifier(n_estimators=n_estimators, criterion=criterion, max_depth=max_depth, min_samples_split=min_samples_split
                                                        , min_samples_leaf=min_samples_leaf, bootstrap=False, max_features=max_features, class_weight=class_weight)
                            elif (rf_type == 'BRFC_BCW'): # (was default at the time of running, but now current sklearn changed deault to True)
                                model = BalancedRandomForestClassifier(n_estimators=n_estimators, criterion=criterion, max_depth=max_depth, min_samples_split=min_samples_split
                                                        , min_samples_leaf=min_samples_leaf, bootstrap=False, max_features=max_features, class_weight='balanced')

                            else:
                                model = RandomForestClassifier(n_estimators=n_estimators, criterion=criterion, max_depth=max_depth, min_samples_split=min_samples_split
                                                        , min_samples_leaf=min_samples_leaf, bootstrap=False, max_features=max_features, class_weight=class_weight)
                            
                            model = rf_models(trainX, train_y, testX, test_y, rf, {}, True)  # make sure dict and doesn't go to default RF version
                            train_df = gather_rf_results(model, trainX, train_y)
                            test_df = gather_rf_results(model, testX, test_y)
                            print()
                            for this_df in [train_df,test_df]: 
                                this_df['model'] = f'{nek}_{feat}_{samp}_{fold}_it{i}'
                                this_df['NEK'] =nek
                                this_df['feat_type'] = feat
                                this_df['strategy'] = samp
                                this_df['RF_type'] = rf
                                this_df['fold']=fold 
                                this_df['iteration']=i
                            train_results.append(train_df.iloc[[0]][final_cols].values.flatten())
                            test_results.append(test_df.iloc[[0]][final_cols].values.flatten())

    all_train =  pd.DataFrame(train_results,columns=final_cols)
    all_train['modeling_type'] = 'RF' 
    all_train['set'] = 'foldvalidation' 
    all_train.to_csv(f'RF_train_results_all_NEK_kfold_val_10x.csv', index=False)    

    all_test =  pd.DataFrame(test_results,columns=final_cols)
    all_test['modeling_type'] = 'RF' 
    all_test['set'] = 'foldvalidation' 
    all_test.to_csv(f'RF_test_results_all_NEK_kfold_val_10x.csv', index=False)                 
    sys.exit(0)            
                            
