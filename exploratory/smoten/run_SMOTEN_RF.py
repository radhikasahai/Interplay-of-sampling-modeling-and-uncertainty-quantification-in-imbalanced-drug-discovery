import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "main"), str(Path(__file__).resolve().parents[2] / "plots")]
from create_datasets import get_arrays
from RF_functions import rf_models
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.ensemble import RandomForestClassifier
from pathlib import Path
import argparse
import os
import pickle
import pandas as pd
from time import time

import sys
from distance_distributions import calc_AD_kmean_dist_new, ad_dist_metric



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    start_time = time()
    repo_root = Path(__file__).resolve().parents[2]
    out_dir = Path(__file__).resolve().parent / "outputs"
    datasets_root = repo_root / "datasets"

    id_cols = ['NEK', 'compound_id', 'base_rdkit_smiles', 'subset', 'active']

    final_cols = [
        'NEK', 'model', 'strategy', 'feat_type', 'model_spec', 'cm', 'recall',
        '1-specificity', 'specificity', 'accuracy', 'precision', 'f1',
        'ROC_AUC', 'MCC', 'balanced_accuracy', 'modeling_type', 'set'
    ]

    random_state = 42

    if args.test:
        pickled_model_path = str(out_dir)
        results_path = str(out_dir)
        neks = ['NEK2_binding']
        feats = ['MFP']
        samps = ['SMOTEN']
    else:
        pickled_model_path = str(out_dir)
        results_path = str(out_dir)
        neks = [
            'NEK2_binding', 'NEK2_inhibition', 'NEK3_binding',
            'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition'
        ]
        feats = ['MFP']
        samps = ['SMOTEN']

    if not os.path.exists(pickled_model_path):
        os.makedirs(pickled_model_path)

    if not os.path.exists(results_path):
        os.makedirs(results_path)

    rf_type_dict_orig = {
        'RF': RandomForestClassifier(bootstrap=True, random_state=random_state),
        'RF_W': RandomForestClassifier(bootstrap=True, class_weight='balanced', random_state=random_state),
        'BRF': BalancedRandomForestClassifier(
            bootstrap=False,
            replacement=True,
            sampling_strategy='all',
            random_state=random_state,
        ),
        'BRF_W': BalancedRandomForestClassifier(
            bootstrap=False,
            replacement=True,
            class_weight='balanced',
            sampling_strategy='all',
            random_state=random_state,
        ),
    }

    rf_type_dict_smote_under = {
        'RF': RandomForestClassifier(bootstrap=True, random_state=random_state),
    }

    all_test_results = []
    all_train_results = []
    all_test_preds = []
    all_train_preds = []
    count = 0

    for nek in neks:
        for feat in ['MFP']:
            for samp in ['SMOTEN']:
                root_name = f'{nek}_{feat}_{samp}'
                samp_dir = 'testing_SMOTE' 
                data_path = datasets_root / samp_dir / f"{root_name}.csv"
                data_df = pd.read_csv(data_path)
                cols_to_drop = [c for c in ['pct_binding', 'pct_inhibition'] if c in data_df.columns]
                data_df = data_df.drop(columns=cols_to_drop)

                if samp == 'ORIG':
                    rf_type_dict = rf_type_dict_orig
                elif samp in {'SMOTEN'}:
                    rf_type_dict = rf_type_dict_smote_under
                else:
                    raise ValueError(f"Unsupported sampling strategy: {samp}")

                array_dict = get_arrays(df=data_df, subsets=['train', 'test'], nonfeat_cols=id_cols)
                trainX, train_y = array_dict['train']
                testX, test_y = array_dict['test']

                train_dist,_,_ = calc_AD_kmean_dist_new(trainX, trainX, k=7, dist_metric=ad_dist_metric(feat), exclude_self=True)
                test_dist,_,_ = calc_AD_kmean_dist_new(trainX, testX, k=7, dist_metric=ad_dist_metric(feat))

                for rf_name, rf_model in rf_type_dict.items():
                    count += 1
                    
                    print(f'{count}. {nek} {feat} {samp} {rf_name}')
                    print(data_df['subset'].value_counts())

                    rf_model, train_metrics, test_metrics, train_preds, test_preds = rf_models(rf_model, trainX, train_y, testX, test_y, printout=False)

                    with open(os.path.join(pickled_model_path, f"{root_name}_{rf_name}.pkl"), 'wb') as f:
                        pickle.dump(rf_model, f)

                    train_results = pd.DataFrame(train_metrics, index=[0])
                    train_results['model'] = f'{root_name}_{rf_name}'
                    train_results['NEK'] = nek
                    train_results['feat_type'] = feat
                    train_results['strategy'] = samp
                    train_results['model_spec'] = rf_name
                    train_results['modeling_type'] = 'RF'
                    train_results['set'] = 'holdout'
                    all_train_results.append(train_results[final_cols])

                    test_results = pd.DataFrame(test_metrics, index=[0])
                    test_results['model'] = f'{root_name}_{rf_name}'
                    test_results['NEK'] = nek
                    test_results['feat_type'] = feat
                    test_results['strategy'] = samp
                    test_results['model_spec'] = rf_name
                    test_results['modeling_type'] = 'RF'
                    test_results['set'] = 'holdout'
                    all_test_results.append(test_results[final_cols])

                    train_df=data_df[data_df['subset']=='train'].reset_index(drop=True)[id_cols]
                    train_df['model']=f'{root_name}_{rf_name}'
                    train_df['feat_type']=feat
                    train_df['strategy']=samp
                    train_df['model_spec']=rf_name
                    train_df['modeling_type']='RF'
                    train_df['set']='holdout'
                    train_df['ADdist'] = train_dist
                    train_preds=train_df.join(pd.DataFrame(train_preds))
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
                    all_test_preds.append(test_preds)

                    train_preds.to_csv(os.path.join(results_path, f"{root_name}_{rf_name}_prod_train_preds.csv"),index=False,)
                    test_preds.to_csv(os.path.join(results_path, f"{root_name}_{rf_name}_prod_holdout_preds.csv"),index=False,)

    all_test_results = pd.concat(all_test_results, ignore_index=True).reindex(columns=final_cols)
    all_train_results = pd.concat(all_train_results, ignore_index=True).reindex(columns=final_cols)
    all_test_preds = pd.concat(all_test_preds, ignore_index=True)
    all_train_preds = pd.concat(all_train_preds, ignore_index=True)
    all_test_results.to_csv(os.path.join(results_path, "all_RF_prod_holdout_SMOTEN_results.csv"), index=False)
    # all_train_results.to_csv(os.path.join(results_path, "all_RF_prod_train_results.csv"), index=False)
    all_test_preds.to_csv(os.path.join(results_path, "all_RF_prod_holdout_SMOTEN_preds.csv"), index=False)
    # all_train_preds.to_csv(os.path.join(results_path, "all_RF_prod_train_preds.csv"), index=False)

    end_time = time()
    elapsed_time = end_time - start_time
    print(f"Total execution time: {elapsed_time:.2f} seconds")