from create_datasets import get_arrays
from GP_functions import *
from pathlib import Path
import argparse
import os
import pickle
import pandas as pd
from time import time

import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "plots"))
from plots.distance_distributions import calc_AD_kmean_dist_new

def load_and_predict(model_path, likelihood_path, testX, testy, kernel='matern'):
    """
    Get pickled model+likelihood and run predictions new datasets

    @args:
        model_path (str): path topickled model file
        likelihood_path (str): Path to the pickled likelihood file.
        testX (torch.Tensor), testy (torch.Tensor)
        kernel (str): Kernel type RBF or matern
    @returns
        test_perf_df (pd.DataFrame): Prediction results and metrics on test data.
    """
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(likelihood_path, 'rb') as f:
        likelihood = pickle.load(f)

    trainer = Trainer(model, likelihood, iterations=300)
    metrics_dict, pred_dict = trainer.gp_results(testX, testy, n_samples=256, compute_uq=True, printout=True)

    
    return metrics_dict, pred_dict

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    start_time = time()
    repo_root = Path(__file__).resolve().parents[1]
    datasets_root = repo_root / "datasets"

    id_cols = ['NEK', 'compound_id', 'base_rdkit_smiles', 'subset','active']
    final_cols = [
        'NEK', 'model', 'strategy', 'feat_type', 'model_spec', 'cm', 'recall',
        '1-specificity', 'specificity', 'accuracy', 'precision', 'f1',
        'ROC_AUC', 'MCC', 'balanced_accuracy', 'modeling_type', 'set'
    ]

    random_state = 42

    if args.test:
        pickled_model_path = str(repo_root / "models_test")
        results_path = str(repo_root / "results_test")
        neks = ['NEK2_binding','NEK5_binding', 'NEK2_inhibition']
        samps = ['ORIG', 'UNDER', "SMOTE"]
    else:
        pickled_model_path = str(repo_root / "models")
        results_path = str(repo_root / "results")
        neks = [
            'NEK2_binding', 'NEK2_inhibition', 'NEK3_binding',
            'NEK5_binding', 'NEK9_binding', 'NEK9_inhibition'
        ]
        samps = ['ORIG', 'UNDER', 'SMOTE']
        # kernel_type = ['RBF', 'matern']

    if not os.path.exists(pickled_model_path):
        os.makedirs(pickled_model_path)

    if not os.path.exists(results_path):
        os.makedirs(results_path)

    all_test_results = []
    all_test_preds = []
    count = 0

    for nek in neks:
        for samp in samps:
            count += 1
            holdout_root_name = f'{nek}_MFP_{samp}'
            holdout_train_df = pd.read_csv(datasets_root / samp / f'{holdout_root_name}.csv')
            root_name = f'{nek}_MFP_external'
            samp_dir = '0_external'
            data_path = os.path.join(datasets_root, '0_external', f"{root_name}.csv")
            data_df = pd.read_csv(data_path)
            cols_to_drop = [c for c in ['pct_binding', 'pct_inhibition'] if c in data_df.columns]
            nb_data_df = data_df.drop(columns=cols_to_drop)
            nb_data_df['subset'] = 'external'

            print(f'{count}. {nek} MFP {samp} matern')
            
            tensor_dict = make_torch_tens_float(df=nb_data_df, subsets=['external'], nonfeat_cols=id_cols)
            testX, testy = tensor_dict['external']
            external_metrics, external_pred = load_and_predict(f'{pickled_model_path}/{holdout_root_name}_matern.pkl',
                         f'{pickled_model_path}/{holdout_root_name}_matern_likelihood.pkl', testX, testy, kernel='matern')

            array_dict = get_arrays(df=holdout_train_df, subsets=['train'], nonfeat_cols=id_cols)
            trainX, _ = array_dict['train']
            array_dict = get_arrays(df=nb_data_df, subsets=['external'], nonfeat_cols=id_cols)
            testX, _ = array_dict['external']
            test_dist,_,_ = calc_AD_kmean_dist_new(trainX, testX, k=7)

            test_results = pd.DataFrame(external_metrics, index=[0])
            test_results['NEK'] = nek
            test_results['model'] = f'{holdout_root_name}_matern'
            test_results['feat_type'] = 'MFP'
            test_results['strategy'] = samp
            test_results['model_spec'] = 'matern'
            test_results['modeling_type'] = 'GP'
            test_results['set'] = 'external'
            all_test_results.append(test_results[final_cols])

            nb_data_df=nb_data_df[id_cols].reset_index(drop=True)
            nb_data_df['model']=f'{holdout_root_name}_matern'
            nb_data_df['feat_type']='MFP'
            nb_data_df['strategy']=samp
            nb_data_df['model_spec']='matern'
            nb_data_df['modeling_type']='GP'
            nb_data_df['set']='external'
            nb_data_df['ADdist'] = test_dist
            test_preds = nb_data_df.join(pd.DataFrame(external_pred))
            all_test_preds.append(test_preds)
         
            test_preds.to_csv(os.path.join(results_path, f"{holdout_root_name}_GP_matern_prod_external_preds.csv"), index=False)

    all_test_results = pd.concat(all_test_results, ignore_index=True).reindex(columns=final_cols)
    all_test_results.to_csv(os.path.join(results_path, "all_GP_prod_external_results.csv"), index=False)
    all_test_preds = pd.concat(all_test_preds, ignore_index=True)
    all_test_preds.to_csv(os.path.join(results_path, "all_GP_prod_external_preds.csv"), index=False)

    end_time = time()
    elapsed_time = end_time - start_time
    print(f"Total execution time: {elapsed_time:.2f} seconds")
