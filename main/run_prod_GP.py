from create_datasets import *
from GP_functions import *
import pickle
import pandas as pd

if __name__=='__main__': 
    repo_root = Path(__file__).resolve().parents[1]
    datasets_root = repo_root / "datasets"
    id_cols = ['NEK','compound_id','base_rdkit_smiles','subset','active']
    neks = ['NEK2_binding', 'NEK2_inhibition', 'NEK3_binding', 'NEK5_binding','NEK9_binding','NEK9_inhibition']
    feats = ['MOE','MFP']
    samps = ['ORIG','UNDER', 'SMOTE']
    kernel_type = ['RBF','matern' ]
    random_state= 42
    final_cols=['NEK','model','strategy','feat_type','model_spec', 'cm','recall', 'specificity','1-specificity', 'accuracy', 'precision', 
                    'f1', 'ROC_AUC', 'MCC', 'balanced_accuracy','modeling_type', 'set']

    # pickled_model_path = str(repo_root / "models/")
    pickled_model_path = str(repo_root / "models_akp/") # for testing
    if not os.path.exists(pickled_model_path):
        os.makedirs(pickled_model_path)

    # results_path = str(repo_root / "results/")
    results_path = str(repo_root / "results_akp/") # for testing
    if not os.path.exists(results_path):
        os.makedirs(results_path)

    all_train_results = []
    all_test_results = []
    count = 0

    for nek in neks:
        for feat in feats:
            for samp in samps:
                for kernel in kernel_type:
                    root_name = f'{nek}_{feat}_{samp}'
                    samp_dir = 'ORIG' if samp == 'Orig' else samp
                    data_path = datasets_root / samp_dir / f"{root_name}.csv"
                    data_df = pd.read_csv(data_path)

                    count += 1
                    print(f'{count}. {nek} {feat} {samp} {kernel}')

                    trainX, trainy, testX, testy = make_torch_tens_float(df=data_df, nonfeat_cols=id_cols)
                    model, likelihood, train_metrics, test_metrics, train_preds, test_preds = gp_models(
                        trainX,
                        trainy,
                        testX,
                        testy,
                        kernel,
                        n_iterations=300,
                        n_samples=256,
                        compute_uq=True,
                        printout=False,
                        random_state=random_state,
                    )

                    with open(os.path.join(pickled_model_path, f"{root_name}_{kernel}.pkl"), 'wb') as f: 
                        pickle.dump(model,f)
                    with open(os.path.join(pickled_model_path, f"{root_name}_{kernel}_likelihood.pkl"), 'wb') as f: 
                        pickle.dump(likelihood,f)
                
                    train_results = pd.DataFrame(train_metrics, index=[0])
                    train_results['model'] = f'{root_name}_{kernel}'
                    train_results['NEK'] = nek
                    train_results['feat_type'] = feat
                    train_results['strategy'] = samp
                    train_results['model_spec'] = kernel
                    train_results['modeling_type'] = 'GP'
                    train_results['set'] = 'holdout'
                    train_result_row = train_results.iloc[0][final_cols].to_list()
                    all_train_results.append(train_result_row)

                    test_results = pd.DataFrame(test_metrics, index=[0])
                    test_results['NEK'] = nek
                    test_results['model'] = f'{root_name}_{kernel}'
                    test_results['feat_type'] = feat
                    test_results['strategy'] = samp
                    test_results['model_spec'] = kernel
                    test_results['modeling_type'] = 'GP'
                    test_results['set'] = 'holdout'
                    test_result_row = test_results.iloc[0][final_cols].to_list()
                    all_test_results.append(test_result_row)

                    pd.DataFrame(train_preds).to_csv(os.path.join(results_path, f"{root_name}_GP_{kernel}_holdout_train.csv"), index=False)
                    pd.DataFrame(test_preds).to_csv(os.path.join(results_path, f"{root_name}_GP_{kernel}_holdout.csv"), index=False)

    all_test_results = pd.DataFrame(all_test_results, columns=final_cols)
    all_train_results = pd.DataFrame(all_train_results, columns=final_cols)
    all_test_results.to_csv(os.path.join(results_path, "all_GP_prod_holdout_results.csv"), index=False)   
    all_train_results.to_csv(os.path.join(results_path, "all_GP_prod_train_results.csv"), index=False)