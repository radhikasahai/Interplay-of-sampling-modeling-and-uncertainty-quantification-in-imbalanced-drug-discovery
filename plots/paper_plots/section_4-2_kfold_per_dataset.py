"""Per-dataset repeated stratified 5-fold CV metrics (SI Table S3).

Mean +/- SD over the 50 validation folds (10 repeats x 5 folds) for each dataset, feature set
and the 12 configurations of Sheet tab 4.2. The mean over datasets of these per-dataset means
reproduces tab 4.2. Writes paper_figs/tableS_kfold_per_dataset.csv.
"""
import pandas as pd

RESULTS = '../../paper_results'
METRICS = ['recall', 'specificity', 'balanced_accuracy', 'ROC_AUC', 'MCC', 'precision']
CONFIGS = [  # (strategy, model_spec, label) in tab 4.2 order
    ('ORIG', 'RF', 'ORIG RF'), ('ORIG', 'RF_W', 'ORIG RF-W'), ('ORIG', 'GP_M', 'ORIG GP-M'),
    ('ORIG', 'GP_RBF', 'ORIG GP-RBF'), ('SMOTE', 'RF', 'SMOTE RF'), ('SMOTE', 'GP_M', 'SMOTE GP-M'),
    ('SMOTE', 'GP_RBF', 'SMOTE GP-RBF'), ('UNDER', 'RF', 'UNDER RF'), ('UNDER', 'GP_M', 'UNDER GP-M'),
    ('UNDER', 'GP_RBF', 'UNDER GP-RBF'), ('ORIG', 'BRF', 'ORIG BRF'), ('ORIG', 'BRF_W', 'ORIG BRF-W'),
]
DATASETS = ['NEK2 binding', 'NEK3 binding', 'NEK5 binding', 'NEK9 binding', 'NEK2 inhibition', 'NEK9 inhibition']

folds = pd.concat([pd.read_csv(f'{RESULTS}/all_RF_kfold_val_results.csv'),
                   pd.read_csv(f'{RESULTS}/all_GP_kfold_val_results.csv')])
label = {(s, m): l for s, m, l in CONFIGS}
folds['config'] = [label.get(k) for k in zip(folds['strategy'], folds['model_spec'])]
folds = folds.dropna(subset=['config'])
folds['NEK'] = folds['NEK'].str.replace('_', ' ')

g = folds.groupby(['feat_type', 'NEK', 'config'])[METRICS]
out = g.mean().join(g.std(), lsuffix='_mean', rsuffix='_sd').join(g.size().rename('n_folds')).reset_index()
out['feat_type'] = pd.Categorical(out['feat_type'], ['MFP', 'MOE'])
out['NEK'] = pd.Categorical(out['NEK'], DATASETS)
out['config'] = pd.Categorical(out['config'], [l for _, _, l in CONFIGS])
out = out.sort_values(['feat_type', 'NEK', 'config'])
out.to_csv('paper_figs/tableS_kfold_per_dataset.csv', index=False)

# check against tab 4.2: mean +/- SD over datasets of the per-dataset means
check = out.groupby(['feat_type', 'config'], observed=True)[[f'{m}_mean' for m in METRICS]].agg(['mean', 'std'])
print(check.round(2).to_string())
