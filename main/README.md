# Main 
## Step 1
Ensure that original data is contained in `datasets/0_original_data`

Run the following command to create the datasets: 
```
cd main
python create_datasets.py
```
## Step 2
After the datasets have been created, to run k-fold validation step, run the following command to create the k-fold splits as well as running the validation training step: 
```
python run_RF_kfold.py
python run_GP_kfold.py
```
## Step 3
To visualize data and select the best hyperparameters, XXXXX

## Step 4
To train production models, XXXXX

## Step 5
To visualize model performance and recreate figures in the papaer, XXXXX

## Python scripts in this folder
### `create_datasets.py`: 
Pipieline to create datasets end-to-end: train/test/validation splits, featurization, sampling. It ocntains all the necessary code as well as a def main() to actually carry out the dataset creation and saving the resulting split, featurized, and sampled datasets 

### `RF_functions.py`: 
- Fit and predict on various RF models (Pass in a model with your specific params) to rf_models() and get the train adn test results. 
- Call rf_results() to a fitted model get a dataframe of results including recall, precision, accuracy, MCC, f1, etc. 

### `GP_functions.py`:


### `run_RF_kfold.py`: 
- Uses functions from RF_functions.py to run 10X Kfold validation on the holdout dataset 
- Main function  to train and test all models for all NEKs that returns csv called "all_RF_kfold_val_results.csv" to the results folder



## Future files to add: 
- run_GP_kfold.py
- run_prod_RF.py
- run_prod_GP.py
- model_analysis.ipynb: notebook for prob model selction from kfold and results plotting, comparison of results, and  generate uq metics results dfs



## Questions for Amanda 
- line 108-110: resetting index okay? --> concatting 3 datasets resetting each one not needed, jsut reset at the end
- line 191: 1024 vs 2048 bit features --> should we continue to use 2048 to reduce collisions?  yes 
- line 49: when using stratified splitter: shuffle=True or False keep it as True
- scaler: the scaler was built after seeing both train and test, adn we fit it on both. Is it okay yes 
        - should we instead scale on the train and then apply that to the test
- create_mfp: should we validate smiles strings? or check for collisions? 
- What to do about the DEPRECATION WARNING: please use MorganGenerator when creating the MPF feats - what version of python, rdkit, DeepChem, Sklearn, imbalancelearn
