code to create datasets --> splitings, feats, sampling - create_datasets.py (has fuctions and main to run)

code to train and test  all models and neks (kfold, holdout, nanobret) - (has fuctions and main to run)

notebook for prob model selction from kfold - prod_model_selection.ipynb
code to run plots and notebook to test

compare holdout and nanobret results - prod_model_analysis.ipynb
code to run plots and notebook to test

generate uq metics results dfs


--> USE LOCAL PATHS

## Questions for Amanda 
- line 108-110: resetting index okay? 
- line 191: 1024 vs 2048 bit features --> should we continue to use 2048 to reduce collisions? 
- line 49: when using stratified splitter: shuffle=True or False
- scaler: the scaler was built after seeing both train and test, adn we fit it on both. Is it okay
        - should we instead scale on the train and then apply that to the test
- create_mfp: should we validate smiles strings? or check for collisions?
- What to do about the DEPRECATION WARNING: please use MorganGenerator when creating the MPF feats - what version of python, rdkit, DeepChem, Sklearn, imbalencelearn
