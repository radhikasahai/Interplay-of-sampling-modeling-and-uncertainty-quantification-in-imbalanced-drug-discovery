from create_datasets import *
# create kfold datasets (use 80% train and sample from 4 folds
# at a time and leave 1 for validation)
# train Rf models for validation
## 
# repeat for kfold calling 80% train adn loop through folds
for nek in neks: 
    scaled_df = pd.read_csv(nek_df) 
    df = scaled_df[training data only]
    folded_df = create_kfolds(df)
    for fold in range(5):
        test_fold=fold
        folded_df["subset"] = df["fold"].apply(lambda x: "test" if x == test_fold else "train")
        for samp in ['SMOTE', 'UNDER']: 
            smote_df = over_sample(folded_df) and save csv to datasets dir 
            under_df = under_sample(folded_df) and save csv to datasets dir 


code to run rf models .. 
