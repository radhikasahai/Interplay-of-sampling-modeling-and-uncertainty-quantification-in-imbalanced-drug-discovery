from pathlib import Path
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import AllChem, rdFingerprintGenerator
from sklearn.neighbors import NearestNeighbors
from rdkit.Chem.Scaffolds import MurckoScaffold 
import dist_metrics
import umap as umap_lib
from compound_diversity import *
from distance_distributions import *

def umap_preds(results_df, X_df, remove_cols, ax=None):
    X_df=X_df.drop(columns=remove_cols)
    reducer = umap.UMAP(
        n_neighbors=30,
        min_dist=0.1,
        random_state=42
    )

    embedding = reducer.fit_transform(X_df)

    plot_df =results_df.copy()
    plot_df["UMAP1"] = embedding[:, 0]
    plot_df["UMAP2"] = embedding[:, 1]

    palette = {
        "TP": "#2ca02c",
        "TN": "#1f77b4",
        "FN": "#d62728",
        "FP": "#ff7f0e",
    }

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(
        data=plot_df,
        x="UMAP1",
        y="UMAP2",
        hue="prediction_type",
        palette=palette,
        s=50,
        alpha=0.85
    )
    ax.legend(frameon=True, fontsize=8)
    ax.set_xlabel('UMAP-1')
    ax.set_ylabel('UMAP-2')
    ax.set_title(f"UMAP MFP External Dataset Embedding colored by pred_type")
    ax.legend(frameon=True, fontsize=8)

def umap_ADdist(results_df, X_df,remove_cols, ax=None): 
    X_df_extern=X_df_extern.drop(columns=extern_remove_cols)

    conditions = [
        (results_df['ADdist'] >= 2),
        (results_df['ADdist'] >=1.5) & (results_df['ADdist'] <2),
        (results_df['ADdist'] >=1) & (results_df['ADdist'] <1.5),
        (results_df['ADdist'] >=.5) & (results_df['ADdist'] <1),
        (results_df['ADdist'] < .5)
    ]

    choices = ['>=2', '1.5-2', '1-1.5', '.5-1','<.5']

    # Add 'Grade' column (the last argument is the default if no conditions match)
    results_df['ADbucket'] = np.select(conditions, choices, default='na')

    reducer = umap.UMAP(
        n_neighbors=30,
        min_dist=0.1,
        random_state=42
    )

    embedding = reducer.fit_transform(X_df_extern)

    plot_df =results_df.copy()
    plot_df["UMAP1"] = embedding[:, 0]
    plot_df["UMAP2"] = embedding[:, 1]

    palette = {
        "<.5": "#2ca02c",
        ".5-1": "#1f77b4",
        "1-1.5": "#ff7f0e",
        "1.5-2": "#d62728",
        ">=2":'#82200D',
    }

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    ax.scatterplot(
        data=plot_df,
        x="UMAP1",
        y="UMAP2",
        hue="ADbucket",
        palette=palette,
        s=50,
        alpha=0.85
    )
    plt.title("UMAP MFP External Dataset Embedding colored by ADdist buckets")
    plt.legend(title="ADI Bucket ")
    ax.set_xlabel('UMAP-1')
    ax.set_ylabel('UMAP-2')
    ax.legend(frameon=True, fontsize=8)


def umap_UQ():
results_df = pd.read_csv('../results/NEK2_inhibition_MFP_SMOTE_RF_prod_external_preds.csv')# has pred types 
X_df_extern = pd.read_csv(f'../datasets/0_external/NEK2_inhibition_MFP_external.csv')
# has features (MFP after we drop id cols) 

X_df_extern=X_df_extern.drop(columns=extern_remove_cols)

conditions = [
    (results_df['pred_prob_std_class1'] >= .5),
    (results_df['pred_prob_std_class1'] >=.4) & (results_df['pred_prob_std_class1'] <.5),
    (results_df['pred_prob_std_class1'] >=.3) & (results_df['pred_prob_std_class1'] <.4),
    (results_df['pred_prob_std_class1'] >=.2) & (results_df['pred_prob_std_class1'] <.3),
    (results_df['pred_prob_std_class1'] >=.1) & (results_df['pred_prob_std_class1'] <.2),
    (results_df['pred_prob_std_class1'] < .1)
]

choices = ['>=.5', '.4-.5', '.3-.4', '.2-.3','.1-.2','<.1']

# Add 'Grade' column (the last argument is the default if no conditions match)
results_df['UQbucket'] = np.select(conditions, choices, default='na')

reducer = umap.UMAP(
    n_neighbors=30,
    min_dist=0.1,
    random_state=42
)

embedding = reducer.fit_transform(X_df_extern)

plot_df =results_df.copy()
plot_df["UMAP1"] = embedding[:, 0]
plot_df["UMAP2"] = embedding[:, 1]

palette = {
    "<.1": "#2ca02c",
    ".1-.2": "#1f77b4",
    ".2-.3": "#FFFF00",
    ".3-.4": "#ff7f0e",
    ".4-.5": "#d62728",
    ">=.5":'#82200D',
}

plt.figure(figsize=(9, 7))
sns.scatterplot(
    data=plot_df,
    x="UMAP1",
    y="UMAP2",
    hue="UQbucket",
    palette=palette,
    s=50,
    alpha=0.85
)
plt.title("UMAP MFP External Dataset Embedding colored by UQ buckets")
plt.legend(title="UQ bucket")
plt.tight_layout()
plt.show()





def get_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)

def umap_BM_cluster():


def plot_umap_panels():

if __name__== "__main__": 
    neks = ['NEK2_binding','NEK2_inhibition','NEK3_binding','NEK5_binding','NEK9_binding','NEK9_inhibition']
    datapath='../datasets/'
    samps =['ORIG','UNDER','SMOTE'] 
    results_path = '../results/'
    remove_cols = ['NEK', 'compound_id', 'base_rdkit_smiles', 'active', 'subset'] 
    extern_remove_cols = ['NEK', 'compound_id', 'base_rdkit_smiles', 'active'] 
    models = ['ORIG_RF','ORIG_RF_BalWeight','ORIG_Bstrp_Under_RF',
           'ORIG_Bstrp_Under_RF_BalWeight','UNDER_RF','SMOTE_RF', 'ORIG_GP_matern',
           'UNDER_RF_BalWeight','SMOTE_RF_BalWeight']
    
