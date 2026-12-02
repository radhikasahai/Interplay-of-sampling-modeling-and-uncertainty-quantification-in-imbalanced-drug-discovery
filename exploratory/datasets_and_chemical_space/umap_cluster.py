from pathlib import Path
import sys
import logging

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'plots'))  # compound_diversity, dist_metrics, distance_distributions

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import AllChem, rdFingerprintGenerator
from sklearn.neighbors import NearestNeighbors
from rdkit.Chem.Scaffolds import MurckoScaffold 
import dist_metrics
import umap 
from compound_diversity import *
from distance_distributions import *


def umap_preds(results_df, X_df, remove_cols, ax=None):
    X_df = X_df.drop(columns=remove_cols)
    reducer = umap.UMAP(
        n_neighbors=30,
        min_dist=0.1,
        random_state=42
    )

    embedding = reducer.fit_transform(X_df)

    plot_df = results_df.copy()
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
    sns.scatterplot(
        data=plot_df,
        x="UMAP1",
        y="UMAP2",
        hue="prediction_type",
        palette=palette,
        s=50,
        alpha=0.85,
        ax=ax,
    )
    ax.set_xlabel('UMAP-1')
    ax.set_ylabel('UMAP-2')
    ax.set_title("UMAP MFP External Dataset Embedding colored by pred_type")
    ax.legend(frameon=True, fontsize=8)

    return plot_df, embedding


def umap_ADdist(results_df, X_df, remove_cols, ax=None):
    X_df = X_df.drop(columns=remove_cols)
    results_df["ADdist"] = results_df["ADdist"].round(3)
    conditions = [
        (results_df['ADdist'] >= 2),
        (results_df['ADdist'] >= 1.5) & (results_df['ADdist'] < 2),
        (results_df['ADdist'] >= 1) & (results_df['ADdist'] < 1.5),
        (results_df['ADdist'] >= 0.5) & (results_df['ADdist'] < 1),
        (results_df['ADdist'] < 0.5),
    ]
    choices = ['>=2', '1.5-2', '1-1.5', '.5-1', '<.5']

    results_df = results_df.copy()
    results_df['ADbucket'] = np.select(conditions, choices, default='na')

    reducer = umap.UMAP(
        n_neighbors=30,
        min_dist=0.1,
        random_state=42
    )

    embedding = reducer.fit_transform(X_df)

    plot_df = results_df.copy()
    plot_df["UMAP1"] = embedding[:, 0]
    plot_df["UMAP2"] = embedding[:, 1]
    print(plot_df["ADbucket"].value_counts())

    palette = {
        "<.5": "#2ca02c",
        ".5-1": "#1f77b4",
        "1-1.5": "#ff7f0e",
        "1.5-2": "#d62728",
        ">=2": '#82200D',
    }

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    color_order = ["<.5",".5-1","1-1.5","1.5-2",">=2"]
    sns.scatterplot(
        data=plot_df,
        x="UMAP1",
        y="UMAP2",
        hue="ADbucket",
        hue_order= color_order,
        palette="viridis",
        s=50,
        alpha=0.85,
        ax=ax,
    )
    ax.set_xlabel('UMAP-1')
    ax.set_ylabel('UMAP-2')
    ax.set_title("UMAP MFP External Dataset Embedding colored by ADdist buckets")
    ax.legend(title="ADI Bucket", frameon=True, fontsize=8)

    return plot_df, embedding

def umap_uq_buckets(results_df, X_df, remove_cols, prob_col="pred_prob_std_class1", ax=None):
    X_df = X_df.drop(columns=remove_cols)
    reducer = umap.UMAP(
        n_neighbors=30,
        min_dist=0.1,
        random_state=42
    )

    embedding = reducer.fit_transform(X_df)

    conditions = [
        (results_df[prob_col] >= 0.5),
        (results_df[prob_col] >= 0.4) & (results_df[prob_col] < 0.5),
        (results_df[prob_col] >= 0.3) & (results_df[prob_col] < 0.4),
        (results_df[prob_col] >= 0.2) & (results_df[prob_col] < 0.3),
        (results_df[prob_col] >= 0.1) & (results_df[prob_col] < 0.2),
        (results_df[prob_col] < 0.1),
    ]
    choices = ['>=.5', '.4-.5', '.3-.4', '.2-.3', '.1-.2', '<.1']

    plot_df = results_df.copy()
    plot_df['UQbucket'] = np.select(conditions, choices, default='na')
    plot_df["UMAP1"] = embedding[:, 0]
    plot_df["UMAP2"] = embedding[:, 1]
    
    palette = {
        "<.1": "#2ca02c",
        ".1-.2": "#1f77b4",
        ".2-.3": "#FFFF00",
        ".3-.4": "#ff7f0e",
        ".4-.5": "#d62728",
        ">=.5": '#82200D',
    }

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    
    sns.scatterplot(
        data=plot_df,
        x="UMAP1",
        y="UMAP2",
        hue="UQbucket",
        palette=palette,
        s=50,
        alpha=0.85,
        ax=ax,
    )
    ax.set_xlabel('UMAP-1')
    ax.set_ylabel('UMAP-2')
    ax.set_title("UMAP MFP External Dataset Embedding colored by UQ buckets")
    ax.legend(title="UQ bucket", frameon=True, fontsize=8)

    return plot_df, embedding

def get_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)

def umap_BM_scaffolds(extern_df, X_df, remove_cols, smiles_col, scaffold_fn,
                    scaffold_col="scaffold", ax=None, show_legend=False):
    extern_df = extern_df.copy()
    extern_df[scaffold_col] = extern_df[smiles_col].apply(scaffold_fn)

    X_df = X_df.drop(columns=remove_cols)
    reducer = umap.UMAP(
        n_neighbors=30,
        min_dist=0.1,
        random_state=42
    )

    embedding = reducer.fit_transform(X_df)

    plot_df = extern_df.copy()
    plot_df["UMAP1"] = embedding[:, 0]
    plot_df["UMAP2"] = embedding[:, 1]

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    sns.scatterplot(
        data=plot_df,
        x="UMAP1",
        y="UMAP2",
        hue=scaffold_col,
        palette="cubehelix",
        s=50,
        alpha=0.5,
        legend=show_legend,
        ax=ax,
    )
    ax.set_xlabel('UMAP-1')
    ax.set_ylabel('UMAP-2')
    ax.set_title("UMAP MFP External Dataset Embedding colored by Bemis Murcko clusters")
    if show_legend:
        ax.legend(frameon=True, fontsize=8)

    return plot_df, embedding

def umap_cluster_panels(
    results_df,
    X_df,
    remove_cols,
    extern_df,
    smiles_col,
    scaffold_fn,
    prob_col="pred_prob_std_class1",
    scaffold_col="scaffold",
    figsize=(14, 10),
    show_scaffold_legend=False,
    suptitle=None,
):
    """
    Run all 4 UMAP cluster-coloring functions and lay them out in a 2x2 grid.

    Parameters
    ----------
    results_df : pd.DataFrame
        Must contain 'prediction_type', 'ADdist', and `prob_col` columns.
    X_df : pd.DataFrame
        Feature matrix (e.g. fingerprints) aligned row-wise with results_df/extern_df.
        Used for umap_preds, umap_ADdist, and umap_uq_buckets (each gets its own copy
        so column drops don't affect the others).
    remove_cols : list
        Columns to drop from X_df before UMAP (id cols, labels, etc.).
    extern_df : pd.DataFrame
        Dataframe containing `smiles_col` for scaffold computation (umap_BM_cluster).
    smiles_col : str
        Column in extern_df with SMILES strings.
    scaffold_fn : callable
        Function to compute scaffold from a SMILES string (e.g. get_scaffold).
    prob_col : str
        Probability column in results_df for UQ bucketing.
    scaffold_col : str
        Name to store computed scaffolds under.
    figsize : tuple
        Overall figure size for the 2x2 grid.
    show_scaffold_legend : bool
        Whether to show the (often crowded) scaffold legend.

    Returns
    -------
    fig : matplotlib.figure.Figure
    results : dict
        Dict of {panel_name: (plot_df, embedding)} for each of the 4 panels.
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    if suptitle is not None:
        fig.text(
            0.02,
            0.5,
            suptitle,
            rotation=90,
            va="center",
            ha="center",
            fontsize=16,
            fontweight="bold",
        )

    preds_plot_df, preds_embedding = umap_preds(
        results_df, X_df.copy(), remove_cols, ax=axes[0, 0]
    )

    ad_plot_df, ad_embedding = umap_ADdist(
        results_df, X_df.copy(), remove_cols, ax=axes[0, 1]
    )

    uq_plot_df, uq_embedding = umap_uq_buckets(
        results_df, X_df.copy(), remove_cols, prob_col=prob_col, ax=axes[1, 0]
    )

    bm_plot_df, bm_embedding = umap_BM_scaffolds(
        extern_df,
        X_df.copy(),
        remove_cols,
        smiles_col,
        scaffold_fn,
        scaffold_col=scaffold_col,
        ax=axes[1, 1],
        show_legend=show_scaffold_legend,
    )
    
    fig.tight_layout(rect=(0.06, 0, 1, 1))
    
    results = {
        "preds": (preds_plot_df, preds_embedding),
        "ADdist": (ad_plot_df, ad_embedding),
        "UQbuckets": (uq_plot_df, uq_embedding),
        "BM_cluster": (bm_plot_df, bm_embedding),
    }

    return fig, results


if __name__== "__main__": 
    neks = ['NEK2_binding','NEK2_inhibition','NEK3_binding','NEK5_binding','NEK9_binding','NEK9_inhibition']
    datapath_external=str(REPO / 'datasets/0_external') + '/'
    samps =['ORIG','UNDER','SMOTE'] 
    results_path = str(REPO / 'results') + '/'
    remove_cols = ['NEK', 'compound_id', 'base_rdkit_smiles', 'active', 'subset'] 
    extern_remove_cols = ['NEK', 'compound_id', 'base_rdkit_smiles', 'active'] 
   # models = ['ORIG_RF','ORIG_RF_BalWeight','ORIG_Bstrp_Under_RF',
           #'ORIG_Bstrp_Under_RF_BalWeight','UNDER_RF','SMOTE_RF', 'ORIG_GP_matern',
           #'UNDER_RF_BalWeight','SMOTE_RF_BalWeight']
    #models = ['ORIG_RF','ORIG_Bstrp_Under_RF','UNDER_RF','SMOTE_RF', 'ORIG_GP_matern',
           #'UNDER_GP_matern','SMOTE_GP_matern']
    models = ["ORIG_RF", "ORIG_GP_matern"]
    all_panel_results = {}

    for nek in neks:
        extern_csv = f'{datapath_external}{nek}_MFP_external.csv'
        try:
            X_df_extern = pd.read_csv(extern_csv)
        except FileNotFoundError:
            print(f"[skip] external features not found: {extern_csv}")
            continue

        extern_df = X_df_extern.copy()
        extern_df['scaffold'] = extern_df['base_rdkit_smiles'].apply(get_scaffold)

        for model in models:
            results_csv = f'{results_path}{nek}_MFP_{model}_prod_external_preds.csv'
            try:
                results_df = pd.read_csv(results_csv)
            except FileNotFoundError:
                print(f"[skip] results not found: {results_csv}")
                continue

            fig, panel_results = umap_cluster_panels( results_df=results_df,
                X_df=X_df_extern,
                remove_cols=extern_remove_cols,
                extern_df=extern_df,
                smiles_col='base_rdkit_smiles',
                scaffold_fn=get_scaffold,
                suptitle=f"{nek}\n{model}",
            )
           
            #fig.savefig(f'{nek}{model}_umap_cluster_subplot.png', dpi=300, bbox_inches='tight')
            out_dir = Path(__file__).resolve().parent / 'outputs'; out_dir.mkdir(exist_ok=True)
            fig.savefig(out_dir / f'{nek}_{model}_umap_cluster_subplot.png', dpi=300)
         
            plt.close(fig)

            rf = pd.read_csv(f'{results_path}{nek}_MFP_UNDER_RF_prod_external_preds.csv')
            gp = pd.read_csv(f'{results_path}{nek}_MFP_UNDER_GP_matern_prod_external_preds.csv')

            print(
                nek,
                np.allclose(rf["ADdist"], gp["ADdist"]),
                np.max(np.abs(rf["ADdist"] - gp["ADdist"]))
            )
                



