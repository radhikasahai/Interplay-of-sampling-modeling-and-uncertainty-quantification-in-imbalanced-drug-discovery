# Gathering functions from notebooks into a module
# 20260226 AKP

from sklearn.metrics import pairwise_distances
from rdkit.DataStructs import ExplicitBitVect
from rdkit.Chem import AllChem
from rdkit import Chem
from scipy.spatial.distance import squareform
import logging
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import dist_metrics
import numpy as np
import scipy as sp
import sys


# ---------------------------------------------
# calc_AD_kmean_dist_new is adapted from AMPL code (calc_AD_kmean_dist).
# Same z-score applicability domain index (ADI): the mean distance of a compound to its
# k nearest training compounds, standardized against the same quantity for the
# training compounds themselves. A training compound's own zero self-distance is
# never one of its k neighbours. The score is a plain z-score: it is not clipped, so
# compounds closer to the training set than the typical training compound are negative.
# ---------------------------------------------
AD_DIST_METRICS = {'MFP': 'jaccard', 'MOE': 'euclidean'}


def ad_dist_metric(feat):
    """Distance used for the ADI of a feature type: Tanimoto (Jaccard) on the binary
    Morgan fingerprint, Euclidean on the scaled MOE descriptors."""
    try:
        return AD_DIST_METRICS[feat]
    except KeyError:
        raise ValueError(f"no ADI distance metric for feature type {feat!r}; expected one of {list(AD_DIST_METRICS)}")


def _prep_ad_matrix(X, dist_metric):
    X = np.asarray(X, dtype=float)
    if dist_metric == 'jaccard':
        if not np.isin(X, (0.0, 1.0)).all():
            raise ValueError("jaccard ADI needs binary (0/1) fingerprint matrices")
        return X.astype(bool)
    return X


def calc_AD_kmean_dist_new(train_dset, pred_dset, k, train_dset_pair_distance=None, dist_metric="euclidean",
                           exclude_self=False):
    """
    Z-score applicability domain index (ADI) of each row of pred_dset relative to train_dset.
    Uses the distance to the k nearest neighbours in train_dset: dist_metric='jaccard' for
    binary Morgan fingerprints (Tanimoto distance, asserts the matrices are 0/1) or
    'euclidean' for scaled MOE descriptors (see ad_dist_metric). The z-score is not clipped.
    train_dset and pred_dset should be in 2D numpy array format where each row is a compound.

    exclude_self: set True when pred_dset is train_dset (scoring the training compounds
    themselves) so each row's zero distance to itself is not counted as a neighbour.
    Other duplicate rows still count. Test and external sets use the default False.
    """
    train_dset = _prep_ad_matrix(train_dset, dist_metric)
    pred_dset = _prep_ad_matrix(pred_dset, dist_metric)
    if train_dset_pair_distance is None:
        # calculate the pairwise distance of training set
        train_dset_pair_distance = pairwise_distances(X=train_dset, metric=dist_metric)

    # reference distribution: mean distance to the k nearest *other* training compounds
    masked = np.array(train_dset_pair_distance, dtype=float)
    np.fill_diagonal(masked, np.inf)
    train_kmean_dis = np.mean(np.partition(masked, k - 1, axis=1)[:, :k], axis=1)
    mu, sd = sp.stats.norm.fit(train_kmean_dis)
    if sd == 0:
        raise ValueError("training k-nearest-neighbour distances have zero spread; ADI is undefined")

    # pairwise distance between pred and train set
    train_pred_dis = pairwise_distances(X=pred_dset, Y=train_dset, metric=dist_metric)
    if exclude_self:
        if train_pred_dis.shape[0] != train_pred_dis.shape[1]:
            raise ValueError("exclude_self=True needs pred_dset to be train_dset")
        np.fill_diagonal(train_pred_dis, np.inf)
    pred_km_dis = np.mean(np.partition(train_pred_dis, k - 1, axis=1)[:, :k], axis=1)
    pred_kmean_dis_score = (pred_km_dis - mu) / sd
    return pred_kmean_dis_score, list(train_kmean_dis), train_dset_pair_distance


# method to translate ecfp fingerprints in DF back to bitvectors
def df_to_bitvect(df):
    bitvects = []
    for _, row in df.iterrows():
        bit_string = ''.join(row.astype(str))
        bitvect = ExplicitBitVect(len(bit_string))
        for i, bit in enumerate(bit_string):
            if bit == '1':
                bitvect.SetBit(i)
        bitvects.append(bitvect)
    return bitvects


# ---------------------------------------------
# calc_dist_smiles is taken directly from AMPL
# ----------------------------------------------
def calc_dist_smiles(feat_type, dist_met, smiles_arr1, smiles_arr2=None, calc_type='nearest', num_nearest=1, **metric_kwargs):
    """Returns an array of distances between compounds given as SMILES strings, either between all pairs of compounds in a
    single dataset or between two datasets.

    Args:
        feat_type (str): How the data is to be featurized, if dist_met is not 'mcs'. The only option supported currently is 'ECFP'.

        dist_met (str): What distance metric to use. Current options include 'tanimoto' and 'mcs'.

        smiles_arr1 (list): First list of SMILES strings.

        smiles_arr2 (list): Optional, second list of SMILES strings. Can have only 1 member if wanting compound to
        matrix comparison.

        calc_type (str): Type of summarization to perform on rows of distance matrix. See function calc_summary for options.

        num_nearest (int): Additional parameter for calc_types nearest, nth_nearest and avg_n_nearest.

        metric_kwargs: Additional arguments to be passed to functions that calculate metrics.

    Returns:
        dists: vector or array of distances

    Todo:
        Provide an option to compute distances based on descriptor values.

        Allow other metrics for ECFP features, as in calc_dist_diskdataset().

    """
    within_dset = False
    if feat_type in ['ECFP','ecfp'] and dist_met=='tanimoto':
        mols1 = [Chem.MolFromSmiles(s) for s in smiles_arr1]
        fprints1 = [AllChem.GetMorganFingerprintAsBitVect(mol, 2, 1024) for mol in mols1]
        if smiles_arr2 is not None:
            if len(smiles_arr2) == 1:
                cpd_mol = Chem.MolFromSmiles(smiles_arr2[0])
                cpd_fprint = AllChem.GetMorganFingerprintAsBitVect(cpd_mol, 2, 1024)
                # Vector of distances
                return calc_summary(dist_metrics.tanimoto_single(cpd_fprint, fprints1)[0], calc_type, 
                                    num_nearest, within_dset)
            else:
                mols2 = [Chem.MolFromSmiles(s) for s in smiles_arr2]
                fprints2 = [AllChem.GetMorganFingerprintAsBitVect(mol, 2, 1024) for mol in mols2]
        else:
            fprints2 = None
            within_dset = True
        return calc_summary(dist_metrics.tanimoto(fprints1, fprints2), calc_type, num_nearest, within_dset)
        
    elif dist_met == 'mcs':
        mols1 = [Chem.MolFromSmiles(s) for s in smiles_arr1]
        n_atms = [mol.GetNumAtoms() for mol in mols1]
        if smiles_arr2 is not None:
            if len(smiles_arr2) == 1:
                cpd_mol = Chem.MolFromSmiles(smiles_arr2[0])
                # Vector of distances
                return calc_summary(dist_metrics.mcs_single(
                    cpd_mol, mols1, n_atms)[0], calc_type, num_nearest, within_dset)
            else:
                mols2 = [Chem.MolFromSmiles(s) for s in smiles_arr2]
        else:
            mols2 = None
        return calc_summary(dist_metrics.mcs(mols1, mols2), calc_type, num_nearest, within_dset=True)
    
    elif feat_type in ['descriptors', 'moe']:
        raise ValueError("Descriptor features are not currently supported by calc_dist_smiles().")


# ---------------------------------------------
# calc_summary is taken directly from AMPL
# ---------------------------------------------
def calc_summary(dist_arr, calc_type, num_nearest=1, within_dset=False):
    """Returns a summary of the distances in dist_arr, depending on calc_type.

    Args:
        dist_arr: (np.array): Either a 2D distance matrix, or a 1D condensed distance matrix (flattened upper triangle).

        calc_type (str): The type of summary values to return:

            all:            The distance matrix itself

            nearest:        The distances to the num_nearest nearest neighbors of each compound (except compound itself)

            nth_nearest:    The distance to the num_nearest'th nearest neighbor

            avg_n_nearest:  The average of the num_nearest nearest neighbor distances

            farthest:       The distance to the farthest neighbor

            avg:            The average of all distances for each compound

        num_nearest (int):  Additional parameter for calc_types nearest, nth_nearest and avg_n_nearest.

        within_dset (bool): True if input distances are between compounds in the same dataset.
        
    Returns:
        dists (np.array):  A numpy array of distances. For calc_type 'nearest' with num_nearest > 1, this is a 2D array
        with a row for each compound; otherwise it is a 1D array.
    """

    if calc_type == 'all':
        return dist_arr

    if len(dist_arr.shape) == 1:
        dist_mat = squareform(dist_arr)
    else:
        dist_mat = dist_arr

    if calc_type == 'farthest':
        return dist_mat.max(axis=1)
    if calc_type == 'avg':
        return dist_mat.mean(axis=1)
    if calc_type == 'nearest':
        nn_dist = np.sort(dist_mat)
        if within_dset:
            # Exclude the zero distances between each compound and itself. But don't exclude
            # zero distances between different compounds!
            nn_dist = nn_dist[:,1:(num_nearest+1)]
        else:
            nn_dist = nn_dist[:,:num_nearest]
        if num_nearest == 1:
            return nn_dist[:,0]
        else:
            return nn_dist

    if calc_type == 'nth_nearest':
        nn_dist = np.sort(dist_mat)
        if within_dset:
            return nn_dist[:,num_nearest]
        else:
            return nn_dist[:,num_nearest-1]

    if calc_type == 'avg_n_nearest':
        if within_dset:
            return np.sort(dist_mat)[:,1:(num_nearest+1)].mean(axis=1)
        else:
            return np.sort(dist_mat)[:,:num_nearest].mean(axis=1)

    else:
        print("calc_type %s is not valid" % calc_type)
        sys.exit(1)


# ---------------------------------------------
# plot_tani_dist_distr is adapted from AMPL code
# it works on SMOTE-generated feature vectors if featurized=True
# otherwise you can submit SMILES strings and the function will calculate ECFP fingerprints on the fly
# ---------------------------------------------
def plot_tani_dist_distr(df, smiles_col, df_name, radius=2, featurized=False, subset_col='subset', subsets=False, ref_subset='train', plot_width=6, ndist_max=None, **metric_kwargs):
    """Generate a density plot showing the distribution of nearest neighbor distances between
    ecfp feature vectors, using the Tanimoto metric. Optionally split by subset.
    Args:
        df (DataFrame): A data frame containing, at minimum, a column of SMILES strings.
        smiles_col (str): Name of the column containing SMILES strings.
        df_name (str): Name for the dataset, to be used in the plot title.
        radius (int): Radius parameter used to calculate ECFP fingerprints. The default is 2, meaning that ECFP4 fingerprints are calculated.
        featurized (bool): If True, the input data frame contains precomputed features. If False, features are calculated on the fly.
        subset_col (str): Name of the column containing subset names.
        subsets (bool): If True, distances are only calculated for compounds not in the reference subset, and the distances computed are to the nearest neighbors in the reference subset.
        ref_subset (str): Reference subset for nearest-neighbor distances, if `subsets` is True.
        plot_width (float): Plot width in inches.
        ndist_max (int): Not used, included only for backward compatibility.
        metric_kwargs: Additional arguments to pass to metric. Not used, included only for backward compatibility.
    Returns:
        dist (DataFrame): Table of individual nearest-neighbor Tanimoto distance values. If subsets is True,
        the table will include a column indicating the subset each compound belongs to.
    """
    log = logging.getLogger('ATOM')
    
    num_cmpds = len(df)
    if num_cmpds > 50000:
        log.warning("Dataset has %d compounds, too big to calculate distance matrix" % num_cmpds)
        return

    if subsets and subset_col not in df.columns:
        log.warning(f"{subset_col} column not found. Calculating total tanimoto distances instead.")
        subsets=False
    feat_type = 'ecfp'
    dist_metric = 'tanimoto'
    calc_type='nearest'
    num_nearest=1
    if not subsets:
        smiles_arr1 = df[smiles_col].values
        if not featurized:
            dists=calc_dist_smiles(feat_type, dist_metric, smiles_arr1, calc_type=calc_type, num_nearest=num_nearest)
        else:
            fprints1_df = df[[col for col in df.columns if 'ecfp' in col]]
            fprints1=df_to_bitvect(fprints1_df)
            fprints2 = None
            within_dset = True
            dists=calc_summary(dist_metrics.tanimoto(fprints1, fprints2), calc_type, num_nearest, within_dset)
            
        # flatten dists
        dists = dists.flatten()
        subs=['all']*len(dists)
        dists=pd.DataFrame(zip(dists,subs), columns=['dist','subset'])
    elif subsets:
        dists=pd.DataFrame([], columns=['dist','subset'])
        for subs in df[subset_col].unique():
            if subs==ref_subset:
                continue
            if not featurized:
                smiles_arr1 = df.loc[df[subset_col]==ref_subset, smiles_col].values
                smiles_arr2 = df.loc[df[subset_col]==subs, smiles_col].values
                diststmp = calc_dist_smiles(feat_type, dist_metric, smiles_arr2, smiles_arr2=smiles_arr1, calc_type=calc_type, num_nearest=num_nearest)
            else:
                fprints1_df=df.loc[df['subset']==ref_subset, [col for col in df.columns if 'ecfp' in col]]
                fprints2_df=df.loc[df['subset']==subs, [col for col in df.columns if 'ecfp' in col]]
                print(subs)
                
                fprints1=df_to_bitvect(fprints1_df)
                fprints2=df_to_bitvect(fprints2_df)
                

                within_dset=False
                diststmp=calc_summary(dist_metrics.tanimoto(fprints1, fprints2), calc_type, num_nearest, within_dset)
    
            # flatten dists
            diststmp = diststmp.flatten()
    
            substmp=[subs]*len(diststmp)
            diststmp = pd.DataFrame(zip(diststmp,substmp), columns=['dist',subset_col])
            dists=pd.concat([dists,diststmp])

    
    dists=dists.reset_index(drop=True)
    fig, ax = plt.subplots(1, figsize=(plot_width, plot_width), dpi=300)
    sns.kdeplot(data=dists[dists.subset!=ref_subset], x='dist', hue=subset_col, legend=True, common_norm=False, common_grid=False, fill=False, ax=ax)
    ax.set_xlabel('%s distance' % dist_metric)
    ax.set_ylabel('Density')

    if not subsets:
        ax.set_title("%s dataset\nDistribution of %s nearest neighbor distances between %s feature vectors" % (
                      df_name, dist_metric, feat_type))
    else: 
        ax.set_title(f"{df_name}: Distribution of {dist_metric} distances\nbetween {feat_type} feature vectors from non-{ref_subset.upper()} subsets\nto their nearest neighbors in the {ref_subset.upper()} subset")
    return dists, fig, ax

