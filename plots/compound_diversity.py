# compound_diversity.py
# Compound diversity analysis for NEK datasets
# 20260602 AKP - converted from Compound_Diversity_Analysis.ipynb

from pathlib import Path
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import AllChem, rdFingerprintGenerator
from sklearn.neighbors import NearestNeighbors

import dist_metrics

log = logging.getLogger('compound_diversity')

COLORS = ["#7682A4", "#6EC8BE", "#BE2369", "#FFC30F", "#694691", "#EB1E23", "#373C50", "#A7DDD8"]
ECFP_COLS = [f'ecfp2_2048_{x}' for x in range(2048)]

# ----------------------------------------------------------------------
# Helper: activity column name varies by assay
# ----------------------------------------------------------------------

def _activity_col(assay):
    return 'pct_inhibition' if assay == 'inhibition' else 'pct_binding'


# ----------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------

def load_combined_dataset(nek, assay, datasets_root, include_external=True):
    """Load and merge SMOTE MOE+MFP datasets, add UNDER indicator and SMOTE labels.

    Parameters
    ----------
    nek : str
        e.g. ``'NEK9'``
    assay : str
        ``'inhibition'`` or ``'binding'``
    datasets_root : str or Path
        Path to the ``datasets/`` directory.
    include_external : bool
        If True, append external (nanobret) hold-out test compounds from
        ``datasets/0_external/`` (the prepared ``{nek}_{assay}_MFP_external.csv``).

    Returns
    -------
    pd.DataFrame
        Combined dataset with MOE descriptors, ECFP fingerprint columns
        (``ecfp2_2048_0`` … ``ecfp2_2048_2047``), ``under`` indicator, and
        ``active_smote`` label column.
    """
    datasets_root = Path(datasets_root)
    act_col = _activity_col(assay)

    moe = pd.read_csv(datasets_root / 'SMOTE' / f'{nek}_{assay}_MOE_SMOTE.csv')
    mfp = pd.read_csv(datasets_root / 'SMOTE' / f'{nek}_{assay}_MFP_SMOTE.csv')

    # MFP files store fingerprint bits as unnamed integer columns (0..2047)
    # mfp.columns = ['NEK', 'compound_id', 'base_rdkit_smiles', act_col, 'active', 'subset'] + ECFP_COLS
    mfp.columns = ['NEK', 'compound_id', 'base_rdkit_smiles', 'active', 'subset'] + ECFP_COLS

    merge_cols = ['NEK', 'base_rdkit_smiles', 'compound_id', 'subset', 'active']
    df = moe.merge(mfp, how='outer', on=merge_cols)

    # Drop duplicated activity column introduced by the merge
    # for suffix in ('_x', '_y'):
    #     dup = f'{act_col}{suffix}'
    #     if dup in df.columns:
    #         keep = f'{act_col}_x'
    #         if keep in df.columns:
    #             df = df.drop(columns=[f'{act_col}_y']).rename(columns={keep: act_col})
    #         break

    # Outer merge promotes integer ECFP columns to float64; restore int dtype.
    # copy() defragments the highly-columnar DataFrame after the merge.
    ecfp_present = [c for c in ECFP_COLS if c in df.columns]
    if ecfp_present:
        df[ecfp_present] = df[ecfp_present].fillna(0).astype(int)
    df = df.copy()

    # UNDER indicator
    under_path = datasets_root / 'UNDER' / f'{nek}_{assay}_MFP_UNDER.csv'
    if under_path.exists():
        under = pd.read_csv(under_path)
        df['under'] = df['base_rdkit_smiles'].isin(under['base_rdkit_smiles']).astype(int)
    else:
        df['under'] = 0
        log.warning("UNDER dataset not found: %s", under_path)

    # active_smote: distinguishes real actives, real inactives, and SMOTE synthetics
    df['active_smote'] = df['active'].copy().astype(object)
    df.loc[df['base_rdkit_smiles'] == 'synthetic_SMOTE', 'active_smote'] = 'active_smote'
    df['active_smote'] = np.where(df['active_smote'] == 1, 'active', df['active_smote'])
    df['active_smote'] = np.where(df['active_smote'] == 0, 'inactive', df['active_smote'])

    # Reassign SMOTE synthetics to their own subset so downstream code can filter them
    df.loc[df['active_smote'] == 'active_smote', 'subset'] = 'smote'

    if include_external:
        ext = _load_external(nek, assay, datasets_root)
        if ext is not None:
            ext = ext[~ext['base_rdkit_smiles'].isin(df['base_rdkit_smiles'])].copy()
            df = pd.concat([df, ext], ignore_index=True)

    return df


def _load_external(nek, assay, datasets_root):
    """Load external (nanobret) test compounds for a given NEK/assay.

    Compounds and labels come from the prepared ``{nek}_{assay}_MFP_external.csv``
    written by prep_external.py, i.e. exactly the set the models are scored on.
    Generates ECFP fingerprints on the fly. MOE descriptors are joined from
    ``20260306_round1_final_pIC50s_for_ML_with_moe_descriptors.csv`` when available.

    Returns None if the prepared external file is absent.
    """
    ext_dir = Path(datasets_root) / '0_external'
    ext_path = ext_dir / f'{nek}_{assay}_MFP_external.csv'
    nanobret_moe_path = ext_dir / '20260306_round1_final_pIC50s_for_ML_with_moe_descriptors.csv'

    if not ext_path.exists():
        log.info("External data not found: %s", ext_path)
        return None

    nb = pd.read_csv(ext_path, usecols=['compound_id', 'base_rdkit_smiles', 'active'])
    nb['subset'] = 'external'

    # Merge MOE descriptors if available; drop pIC50 columns that would clash
    if nanobret_moe_path.exists():
        nbmoe = pd.read_csv(nanobret_moe_path)
        pic50_cols = [c for c in nbmoe.columns if c.endswith('_mean_pIC50')]
        nbmoe = nbmoe.drop(columns=pic50_cols)
        nb = nb.merge(nbmoe, on=['compound_id', 'base_rdkit_smiles'], how='left')

    # Generate ECFP2 (Morgan r=2) fingerprints
    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mols = [Chem.MolFromSmiles(s) for s in nb['base_rdkit_smiles']]
    fps = [morgan_gen.GetFingerprint(m) if m is not None else None for m in mols]
    valid_idx = [i for i, fp in enumerate(fps) if fp is not None]
    nb = nb.iloc[valid_idx].reset_index(drop=True)
    fp_arr = np.array([fps[i] for i in valid_idx])
    fp_df = pd.DataFrame(fp_arr, columns=ECFP_COLS, index=nb.index)
    nb = nb.join(fp_df)

    nb['NEK'] = f'{nek}_{assay}'
    nb['under'] = 0
    nb['active_smote'] = np.where(nb['active'] == 1, 'active', 'inactive')

    return nb


# ----------------------------------------------------------------------
# ECFP array helpers
# ----------------------------------------------------------------------

def ecfp_array(df):
    """Return numpy array of ECFP columns from *df*."""
    return np.array(df[ECFP_COLS])


def fit_nn_jaccard(X_ref, n_neighbors=1):
    """Build a kNN index using Jaccard distance for binary ECFP arrays."""
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric='jaccard', n_jobs=-1)
    nn.fit(X_ref)
    return nn


# ----------------------------------------------------------------------
# UMAP panel plots
# ----------------------------------------------------------------------

def plot_panel_A_umap_train_test(X_train, y_train, X_test, y_test=None,
                                  n_neighbors=15, min_dist=0.1, random_state=42,
                                  title_prefix='', ax=None):
    """UMAP panel A: training set + test set.

    Fits UMAP on the training data and projects the test set into the same
    embedding space.

    Returns
    -------
    mapper : umap.UMAP
        Fitted UMAP object (reuse for panels B and D).
    emb_train : np.ndarray  shape (N_train, 2)
    emb_test : np.ndarray   shape (N_test, 2)
    """
    import umap as umap_lib
    mapper = umap_lib.UMAP(
        n_neighbors=n_neighbors, min_dist=min_dist,
        n_components=2, metric='jaccard', random_state=random_state,
    )
    emb_train = mapper.fit_transform(X_train)
    emb_test = mapper.transform(X_test)

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    train_neg = y_train == 0
    train_pos = y_train == 1
    ax.scatter(emb_train[train_neg, 0], emb_train[train_neg, 1],
               c='lightgray', s=10, alpha=0.7, label='Train inactives')
    ax.scatter(emb_train[train_pos, 0], emb_train[train_pos, 1],
               c=COLORS[2], s=10, alpha=0.7, label='Train actives')

    if y_test is None:
        ax.scatter(emb_test[:, 0], emb_test[:, 1],
                   c=COLORS[2], s=10, alpha=0.7, label='Test (all)')
    else:
        test_neg = y_test == 0
        test_pos = y_test == 1
        ax.scatter(emb_test[test_neg, 0], emb_test[test_neg, 1],
                   c=COLORS[0], s=10, alpha=0.7, label='Test inactives')
        ax.scatter(emb_test[test_pos, 0], emb_test[test_pos, 1],
                   c=COLORS[3], s=10, alpha=0.7, label='Test actives')

    ax.set_xlabel('UMAP-1')
    ax.set_ylabel('UMAP-2')
    ax.set_title(f'A: {title_prefix} UMAP — Train + Test')
    ax.legend(frameon=True, fontsize=8)
    return mapper, emb_train, emb_test


def plot_panel_B_umap_train_smote(mapper, X_train, y_train, X_smote,
                                   title_prefix='', ax=None):
    """UMAP panel B: training set + SMOTE positives.

    Reuses the ``mapper`` fitted in panel A.

    Returns
    -------
    emb_smote : np.ndarray  shape (N_smote, 2)
    """
    emb_train = mapper.transform(X_train)
    emb_smote = mapper.transform(X_smote)

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    train_neg = y_train == 0
    train_pos = y_train == 1
    ax.scatter(emb_train[train_neg, 0], emb_train[train_neg, 1],
               c='lightgray', s=10, alpha=0.7, label='Train inactives')
    ax.scatter(emb_train[train_pos, 0], emb_train[train_pos, 1],
               c=COLORS[0], s=10, alpha=0.7, label='Train actives')
    ax.scatter(emb_smote[:, 0], emb_smote[:, 1],
               c=COLORS[1], s=20, alpha=0.7, marker='x', label='SMOTE actives')

    ax.set_xlabel('UMAP-1')
    ax.set_ylabel('UMAP-2')
    ax.set_title(f'B: {title_prefix} UMAP — Train + SMOTE')
    ax.legend(frameon=True, fontsize=8)
    return emb_smote


def plot_panel_C_umap_undersampled(X_under, y_under,
                                    n_neighbors=15, min_dist=0.1, random_state=42,
                                    title_prefix='', ax=None):
    """UMAP panel C: undersampled training set (independent fit).

    Returns
    -------
    under_mapper : umap.UMAP
    emb_under : np.ndarray  shape (N_under, 2)
    """
    import umap as umap_lib
    under_mapper = umap_lib.UMAP(
        n_neighbors=n_neighbors, min_dist=min_dist,
        n_components=2, metric='jaccard', random_state=random_state,
    )
    emb_under = under_mapper.fit_transform(X_under)

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    under_neg = y_under == 0
    under_pos = y_under == 1
    ax.scatter(emb_under[under_neg, 0], emb_under[under_neg, 1],
               c='gray', s=10, alpha=0.7, label='Undersampled inactives')
    ax.scatter(emb_under[under_pos, 0], emb_under[under_pos, 1],
               c=COLORS[2], s=10, alpha=0.7, label='Undersampled actives')

    ax.set_xlabel('UMAP-1')
    ax.set_ylabel('UMAP-2')
    ax.set_title(f'C: {title_prefix} UMAP — Undersampled')
    ax.legend(frameon=True, fontsize=8)
    return under_mapper, emb_under


def plot_panel_D_umap_external(mapper, X_train, y_train, X_external, y_external,
                                title_prefix='', ax=None):
    """UMAP panel D: training set + external hold-out set.

    Reuses the ``mapper`` fitted in panel A.

    Returns
    -------
    emb_external : np.ndarray  shape (N_ext, 2)
    """
    emb_train = mapper.transform(X_train)
    emb_external = mapper.transform(X_external)

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    train_neg = y_train == 0
    train_pos = y_train == 1
    external_neg = y_external == 0
    external_pos = y_external == 1

    ax.scatter(emb_train[train_neg, 0], emb_train[train_neg, 1],
               c='lightgray', s=10, alpha=0.7, label='Train inactives')
    ax.scatter(emb_external[external_neg, 0], emb_external[external_neg, 1],
               c=COLORS[4], s=10, alpha=0.7, label='External inactives')
    ax.scatter(emb_external[external_pos, 0], emb_external[external_pos, 1],
               c=COLORS[3], s=10, alpha=0.7, label='External actives')
    ax.scatter(emb_train[train_pos, 0], emb_train[train_pos, 1],
               c=COLORS[2], s=10, alpha=0.7, label='Train actives')

    ax.set_xlabel('UMAP-1')
    ax.set_ylabel('UMAP-2')
    ax.set_title(f'D: {title_prefix} UMAP — Train + External')
    ax.legend(frameon=True, fontsize=8)
    return emb_external


def plot_umap_panels(nek, assay, df, n_neighbors=15, min_dist=0.1, random_state=42,
                     highlight_circles=None):
    """Generate the 4-panel UMAP figure for one NEK/assay dataset.

    Panels:
      A – train + test
      B – train + SMOTE positives
      C – undersampled training set (independent UMAP fit)
      D – train + external hold-out (skipped if no external rows)

    Parameters
    ----------
    nek, assay : str
        Used for panel titles.
    df : pd.DataFrame
        Combined dataset as returned by :func:`load_combined_dataset`.
        Must have ECFP columns and ``subset`` / ``under`` / ``active`` columns.
    n_neighbors, min_dist, random_state :
        UMAP hyperparameters.
    highlight_circles : list of dict, optional
        Each dict may have keys ``center`` (x, y), ``radius``, and optionally
        ``panels`` (list of axes indices, default all three of [0,1,3]).
        Draws reference circles on the specified panels.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : np.ndarray of Axes  shape (2, 2)
    nek2_out : pd.DataFrame
        *df* with UMAP coordinate columns appended (``UMAP-1``, ``UMAP-2``,
        ``UMAP-1-under``, ``UMAP-2-under``).
    """
    title_prefix = f'{nek} {assay}'
    nek2 = df.copy()
    fig, axes = plt.subplots(2, 2, figsize=(12, 12), dpi=300)

    # --- Extract arrays ---
    X_train = ecfp_array(nek2[nek2['subset'] == 'train'])
    y_train = np.array(nek2.loc[nek2['subset'] == 'train', 'active'])

    X_test = ecfp_array(nek2[nek2['subset'] == 'test'])
    y_test = np.array(nek2.loc[nek2['subset'] == 'test', 'active'])

    X_smote = ecfp_array(nek2[nek2['subset'] == 'smote'])

    X_under = ecfp_array(nek2[nek2['under'] == 1])
    y_under = np.array(nek2.loc[nek2['under'] == 1, 'active'])

    has_external = 'external' in nek2['subset'].values
    if has_external:
        X_external = ecfp_array(nek2[nek2['subset'] == 'external'])
        y_external = np.array(nek2.loc[nek2['subset'] == 'external', 'active'])

    # --- Panel A ---
    mapper, emb_train, emb_test = plot_panel_A_umap_train_test(
        X_train, y_train, X_test, y_test,
        n_neighbors=n_neighbors, min_dist=min_dist, random_state=random_state,
        title_prefix=title_prefix, ax=axes[0, 0],
    )
    nek2['UMAP-1'] = np.nan
    nek2['UMAP-2'] = np.nan
    nek2.loc[nek2['subset'] == 'train', 'UMAP-1'] = emb_train[:, 0]
    nek2.loc[nek2['subset'] == 'train', 'UMAP-2'] = emb_train[:, 1]
    nek2.loc[nek2['subset'] == 'test', 'UMAP-1'] = emb_test[:, 0]
    nek2.loc[nek2['subset'] == 'test', 'UMAP-2'] = emb_test[:, 1]

    # --- Panel B ---
    emb_smote = plot_panel_B_umap_train_smote(
        mapper, X_train, y_train, X_smote,
        title_prefix=title_prefix, ax=axes[0, 1],
    )
    nek2.loc[nek2['subset'] == 'smote', 'UMAP-1'] = emb_smote[:, 0]
    nek2.loc[nek2['subset'] == 'smote', 'UMAP-2'] = emb_smote[:, 1]

    # --- Panel C ---
    nek2['UMAP-1-under'] = np.nan
    nek2['UMAP-2-under'] = np.nan
    _, emb_under = plot_panel_C_umap_undersampled(
        X_under, y_under,
        n_neighbors=n_neighbors, min_dist=min_dist, random_state=random_state,
        title_prefix=title_prefix, ax=axes[1, 0],
    )
    nek2.loc[nek2['under'] == 1, 'UMAP-1-under'] = emb_under[:, 0]
    nek2.loc[nek2['under'] == 1, 'UMAP-2-under'] = emb_under[:, 1]

    # --- Panel D ---
    if has_external:
        emb_external = plot_panel_D_umap_external(
            mapper, X_train, y_train, X_external, y_external,
            title_prefix=title_prefix, ax=axes[1, 1],
        )
        nek2.loc[nek2['subset'] == 'external', 'UMAP-1'] = emb_external[:, 0]
        nek2.loc[nek2['subset'] == 'external', 'UMAP-2'] = emb_external[:, 1]
    else:
        axes[1, 1].set_visible(False)

    # --- Optional reference circles ---
    if highlight_circles:
        for circ in highlight_circles:
            center = circ['center']
            radius = circ['radius']
            panel_indices = circ.get('panels', [0, 1, 3])
            panel_map = {0: axes[0, 0], 1: axes[0, 1], 2: axes[1, 0], 3: axes[1, 1]}
            for pi in panel_indices:
                panel_map[pi].add_patch(
                    plt.Circle(center, radius=radius, fill=False,
                                edgecolor='blue', linewidth=1.5)
                )

    plt.tight_layout()
    return fig, axes, nek2


# ----------------------------------------------------------------------
# Coverage and alignment metrics
# ----------------------------------------------------------------------

def compute_coverage_and_alignment_metrics(X_train, y_train, X_test,
                                            X_smote=None, X_external=None,
                                            n_neighbors=5):
    """Compute nearest-neighbour coverage and class-alignment metrics in ECFP space.

    Parameters
    ----------
    X_train : np.ndarray  (N_train, 2048)
    y_train : np.ndarray  (N_train,)  binary labels
    X_test : np.ndarray   (N_test, 2048)
    X_smote : np.ndarray or None  (N_smote, 2048)  SMOTE positive fingerprints
    X_external : np.ndarray or None  (N_ext, 2048)
    n_neighbors : int  not used in current calculations (kept for API compatibility)

    Returns
    -------
    dict with keys:

    ``d_train_train``
        Nearest-other-neighbor distance for each training compound.
    ``d_test_train``
        Distance from each test compound to its nearest training compound.
    ``d_ext_train``
        Distance from each external compound to its nearest training compound
        (None if *X_external* is None).
    ``d_test_pos_real``
        Distance from each test compound to nearest real positive in training.
    ``d_test_pos_real_smote``
        Same but including SMOTE positives (None if *X_smote* is None).
    ``d_ext_pos_real``
        Distance from each external compound to nearest real positive (None
        if *X_external* is None).
    ``d_ext_pos_real_smote``
        Same but including SMOTE (None if either is None).
    ``delta_real``
        Per-real-positive: (dist to nearest neg) − (dist to nearest pos).
        Positive means closer to positives than negatives.
    ``delta_smote``
        Same for SMOTE positives (None if *X_smote* is None).
    """
    # 1. Train–train nearest *other* neighbour
    nn_train_2 = fit_nn_jaccard(X_train, n_neighbors=2)
    dist_tt, _ = nn_train_2.kneighbors(X=None, return_distance=True)
    d_train_train = dist_tt[:, 0]

    # 2. Test–train and external–train
    nn_train_1 = fit_nn_jaccard(X_train, n_neighbors=1)
    d_test_train = nn_train_1.kneighbors(X_test, return_distance=True)[0][:, 0]
    d_ext_train = None
    if X_external is not None:
        d_ext_train = nn_train_1.kneighbors(X_external, return_distance=True)[0][:, 0]

    # 3. Test and external coverage by positives
    X_pos_real = X_train[y_train == 1]
    nn_pos_real = fit_nn_jaccard(X_pos_real, n_neighbors=1)

    d_test_pos_real = nn_pos_real.kneighbors(X_test, return_distance=True)[0][:, 0]
    d_ext_pos_real = None
    if X_external is not None:
        d_ext_pos_real = nn_pos_real.kneighbors(X_external, return_distance=True)[0][:, 0]

    d_test_pos_real_smote = None
    d_ext_pos_real_smote = None
    if X_smote is not None and len(X_smote) > 0:
        X_pos_all = np.vstack([X_pos_real, X_smote])
        nn_pos_all = fit_nn_jaccard(X_pos_all, n_neighbors=1)
        d_test_pos_real_smote = nn_pos_all.kneighbors(X_test, return_distance=True)[0][:, 0]
        if X_external is not None:
            d_ext_pos_real_smote = nn_pos_all.kneighbors(X_external, return_distance=True)[0][:, 0]

    # 4. Class-alignment: delta = d(neg) − d(pos) for real and SMOTE positives
    X_neg_real = X_train[y_train == 0]
    nn_neg = fit_nn_jaccard(X_neg_real, n_neighbors=1)

    d_rp_pos = nn_pos_real.kneighbors(X_pos_real, return_distance=True)[0][:, 0]
    d_rp_neg = nn_neg.kneighbors(X_pos_real, return_distance=True)[0][:, 0]
    delta_real = d_rp_neg - d_rp_pos

    delta_smote = None
    if X_smote is not None and len(X_smote) > 0:
        d_sm_pos = nn_pos_real.kneighbors(X_smote, return_distance=True)[0][:, 0]
        d_sm_neg = nn_neg.kneighbors(X_smote, return_distance=True)[0][:, 0]
        delta_smote = d_sm_neg - d_sm_pos

    return {
        'd_train_train': d_train_train,
        'd_test_train': d_test_train,
        'd_ext_train': d_ext_train,
        'd_test_pos_real': d_test_pos_real,
        'd_test_pos_real_smote': d_test_pos_real_smote,
        'd_ext_pos_real': d_ext_pos_real,
        'd_ext_pos_real_smote': d_ext_pos_real_smote,
        'delta_real': delta_real,
        'delta_smote': delta_smote,
    }


# ----------------------------------------------------------------------
# Metric histogram plots
# ----------------------------------------------------------------------

def plot_pos_dist_histograms(metrics, title_prefix='', ax=None):
    """Histogram of test/external distances to nearest real vs real+SMOTE positive."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4), dpi=300)
    bins = np.linspace(-0.1, 1.0, 23)
    labels = []
    for key, lbl in [
        ('d_test_pos_real',       'Test → Real Pos'),
        ('d_test_pos_real_smote', 'Test → Real+SMOTE Pos'),
        ('d_ext_pos_real',        'Ext → Real Pos'),
        ('d_ext_pos_real_smote',  'Ext → Real+SMOTE Pos'),
    ]:
        if metrics.get(key) is not None:
            sns.histplot(metrics[key], stat='density', bins=bins, ax=ax)
            labels.append(f'{lbl} (mean {np.mean(metrics[key]):.2f})')
    ax.set_xlabel('Tanimoto Distance to Nearest Positive')
    ax.set_ylabel('Density')
    ax.set_title(f'{title_prefix} — Distance to Nearest Positive')
    ax.legend(labels, loc='upper left', fontsize=8)
    return ax


def plot_nn_dist_histograms(metrics, title_prefix='', ax=None):
    """Histogram of train–train, test–train, and external–train NN distances."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4), dpi=300)
    bins = np.linspace(0, 1.0, 21)
    labels = []
    for key, lbl in [
        ('d_train_train', 'Train–Train NN'),
        ('d_test_train',  'Test–Train NN'),
        ('d_ext_train',   'Ext–Train NN'),
    ]:
        if metrics.get(key) is not None:
            sns.histplot(metrics[key], stat='density', bins=bins, ax=ax)
            labels.append(f'{lbl} (med {np.median(metrics[key]):.2f})')
    ax.set_xlabel('Tanimoto NN Distance')
    ax.set_ylabel('Density')
    ax.set_title(f'{title_prefix} — Train/Test/Ext Coverage')
    ax.legend(labels, loc='upper left', fontsize=8)
    return ax


def plot_delta_histograms(metrics, title_prefix='', ax=None):
    """Histogram of delta (d_neg − d_pos) for real vs SMOTE positives.

    Positive delta → compound is closer to positives than negatives.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4), dpi=300)
    bins = np.linspace(-0.2, 1.0, 25)
    labels = []
    for key, lbl, color in [
        ('delta_real',  'Real Actives',  COLORS[4]),
        ('delta_smote', 'SMOTE Actives', COLORS[5]),
    ]:
        if metrics.get(key) is not None:
            sns.histplot(metrics[key], stat='density', bins=bins, color=color, ax=ax)
            labels.append(f'{lbl} (mean {np.mean(metrics[key]):.2f})')
    ax.set_xlabel('Closer to Inactives  ←  →  Closer to Actives')
    ax.set_ylabel('Density')
    ax.set_title(f'{title_prefix} — Class Alignment of Actives')
    ax.legend(labels, loc='upper left', fontsize=8)
    return ax


# ----------------------------------------------------------------------
# Supervenn dataset overlap
# ----------------------------------------------------------------------

def plot_dataset_supervenn(datasets_root, nek_assay_combos=None,
                            external_dir=None, ax=None,
                            supervenn_kwargs=None):
    """Supervenn diagram showing SMILES overlap across NEK/assay datasets.

    Parameters
    ----------
    datasets_root : str or Path
        Path to the ``datasets/`` directory.
    nek_assay_combos : list of (str, str), optional
        List of ``(nek, assay)`` tuples to include.  Defaults to all six
        combinations: NEK2/NEK3/NEK5/NEK9 × binding + NEK2/NEK9 × inhibition.
    external_dir : str or Path, optional
        If provided, the external (nanobret) hold-out SMILES are plotted as an
        additional set (compounds not already present in any training/test set).
    ax : matplotlib.axes.Axes, optional
    supervenn_kwargs : dict, optional
        Extra keyword arguments forwarded to ``supervenn()``.

    Returns
    -------
    fig : matplotlib.figure.Figure
    smiles_sets : list of set
    labels : list of str
    """
    from supervenn import supervenn

    datasets_root = Path(datasets_root)

    if nek_assay_combos is None:
        nek_assay_combos = [
            ('NEK2', 'binding'), ('NEK2', 'inhibition'),
            ('NEK3', 'binding'),
            ('NEK5', 'binding'),
            ('NEK9', 'binding'), ('NEK9', 'inhibition'),
        ]

    smiles_sets = []
    labels = []

    # Collect external SMILES first so we can filter them: the scored external
    # set, i.e. the prepared {nek}_{assay}_MFP_external.csv files (prep_external.py)
    ext_smiles_all = set()
    if external_dir is not None:
        ext_dir = Path(external_dir)
        for nek, assay in nek_assay_combos:
            ext_path = ext_dir / f'{nek}_{assay}_MFP_external.csv'
            if ext_path.exists():
                ext = pd.read_csv(ext_path, usecols=['base_rdkit_smiles'])
                ext_smiles_all |= set(ext['base_rdkit_smiles'].dropna())

    # Collect per-dataset SMILES (train + test only, excluding SMOTE synthetics)
    all_dataset_smiles = set()
    for nek, assay in nek_assay_combos:
        orig_path = datasets_root / 'ORIG' / f'{nek}_{assay}_MOE_ORIG.csv'
        if not orig_path.exists():
            log.warning("ORIG dataset not found, skipping: %s", orig_path)
            continue
        try:
            ds = pd.read_csv(orig_path)
            ds = ds[ds['subset'].isin(['train', 'test'])]
            smi = set(ds['base_rdkit_smiles'].dropna())
            smiles_sets.append(smi)
            labels.append(f'{nek} {assay}')
            all_dataset_smiles |= smi
        except Exception as exc:
            log.warning("Error loading %s %s: %s", nek, assay, exc)

    # External set: compounds not in any train/test set
    if external_dir is not None and ext_smiles_all:
        ext_only = ext_smiles_all - all_dataset_smiles
        smiles_sets.insert(0, ext_only)
        labels.insert(0, 'External hold-out')

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 3), dpi=300)
    else:
        fig = ax.get_figure()

    defaults = dict(
        side_plots=False,
        chunks_ordering='minimize gaps',
        sets_ordering=None,
        reverse_chunks_order=False,
        reverse_sets_order=True,
        max_bruteforce_size=8,
        seeds=10000,
        noise_prob=0.0075,
        min_width_for_annotation=50,
        widths_minmax_ratio=0.01,
        col_annotations_area_height=0.5,
        color_cycle=['#373C50', '#EB1E23', '#694691', '#BE2369',
                     '#FFC30F', '#6EC8BE', '#7682A4'],
        dpi=None,
        ax=ax,
    )
    if supervenn_kwargs:
        defaults.update(supervenn_kwargs)

    # Plot integer ids (assigned in sorted order): str hashes vary per process, which
    # changes the order of tied-size chunks from run to run.
    ids = {s: i for i, s in enumerate(sorted(set().union(*smiles_sets)))}
    supervenn([{ids[s] for s in smi} for smi in smiles_sets], set_annotations=labels, **defaults)
    return fig, smiles_sets, labels


# ----------------------------------------------------------------------
# Convenience: run full analysis for one NEK/assay
# ----------------------------------------------------------------------

def run_diversity_analysis(nek, assay, datasets_root,
                            include_external=True,
                            umap_random_state=42,
                            highlight_circles=None,
                            save_dir=None,
                            show=True):
    """Run the full compound diversity analysis for one NEK/assay dataset.

    Generates:
      1. 4-panel UMAP figure
      2. Tanimoto distance distribution plot (via :mod:`distance_distributions`)
      3. Coverage/alignment metric histograms (3 figures)

    Parameters
    ----------
    nek, assay : str
    datasets_root : str or Path
    include_external : bool
    umap_random_state : int
    highlight_circles : list of dict, optional
        See :func:`plot_umap_panels`.
    save_dir : str or Path, optional
        If given, saves all figures as PNG files into this directory
        (created if it does not exist).
    show : bool
        If True (default), call ``plt.show()`` after generating figures.
        Set to False when saving non-interactively.

    Returns
    -------
    dict with keys ``df``, ``umap_fig``, ``metrics``, ``umap_df``
    """
    import distance_distributions as dd

    datasets_root = Path(datasets_root)
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
    title_prefix = f'{nek} {assay}'
    sns.set_palette(sns.color_palette(COLORS))

    log.info("Loading dataset: %s %s", nek, assay)
    df = load_combined_dataset(nek, assay, datasets_root,
                               include_external=include_external)

    # Tanimoto distance distribution
    df_plot = df.copy()
    df_plot.loc[df_plot['active_smote'] == 'active_smote', 'subset'] = 'smote'
    df_under = df_plot[df_plot['under'] == 1].copy()
    df_under['subset'] = 'under'
    df_plot = pd.concat([df_plot, df_under], ignore_index=True)

    subsets_for_tani = ['train', 'smote', 'test']
    if include_external and 'external' in df_plot['subset'].values:
        subsets_for_tani.append('external')

    _, tani_fig, _ = dd.plot_tani_dist_distr(
        df_plot[df_plot['subset'].isin(subsets_for_tani)],
        'base_rdkit_smiles',
        title_prefix,
        radius=2,
        subsets=True,
        featurized=True,
    )
    if save_dir:
        tani_fig.savefig(save_dir / f'{nek}_{assay}_tanimoto_dist.png', bbox_inches='tight')

    # UMAP panels
    log.info("Computing UMAP panels...")
    umap_fig, _, umap_df = plot_umap_panels(
        nek, assay, df,
        random_state=umap_random_state,
        highlight_circles=highlight_circles,
    )
    if save_dir:
        umap_fig.savefig(Path(save_dir) / f'{nek}_{assay}_umap_panels.png',
                         bbox_inches='tight')

    # Coverage/alignment metrics
    log.info("Computing coverage/alignment metrics...")
    X_train = ecfp_array(df[df['subset'] == 'train'])
    y_train = np.array(df.loc[df['subset'] == 'train', 'active'])
    X_test = ecfp_array(df[df['subset'] == 'test'])
    X_smote = ecfp_array(df[df['subset'] == 'smote'])
    X_external = None
    if include_external and 'external' in df['subset'].values:
        X_external = ecfp_array(df[df['subset'] == 'external'])

    metrics = compute_coverage_and_alignment_metrics(
        X_train, y_train, X_test,
        X_smote=X_smote if len(X_smote) > 0 else None,
        X_external=X_external,
    )

    # Metric histograms
    fig_pos, ax_pos = plt.subplots(figsize=(7, 4), dpi=300)
    plot_pos_dist_histograms(metrics, title_prefix=title_prefix, ax=ax_pos)
    plt.tight_layout()

    fig_nn, ax_nn = plt.subplots(figsize=(7, 4), dpi=300)
    plot_nn_dist_histograms(metrics, title_prefix=title_prefix, ax=ax_nn)
    plt.tight_layout()

    fig_delta, ax_delta = plt.subplots(figsize=(7, 4), dpi=300)
    plot_delta_histograms(metrics, title_prefix=title_prefix, ax=ax_delta)
    plt.tight_layout()

    if save_dir:
        fig_pos.savefig(save_dir / f'{nek}_{assay}_pos_dist.png', bbox_inches='tight')
        fig_nn.savefig(save_dir / f'{nek}_{assay}_nn_dist.png', bbox_inches='tight')
        fig_delta.savefig(save_dir / f'{nek}_{assay}_delta.png', bbox_inches='tight')
        log.info("Figures saved to %s", save_dir)

    if show:
        plt.show()

    return {
        'df': df,
        'umap_fig': umap_fig,
        'umap_df': umap_df,
        'metrics': metrics,
    }


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Compound diversity analysis')
    parser.add_argument('--nek', default='NEK9')
    parser.add_argument('--assay', default='inhibition')
    parser.add_argument('--datasets_root', default='../datasets')
    parser.add_argument('--no_external', action='store_true')
    parser.add_argument('--save', action='store_true',
                        help='Save figures as PNGs to results/{nek}_{assay}/ (skips interactive display)')
    parser.add_argument('--save_dir', default=None,
                        help='Override save directory (implies --save)')
    parser.add_argument('--supervenn', action='store_true',
                        help='Generate supervenn diagram across all datasets')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    sns.set_palette(sns.color_palette(COLORS))

    # Resolve save directory
    saving = args.save or (args.save_dir is not None)
    if saving:
        if args.save_dir:
            save_dir = Path(args.save_dir)
        else:
            save_dir = Path(args.datasets_root).parent / 'results' / f'{args.nek}_{args.assay}'
        save_dir.mkdir(parents=True, exist_ok=True)
        log.info("Saving figures to %s", save_dir)
    else:
        save_dir = None
    show = not saving

    if args.supervenn:
        fig, _, _ = plot_dataset_supervenn(
            args.datasets_root,
            external_dir=str(Path(args.datasets_root) / '0_external'),
        )
        plt.tight_layout()
        if save_dir:
            fig.savefig(save_dir / 'dataset_supervenn.png', bbox_inches='tight')
            log.info("Saved supervenn to %s", save_dir / 'dataset_supervenn.png')
        if show:
            plt.show()
    else:
        run_diversity_analysis(
            args.nek,
            args.assay,
            args.datasets_root,
            include_external=not args.no_external,
            save_dir=save_dir,
            show=show,
        )
