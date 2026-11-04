"""Checks calc_AD_kmean_dist_new against AMPL's calc_AD_kmean_dist (self excluded).
Run from the repo root: python -m pytest tests/test_adi.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'plots'))
from distance_distributions import calc_AD_kmean_dist_new


def _reference(train, pred, k, exclude_self=False):
    """Plain loop version: mean of k nearest others for train, z-scored."""
    d_tt = np.linalg.norm(train[:, None] - train[None], axis=2)
    ref = np.array([np.sort(np.delete(row, i))[:k].mean() for i, row in enumerate(d_tt)])
    mu, sd = ref.mean(), ref.std()
    d_pt = np.linalg.norm(pred[:, None] - train[None], axis=2)
    out = []
    for i, row in enumerate(d_pt):
        row = np.delete(row, i) if exclude_self else row
        out.append(max(1e-6, (np.sort(row)[:k].mean() - mu) / sd))
    return np.array(out), ref


def test_matches_reference():
    rng = np.random.default_rng(0)
    train = (rng.random((60, 32)) > 0.8).astype(float)
    pred = (rng.random((15, 32)) > 0.8).astype(float)
    got, ref_got, _ = calc_AD_kmean_dist_new(train, pred, k=7)
    want, ref_want = _reference(train, pred, 7)
    assert np.allclose(got, want) and np.allclose(ref_got, ref_want)


def test_train_scoring_excludes_self_only():
    rng = np.random.default_rng(1)
    train = (rng.random((60, 32)) > 0.8).astype(float)
    train[1] = train[0]  # exact duplicate still counts as a neighbour
    got, _, _ = calc_AD_kmean_dist_new(train, train, k=7, exclude_self=True)
    want, _ = _reference(train, train, 7, exclude_self=True)
    assert np.allclose(got, want)
    # the duplicate pair contributes a zero distance, self does not
    d = np.linalg.norm(train - train[0], axis=1)
    assert d[1] == 0
