"""Checks calc_AD_kmean_dist_new against AMPL's calc_AD_kmean_dist (self excluded), unclipped.
Run from the repo root: python -m pytest tests/test_adi.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'plots'))
from distance_distributions import ad_dist_metric, calc_AD_kmean_dist_new


def _dist(a, b, metric):
    if metric == 'euclidean':
        return np.linalg.norm(a[:, None] - b[None], axis=2)
    a, b = a.astype(bool), b.astype(bool)
    inter = (a[:, None] & b[None]).sum(2)
    union = (a[:, None] | b[None]).sum(2)
    return 1 - inter / union  # Tanimoto distance


def _reference(train, pred, k, metric, exclude_self=False):
    """Plain loop version: mean of k nearest others for train, plain z-score."""
    d_tt = _dist(train, train, metric)
    ref = np.array([np.sort(np.delete(row, i))[:k].mean() for i, row in enumerate(d_tt)])
    mu, sd = ref.mean(), ref.std()
    d_pt = _dist(pred, train, metric)
    out = []
    for i, row in enumerate(d_pt):
        row = np.delete(row, i) if exclude_self else row
        out.append((np.sort(row)[:k].mean() - mu) / sd)
    return np.array(out), ref


def _bits(rng, n, p=0.2):
    X = (rng.random((n, 32)) < p).astype(float)
    X[X.sum(1) == 0, 0] = 1  # no empty fingerprints (undefined Tanimoto)
    return X


@pytest.mark.parametrize('metric', ['jaccard', 'euclidean'])
def test_matches_reference(metric):
    rng = np.random.default_rng(0)
    train, pred = _bits(rng, 60), _bits(rng, 15)
    got, ref_got, _ = calc_AD_kmean_dist_new(train, pred, k=7, dist_metric=metric)
    want, ref_want = _reference(train, pred, 7, metric)
    assert np.allclose(got, want) and np.allclose(ref_got, ref_want)


@pytest.mark.parametrize('metric', ['jaccard', 'euclidean'])
def test_train_scoring_excludes_self_only(metric):
    rng = np.random.default_rng(1)
    train = _bits(rng, 60)
    train[1] = train[0]  # exact duplicate still counts as a neighbour
    got, _, _ = calc_AD_kmean_dist_new(train, train, k=7, dist_metric=metric, exclude_self=True)
    want, _ = _reference(train, train, 7, metric, exclude_self=True)
    assert np.allclose(got, want)
    assert _dist(train[:1], train[1:2], metric)[0, 0] == 0


def test_not_clipped():
    """Compounds nearer the training set than the typical training compound score below zero."""
    rng = np.random.default_rng(2)
    train = rng.normal(size=(80, 10))
    scores, _, _ = calc_AD_kmean_dist_new(train, train[:20] * 0.01, k=7, dist_metric='euclidean')
    assert (scores < 0).any() and not np.any(scores == 1e-6)


def test_jaccard_requires_binary():
    rng = np.random.default_rng(3)
    scaled = rng.normal(size=(30, 8))
    with pytest.raises(ValueError):
        calc_AD_kmean_dist_new(scaled, scaled, k=3, dist_metric='jaccard')


def test_metric_by_feature_type():
    assert ad_dist_metric('MFP') == 'jaccard' and ad_dist_metric('MOE') == 'euclidean'
    with pytest.raises(ValueError):
        ad_dist_metric('ECFP')
