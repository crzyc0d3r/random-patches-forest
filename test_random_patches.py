"""Tests for the Random Patches ensemble and out-of-core sampler."""

import os
import tempfile

import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.metrics import accuracy_score, r2_score

from out_of_core import CsvPatchSampler
from random_patches import RandomPatchesClassifier, RandomPatchesRegressor


def test_classifier_learns_signal():
    X, y = make_classification(
        n_samples=2000, n_features=20, n_informative=8, n_classes=3, random_state=1
    )
    rp = RandomPatchesClassifier(
        n_estimators=40, row_fraction=0.2, feature_fraction=0.6, random_state=1
    )
    rp.fit(X, y)
    acc = accuracy_score(y, rp.predict(X))
    # Far better than the ~1/3 chance baseline for 3 balanced classes.
    assert acc > 0.7


def test_predict_proba_shape_and_normalization():
    X, y = make_classification(
        n_samples=500, n_features=10, n_classes=4, n_informative=6, random_state=2
    )
    rp = RandomPatchesClassifier(n_estimators=25, random_state=2).fit(X, y)
    proba = rp.predict_proba(X)
    assert proba.shape == (X.shape[0], 4)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_regressor_learns_signal():
    X, y = make_regression(n_samples=1500, n_features=15, noise=5.0, random_state=3)
    rp = RandomPatchesRegressor(
        n_estimators=50, row_fraction=0.2, feature_fraction=0.7, random_state=3
    )
    rp.fit(X, y)
    assert r2_score(y, rp.predict(X)) > 0.5


def test_streaming_matches_disk_source():
    X, y = make_classification(
        n_samples=1200, n_features=12, n_classes=2, n_informative=6, random_state=4
    )
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "d.csv")
    with open(path, "w") as fh:
        fh.write(",".join([f"f{i}" for i in range(12)] + ["target"]) + "\n")
        for row, label in zip(X, y):
            fh.write(",".join(f"{v:.6f}" for v in row) + f",{int(label)}\n")

    sampler = CsvPatchSampler(
        path, target_col=12, row_fraction=0.2, feature_fraction=0.6, random_state=4
    )
    assert sampler.n_rows == 1200
    assert sampler.n_features == 12

    rp = RandomPatchesClassifier(n_estimators=40, random_state=4)
    rp.fit_streaming(sampler, n_features=12, classes=np.unique(y))
    assert accuracy_score(y, rp.predict(X)) > 0.7


def test_each_tree_uses_only_its_feature_subset():
    X, y = make_classification(
        n_samples=400, n_features=30, n_classes=2, n_informative=10, random_state=5
    )
    rp = RandomPatchesClassifier(
        n_estimators=10, feature_fraction=0.3, random_state=5
    ).fit(X, y)
    for member in rp.members_:
        # Each base tree was trained on a strict subset of features.
        assert 0 < len(member.feature_idx) < X.shape[1]
        assert member.estimator.n_features_in_ == len(member.feature_idx)
