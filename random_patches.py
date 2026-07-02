"""Random Patches: train a tree ensemble on data that does not fit in memory.

Most tree-based sklearn estimators need the whole dataset in RAM at once,
which rules them out for datasets larger than memory. The Random Patches
method (Louppe & Geurts, 2012) sidesteps this: each base estimator is
trained on a small random *patch* of the data - a random subset of both
rows and columns. Because a patch is small, it fits in memory, and the
patches are streamed one at a time from disk. The ensemble that results
is essentially a generalized bagging/random-forest that never holds the
full matrix in memory.

This module provides:

* ``RandomPatchesClassifier`` / ``RandomPatchesRegressor`` - estimators
  that draw row+column patches and fit one base tree per patch, then
  average/vote at prediction time (remembering each tree's feature
  subset).
* Support for out-of-core training via a user-supplied ``patch_sampler``
  callable, so rows can be read from disk per patch instead of from an
  in-memory array.

Reference: Louppe & Geurts, "Ensembles on Random Patches" (ECML 2012).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# A patch sampler returns (X_patch, y_patch, feature_indices) for one
# base estimator. This is the seam for out-of-core training: the default
# samples from an in-memory array, but a custom sampler can read rows
# from disk.
PatchSampler = Callable[[int], Tuple[np.ndarray, np.ndarray, np.ndarray]]


@dataclass
class _FittedMember:
    estimator: object
    feature_idx: np.ndarray


def make_array_patch_sampler(
    X: np.ndarray,
    y: np.ndarray,
    row_fraction: float,
    feature_fraction: float,
    rng: np.random.Generator,
    bootstrap_rows: bool = True,
) -> PatchSampler:
    """Build a patch sampler over an in-memory (X, y)."""
    n_samples, n_features = X.shape
    n_rows = max(1, int(round(row_fraction * n_samples)))
    n_feats = max(1, int(round(feature_fraction * n_features)))

    def sampler(_member_index: int):
        row_idx = rng.choice(n_samples, size=n_rows, replace=bootstrap_rows)
        feat_idx = np.sort(rng.choice(n_features, size=n_feats, replace=False))
        return X[np.ix_(row_idx, feat_idx)], y[row_idx], feat_idx

    return sampler


class _BaseRandomPatches(BaseEstimator):
    def __init__(
        self,
        n_estimators: int = 50,
        row_fraction: float = 0.1,
        feature_fraction: float = 0.5,
        bootstrap_rows: bool = True,
        max_depth: Optional[int] = None,
        random_state: Optional[int] = None,
    ):
        self.n_estimators = n_estimators
        self.row_fraction = row_fraction
        self.feature_fraction = feature_fraction
        self.bootstrap_rows = bootstrap_rows
        self.max_depth = max_depth
        self.random_state = random_state

    # Subclasses supply the base tree.
    def _make_base(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def _fit_members(self, sampler: PatchSampler, n_features: int) -> None:
        self.members_: List[_FittedMember] = []
        self.n_features_in_ = n_features
        for i in range(self.n_estimators):
            X_patch, y_patch, feat_idx = sampler(i)
            base = self._make_base()
            base.fit(X_patch, y_patch)
            self.members_.append(_FittedMember(base, feat_idx))

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        sampler = make_array_patch_sampler(
            X, y,
            row_fraction=self.row_fraction,
            feature_fraction=self.feature_fraction,
            rng=rng,
            bootstrap_rows=self.bootstrap_rows,
        )
        self._prefit_hook(y)
        self._fit_members(sampler, X.shape[1])
        return self

    def fit_streaming(self, patch_sampler: PatchSampler, n_features: int, classes=None):
        """Fit without ever materializing the full dataset.

        ``patch_sampler`` is called ``n_estimators`` times and must return
        ``(X_patch, y_patch, feature_indices)``. This is how you train on
        a dataset larger than memory: have the sampler read a random slice
        of rows from disk for each call.
        """
        if classes is not None:
            self.classes_ = np.asarray(classes)
        self._fit_members(patch_sampler, n_features)
        return self

    def _prefit_hook(self, y):
        pass


class RandomPatchesClassifier(_BaseRandomPatches, ClassifierMixin):
    def _make_base(self):
        return DecisionTreeClassifier(
            max_depth=self.max_depth, random_state=self.random_state
        )

    def _prefit_hook(self, y):
        self.classes_ = np.unique(y)

    def predict_proba(self, X):
        X = np.asarray(X)
        classes = self.classes_
        class_index = {c: i for i, c in enumerate(classes)}
        agg = np.zeros((X.shape[0], len(classes)))
        for member in self.members_:
            sub = X[:, member.feature_idx]
            proba = member.estimator.predict_proba(sub)
            # A patch may not contain every global class; map columns back.
            for local_i, cls in enumerate(member.estimator.classes_):
                agg[:, class_index[cls]] += proba[:, local_i]
        agg /= len(self.members_)
        return agg

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class RandomPatchesRegressor(_BaseRandomPatches, RegressorMixin):
    def _make_base(self):
        return DecisionTreeRegressor(
            max_depth=self.max_depth, random_state=self.random_state
        )

    def predict(self, X):
        X = np.asarray(X)
        preds = np.zeros(X.shape[0])
        for member in self.members_:
            preds += member.estimator.predict(X[:, member.feature_idx])
        return preds / len(self.members_)


# Kept for symmetry with sklearn's clone-based workflows.
def clone_base(estimator):  # pragma: no cover - convenience
    return clone(estimator)
