"""Out-of-core patch sampling from a CSV on disk.

This is the point of Random Patches: the full dataset lives on disk, and
each base tree only ever sees a small random slice of rows (and a random
subset of columns). We never load the whole file into memory.

``CsvPatchSampler`` does one cheap pass to index the byte offset of every
row, then for each patch it seeks to just the sampled rows and reads
them. Memory use is bounded by the patch size, not the file size.
"""

from __future__ import annotations

import csv
from typing import List, Optional, Tuple

import numpy as np


class CsvPatchSampler:
    def __init__(
        self,
        path: str,
        target_col: int,
        row_fraction: float,
        feature_fraction: float,
        has_header: bool = True,
        random_state: Optional[int] = None,
    ):
        self.path = path
        self.target_col = target_col
        self.row_fraction = row_fraction
        self.feature_fraction = feature_fraction
        self.rng = np.random.default_rng(random_state)
        self._offsets: List[int] = []
        self._n_columns = 0
        self._index(has_header)

    def _index(self, has_header: bool) -> None:
        """Record the byte offset of each data row without loading them."""
        offsets = []
        with open(self.path, "rb") as fh:
            if has_header:
                header = fh.readline()
                self._n_columns = len(header.decode("utf-8").rstrip("\n").split(","))
            while True:
                pos = fh.tell()
                line = fh.readline()
                if not line:
                    break
                offsets.append(pos)
        self._offsets = offsets
        if not has_header and offsets:
            with open(self.path, "r") as fh:
                self._n_columns = len(fh.readline().split(","))

    @property
    def n_rows(self) -> int:
        return len(self._offsets)

    @property
    def n_features(self) -> int:
        return self._n_columns - 1  # minus the target column

    def _read_rows(self, row_indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rows = []
        targets = []
        with open(self.path, "r") as fh:
            for ridx in row_indices:
                fh.seek(self._offsets[ridx])
                values = next(csv.reader([fh.readline()]))
                nums = [float(v) for v in values]
                targets.append(nums.pop(self.target_col))
                rows.append(nums)
        return np.asarray(rows), np.asarray(targets)

    def __call__(self, _member_index: int):
        n_rows = max(1, int(round(self.row_fraction * self.n_rows)))
        n_feats = max(1, int(round(self.feature_fraction * self.n_features)))
        row_idx = self.rng.choice(self.n_rows, size=n_rows, replace=True)
        feat_idx = np.sort(self.rng.choice(self.n_features, size=n_feats, replace=False))
        X_rows, y = self._read_rows(row_idx)
        return X_rows[:, feat_idx], y, feat_idx
