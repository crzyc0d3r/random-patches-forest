"""Compare Random Patches to a standard RandomForest, then train the same
model out-of-core from a CSV on disk.

Usage:
    python demo.py
"""

import os
import tempfile

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from out_of_core import CsvPatchSampler
from random_patches import RandomPatchesClassifier


def in_memory_comparison():
    X, y = make_classification(
        n_samples=8000, n_features=40, n_informative=15,
        n_classes=3, random_state=0,
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)

    rf = RandomForestClassifier(n_estimators=60, random_state=0)
    rf.fit(X_tr, y_tr)
    rf_acc = accuracy_score(y_te, rf.predict(X_te))

    rp = RandomPatchesClassifier(
        n_estimators=60, row_fraction=0.1, feature_fraction=0.5, random_state=0
    )
    rp.fit(X_tr, y_tr)
    rp_acc = accuracy_score(y_te, rp.predict(X_te))

    print("In-memory comparison (8k rows, 40 features):")
    print(f"  RandomForest    accuracy: {rf_acc:.3f}")
    print(f"  RandomPatches   accuracy: {rp_acc:.3f}")
    print("  (each RP tree saw only ~10% of rows and 50% of features)\n")
    return X_tr, y_tr, X_te, y_te


def out_of_core_demo(X_tr, y_tr, X_te, y_te):
    # Write the training data to a CSV, then train without loading it.
    tmp = tempfile.mkdtemp()
    csv_path = os.path.join(tmp, "train.csv")
    header = [f"f{i}" for i in range(X_tr.shape[1])] + ["target"]
    with open(csv_path, "w") as fh:
        fh.write(",".join(header) + "\n")
        for row, label in zip(X_tr, y_tr):
            fh.write(",".join(f"{v:.6f}" for v in row) + f",{int(label)}\n")

    sampler = CsvPatchSampler(
        path=csv_path,
        target_col=X_tr.shape[1],   # target is the last column
        row_fraction=0.1,
        feature_fraction=0.5,
        has_header=True,
        random_state=0,
    )
    print(f"Out-of-core training from {csv_path}")
    print(f"  indexed {sampler.n_rows} rows, {sampler.n_features} features on disk")

    rp = RandomPatchesClassifier(n_estimators=60, random_state=0)
    rp.fit_streaming(
        sampler,
        n_features=sampler.n_features,
        classes=np.unique(y_tr),
    )
    acc = accuracy_score(y_te, rp.predict(X_te))
    print(f"  RandomPatches (streamed) accuracy: {acc:.3f}")
    print("  Peak memory was bounded by one patch, not the full dataset.")


def main():
    X_tr, y_tr, X_te, y_te = in_memory_comparison()
    out_of_core_demo(X_tr, y_tr, X_te, y_te)


if __name__ == "__main__":
    main()
