# random-patches-forest

Train a tree-based ensemble on datasets that **do not fit in memory** by
sampling small random patches (subsets of rows *and* columns) and fitting
one tree per patch. It is a scikit-learn-style implementation of the
**Random Patches** method, with a streaming path that reads each patch
from disk so peak memory is bounded by the patch size, not the file size.

## Why this exists

Most classical ML implementations for tabular data (random forests,
gradient boosting) require the whole dataset in RAM. In enterprise
settings the data is overwhelmingly tabular and often larger than memory.
The usual escape hatch is a big-data framework (Spark MLlib). Random
Patches offers a lighter alternative: because bagging-style ensembles only
need each base learner trained on a *different* slice of the data, you can
give each tree a small random patch, stream those patches from disk, and
never materialize the full matrix.

There is a bonus: sampling both rows and columns makes the base trees more
decorrelated than a standard random forest (which samples rows/features
less aggressively). More diverse trees means greater variance reduction
from averaging, so accuracy is often comparable or slightly better, not
worse.

Based on Louppe & Geurts, *Ensembles on Random Patches* (ECML 2012):
https://orbi.uliege.be/handle/2268/130099

## Code map

| File | Responsibility |
|------|----------------|
| `random_patches.py` | `RandomPatchesClassifier` / `RandomPatchesRegressor`. Fits one decision tree per random row+column patch; remembers each tree's feature subset for prediction. Provides `fit` (in-memory) and `fit_streaming` (patch sampler callable). |
| `out_of_core.py` | `CsvPatchSampler` — indexes row byte-offsets in a CSV once, then reads only the sampled rows for each patch. This is the out-of-core seam. |
| `demo.py` | Compares Random Patches vs. `RandomForestClassifier` on a synthetic dataset, then trains the same model out-of-core from a CSV on disk. |
| `test_random_patches.py` | Pytest suite: signal learning (clf + reg), proba shape/normalization, disk-streamed training, per-tree feature-subset invariant. |
| `requirements.txt` | numpy, scikit-learn, pytest. |
| `.gitignore` | Ignores caches, `data/`, `models/`, artifacts. |

## How it works

```mermaid
flowchart LR
    D[(Dataset on disk<br/>larger than RAM)]
    subgraph Training loop x N estimators
        S[Patch sampler<br/>pick random rows + columns]
        F[Fit one decision tree<br/>on the small patch]
        S --> F
    end
    D -->|one patch at a time| S
    F --> E[Ensemble<br/>trees + their feature subsets]
    Q[Query X] --> P{Predict}
    E --> P
    P -->|classifier| V[Average class probabilities → vote]
    P -->|regressor| A[Average predictions]
```

Key detail: each tree is trained on a different feature subset, so at
prediction time every tree is fed **only its own columns**, and the
classifier maps each tree's local class set back onto the global set
before averaging probabilities.

## Run it

```bash
pip install -r requirements.txt

python demo.py          # in-memory comparison + out-of-core CSV training
pytest -q               # run the test suite
```

Expected: Random Patches lands close to (often at or above) the random
forest baseline while each tree sees only ~10% of rows and ~50% of
features, and the streamed run reaches the same accuracy without loading
the CSV into memory.

## Using it on your own large CSV

```python
from out_of_core import CsvPatchSampler
from random_patches import RandomPatchesClassifier
import numpy as np

sampler = CsvPatchSampler(
    path="huge_train.csv",
    target_col=42,            # index of the label column
    row_fraction=0.02,        # each tree sees 2% of rows
    feature_fraction=0.5,
    random_state=0,
)
model = RandomPatchesClassifier(n_estimators=200, random_state=0)
model.fit_streaming(sampler, n_features=sampler.n_features,
                    classes=np.array([0, 1]))
```

Only one patch is resident in memory at any time.
