## 1. User guide

- [x] 1.1 Show the output of `agg_smote.fit(X, y)` and the NumPy 2 form of the Geometric SMOTE class counts
- [x] 1.2 Rewrite the Compatibility section and its example to check the counts, the class order, and the original samples
- [x] 1.3 Write the Geometric SMOTE pipeline example as a doctest
- [x] 1.4 Fix the typos "oversamping" and "imput"

## 2. Tests

- [x] 2.1 Add `tests/test_user_guide.py`, which runs every example of the guide with the closing fences separated from the output
- [x] 2.2 Test in `tests/classification/tabular/clover/test_cluster.py` that `clusterer=None` gives the oversampler's targets and original samples
