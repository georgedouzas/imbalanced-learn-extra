## Why

Three examples of the user guide fail when run, and nothing runs them, so they drifted unnoticed:

- `agg_smote.fit(X, y)` prints the fitted `ClusterOverSampler`, but the guide shows no output.
- The class counts of the Geometric SMOTE section print `(np.int64(0), 10)` with NumPy 2, but the guide shows
  `(0, 10)`.
- The Compatibility section asserts that `ClusterOverSampler(SMOTE(random_state=5), clusterer=None)` returns the same
  samples as `SMOTE(random_state=5)`. It does not, because each cluster job draws its own seed from `random_state_`, as
  the `cluster-oversampling` spec requires since `0bf1902`. The claim, not the code, is wrong.

The Geometric SMOTE pipeline example also mixes its output into the code, without prompts, so it cannot run either.

## What Changes

- Show the output of `agg_smote.fit(X, y)` and the NumPy 2 form of the class counts.
- Rewrite the Compatibility section to state what holds without a clusterer: the same number of samples per class, in
  the same class order, from the same oversampler, with different random draws. Its example checks exactly that.
- Write the pipeline example as a doctest.
- Fix the typos "oversamping" and "imput" in the clustering section.
- Add a test that runs every example of the user guide, so the test suite catches the next drift.

## Capabilities

### New Capabilities

- `user-guide`: the examples of the user guide run and match their output.

### Modified Capabilities

- `cluster-oversampling`: states what `clusterer=None` keeps of the wrapped oversampler.

## Impact

- `docs/overview/user_guide.md`.
- New `tests/test_user_guide.py`.
- No change to the library code.
