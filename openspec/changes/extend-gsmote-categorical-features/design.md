## Context

imbalanced-learn resolves columns with `sklearn.utils._indexing._get_column_indices` inside `SMOTENC`. The constitution
forbids private imports, so the resolution uses a small local helper.

## Decisions

- Follow the parameter names and semantics of `SMOTENC`, so users can switch between them.
- All-categorical support is decided by a benchmark against `SMOTEN`, recorded in the pull request.
- Validation turns a DataFrame into an array, so `_check_X_y` keeps the input dtypes for `'auto'`, and names resolve
  through `feature_names_in_`. The resolution stays in `_fit_resample`, which `ClusterOverSampler` calls directly on
  each cluster: there the data is an array, so `'auto'` and names raise an error asking for a DataFrame, while indices
  and masks keep working. Calling the public `fit_resample` per cluster instead is not possible, since a cluster may
  hold one class only.
- An `'auto'` that finds no category column behaves like `None`, so every step after the resolution depends on the
  resolved `categorical_features_` rather than on the parameter.
- `categorical_encoder_` replaces the `ohe_` attribute. The encoder output is converted to a sparse matrix, so an
  encoder with dense output works with the scaling of the one-hot entries. As in `SMOTENC`, the encoder needs one output
  column per category, which excludes dropped or grouped infrequent categories.
- pandas joins the test dependencies, so the dataframe tests run instead of being skipped. This also runs
  imbalanced-learn's `check_samplers_pandas_sparse`, which ignores the sparse tag: `SOMO` and `GeometricSOMO` list it
  as an expected failure, since the self-organizing map needs dense data.

## Benchmark of all-categorical generation

The prototype one-hot encodes the data, runs `GeometricSMOTE` in that space, and decodes each feature block by its
largest entry. It was compared with no oversampling, `RandomOverSampler`, and `SMOTEN` on six binary tasks from OpenML
(car with good, vgood, and acc as the positive class, nursery with very_recom, tic-tac-toe with negative, and
breast-cancer with recurrence-events), with logistic regression, a decision tree, and 5 nearest neighbors on one-hot
features, under 5-fold stratified cross-validation repeated 3 times. Mean ranks over the 18 task and classifier pairs,
lower being better:

| Sampler | G-mean | F1 |
| --- | --- | --- |
| None | 4.06 | 2.39 |
| `RandomOverSampler` | 1.72 | 2.06 |
| `SMOTEN` | 3.94 | 2.94 |
| Geometric, combined | 2.53 | 3.67 |
| Geometric, minority | 2.75 | 3.94 |

The geometric variant beats `SMOTEN` on G-mean but loses on F1, collapsing with the decision tree on the rarest classes
(F1 of 0.61 against 0.96 on car with vgood, and 0.65 against 0.97 on nursery), and `RandomOverSampler` beats both on
both metrics. The variant does not hold up, so all-categorical input is rejected with a message pointing to `SMOTEN`.
