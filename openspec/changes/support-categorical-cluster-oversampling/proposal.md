## Why

`ClusterOverSampler` cannot use an oversampler for mixed data. `ClusterOverSampler(SMOTENC([0]))` and
`ClusterOverSampler(GeometricSMOTE(categorical_features=[0]), KMeans())` on an object array fail with
`could not convert string to float: 'A'`, because the base class validates `X` as numeric
(`clover/over_sampling/_cluster.py:472-475`). Passing a `Pipeline` as the oversampler also misbehaves:

- with `[PCA(2), SMOTE()]` and DataFrame input it fails with `Shape of passed values is (1010, 2), indices imply (1010,
  4)`,
- with `[StandardScaler(), SMOTE()]` the original rows come back scaled, which is not documented,
- the transformer is fitted without `y` (`:569`).

## What Changes

- Validate `X` without forcing numeric data when the inner oversampler's tags accept strings.
- Add a `transformer` parameter that maps the data to the space the clusterer works in, while the oversampler sees the
  original features, so the clusterer always gets numeric data.
- Deprecate passing a `Pipeline` as `oversampler`, with a warning that points to `transformer`.

## Capabilities

### New Capabilities

### Modified Capabilities

- `cluster-oversampling`: clustering-based oversampling of mixed data, with an explicit clustering space.

## Impact

- `src/imblearn_extra/clover/over_sampling/_cluster.py` and its subclasses.
- `src/imblearn_extra/gsmote/geometric_smote.py`, which declares the string tag when categorical features are given.
- `GeometricSMOTE` with column names and the `'auto'` detection follows from `extend-gsmote-categorical-features`.
