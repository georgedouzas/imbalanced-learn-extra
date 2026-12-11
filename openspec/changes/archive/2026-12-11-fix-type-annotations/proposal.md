## Why

Several annotations do not match the values the code handles, which misleads users and the type checker.

- `clover/__init__.py:32-35` declares `InputData` and `Targets` as float arrays and `Labels` as `int16` arrays, while
  the samplers take strings, DataFrames, sparse matrices, and `int64` labels.
- `**fit_params: dict[str, str]` at `clover/over_sampling/_cluster.py:399` and `**fit_params: dict[str, Any]` at
  `clover/clusterer/_som.py:176` annotate each keyword as a dictionary.
- `kmeans_estimator: KMeans | None` and `som_estimator: SOM | None` omit the integer and float values the samplers
  accept.

## What Changes

- Annotate the input data of the public entry points with `ArrayLike` or a sparse union, and the validated arrays
  behind them with new `FeatureArray` and `TargetArray` aliases.
- Annotate the labels with the integer label array type, the keyword arguments as `**fit_params: object`, and widen
  the estimator unions to the accepted values.

## Capabilities

### New Capabilities

### Modified Capabilities

## Impact

- Annotations only. No runtime change. mypy must pass without new ignores.
