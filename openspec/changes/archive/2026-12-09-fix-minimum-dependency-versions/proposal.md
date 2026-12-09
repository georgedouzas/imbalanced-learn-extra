## Why

`pyproject.toml` allows `scikit-learn>=1.3.2` and `imbalanced-learn>=0.13.0`, but the package imports `validate_data`
from `sklearn.utils.validation`, which appeared in scikit-learn 1.6.0 (#29696). With scikit-learn 1.5.2 and
imbalanced-learn 0.13.0, both allowed, `import imblearn_extra.gsmote` fails with
`ImportError: cannot import name 'validate_data'`. CI only installs the newest versions, so it never sees this.

## What Changes

- Raise the lower bounds to the oldest versions that work, starting from `scikit-learn>=1.6`.
- Add a CI job that installs the lowest direct versions of the dependencies and runs the tests.

## Capabilities

### New Capabilities

- `supported-dependencies`: the dependency ranges the package declares and the CI that proves them.

### Modified Capabilities

## Impact

- `pyproject.toml`, `.github/workflows/ci.yml`, and the lock file.
