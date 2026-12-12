## Context

The package today:

```
imblearn_extra/
  __init__.py                     empty surface
  clover/__init__.py              type aliases
  clover/clusterer/               SOM, generate_labels_mapping
  clover/distribution/            DensityDistributor, base.py with BaseDistributor
  clover/over_sampling/           ClusterOverSampler, KMeansSMOTE, SOMO, GeometricSOMO, helpers
  gsmote/geometric_smote.py       GeometricSMOTE, make_geometric_sample, SELECTION_STRATEGIES
```

The constitution asks for a `core` subpackage for shared leaves, and the maintainer prefers them flat at the top level.

## Goals / Non-Goals

**Goals:**

- Imports grouped by data type, then by algorithm family: `from imblearn_extra.tabular.clover import KMeansSMOTE` and
  `from imblearn_extra.tabular.gsmote import GeometricSMOTE`, and later `from imblearn_extra.text import ...`.
- Shared modules flat at the top level, and no import between data types.

**Non-Goals:**

- Renaming classes or changing behavior.
- Deciding whether the cluster helpers, such as `modify_nn` and `extract_intra_data`, should stay public. They stay
  public here, and a later change can deprecate them.

## Decisions

- The target layout:

  ```
  imblearn_extra/
    __init__.py                   docstring only
    _types.py                     shared type aliases
    tabular/
      __init__.py                 docstring only
      gsmote/
        __init__.py               GeometricSMOTE, make_geometric_sample, SELECTION_STRATEGIES
        _geometric_smote.py
      clover/
        __init__.py               the whole clover surface
        _cluster.py               ClusterOverSampler and its helpers
        _kmeans_smote.py
        _somo.py
        _gsomo.py                 imports GeometricSMOTE from imblearn_extra.tabular.gsmote
        _som.py                   SOM, generate_labels_mapping
        _distribution.py          BaseDistributor
        _density.py               DensityDistributor
  ```

- Each family has one flat surface. `clover`'s `over_sampling`, `clusterer`, and `distribution` subpackages become
  private modules, so `KMeansSMOTE`, `SOM`, and `DensityDistributor` all import from `imblearn_extra.tabular.clover`.
- `tabular` re-exports nothing, since the constitution forbids a parent from re-exporting a subpackage's surface a
  second time. New tabular families, such as simplicial SMOTE or the generative samplers, become sibling subpackages.
- `clover` imports `GeometricSMOTE` from the public surface of `tabular.gsmote`. Imports between families of one data
  type are allowed when they go through the public surface and form no cycle, so `gsmote` never imports `clover`.
  Imports between data types stay forbidden.
- `BaseDistributor` is re-exported, since a caller can pass their own distributor to `ClusterOverSampler` and is
  expected to subclass it.
- The old paths are removed without a deprecation period. The maintainer chose a clean break over shims, which would
  re-export every name a second time for two releases.
- The top-level `_errors.py` is not created here, since no named exception exists yet. `add-text-oversampling`
  creates it with its first errors.
- The constitution amendment redefines a principle, so its version goes from 1.0.0 to 2.0.0.

## Risks / Trade-offs

- Every import in the documentation, examples, and downstream code changes, and downstream code breaks on upgrade.
  The migration table in the user guide limits the cost, since each fix is a one-line import change.
- One flat `tabular` namespace grows with every new tabular sampler. Private modules keep the files small, and the
  user guide groups the samplers by family.
