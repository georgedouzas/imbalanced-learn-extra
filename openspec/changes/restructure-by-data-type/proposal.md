## Why

The package is split by algorithm family, `clover` and `gsmote`, but both work on the same kind of data, tabular
feature matrices. The planned changes add text oversampling and more tabular samplers, and each planned its own top
level subpackage: `text`, `tabular`, `simplicial`, `curation`, `generative`, and a `core` for what they share. The top
level would mix data types with algorithm families, and `clover` adds a third level by sampler kind, as in
`imblearn_extra.clover.over_sampling.KMeansSMOTE`.

The data type is the axis a user starts from, and the one where new work lands: tabular samplers in one place, text
samplers in another. Inside a data type, the algorithm families stay as subpackages: `clover` keeps its name under
`tabular`, and `gsmote` becomes `smote`, the family of variations of the SMOTE mechanism. The current layout also
breaks the constitution in three places:

- `clover/__init__.py` defines the shared type aliases, but a package `__init__` must carry only its docstring and
  re-exports.
- `gsmote/geometric_smote.py` is a public module, but implementation modules must be private.
- `clover` imports `GeometricSMOTE` from `gsmote`, an import between subpackages that the constitution does not
  allow. The amendment allows it inside one data type, through the public surface and without a cycle.

## What Changes

- Add the subpackage `imblearn_extra.tabular` with two family subpackages, each with one flat surface:
  - `imblearn_extra.tabular.smote`: `GeometricSMOTE`, `make_geometric_sample`, and `SELECTION_STRATEGIES`,
  - `imblearn_extra.tabular.clover`: `ClusterOverSampler`, `KMeansSMOTE`, `SOMO`, `GeometricSOMO`, `SOM`,
    `DensityDistributor`, `BaseDistributor`, and the public helpers, replacing the `over_sampling`, `clusterer`, and
    `distribution` subpackages.

  The implementation moves into private modules of each family.
- Move the shared type aliases out of `clover/__init__.py` into the private top-level module `imblearn_extra/_types.py`.
  Shared modules stay flat at the top level of the package, with no `core` subpackage.
- **BREAKING**: the old import paths `imblearn_extra.clover`, `imblearn_extra.clover.over_sampling`,
  `imblearn_extra.clover.clusterer`, `imblearn_extra.clover.distribution`, `imblearn_extra.clover.distribution.base`,
  `imblearn_extra.gsmote`, and `imblearn_extra.gsmote.geometric_smote` are removed, with no deprecation period.
- Amend the constitution: shared leaves live in private modules at the top level of the package instead of a `core`
  subpackage, named exceptions in a public top-level `errors` module, a data-type subpackage does not import another, and a
  family subpackage may import a sibling family of the same data type through its public surface, without a cycle.
- Move the tests under `tests/tabular/clover/` and `tests/tabular/smote/`, and update the estimator-check harness,
  the user guide, and the API pages to the new paths.

## Capabilities

### New Capabilities

- `package-layout`: the public import surface grouped by data type and algorithm family, and the flat shared
  modules.

### Modified Capabilities

## Impact

- Every public import path changes, and code importing an old path fails in the release that ships this change. The
  user guide maps each old path to the new one.
- No behavior or output changes.
- The pending changes follow the new layout:
  - `add-text-oversampling` puts its runtime and errors in the top-level modules `utils.py` and `errors.py` instead of
    `core`, and its samplers in the family `imblearn_extra.text.generation`,
  - `add-embedding-oversampler` adds the family `imblearn_extra.text.embedding`,
  - `add-llm-tabular-oversampler`, `add-simplicial-smote`, `add-curated-oversampler`, and `add-generative-oversampler`
    add the families `tabular.llm`, `tabular.simplicial`, `tabular.curation`, and `tabular.generative`,
  - `add-geometric-smote-regression` adds its sampler to `tabular.smote`.
- The constitution body comes from the copier template, so a template update may undo the amendment unless the template
  gets it too.
