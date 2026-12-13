## Why

Regression oversampling is coming as its own entry point, `RegressionOverSampler`, which converts any oversampler of
any data type into a regression oversampler. It belongs to neither `tabular` nor `text`, and the samplers of the
package today are all classification samplers. The task, classification or regression, is the first choice a user
makes, so it should be the first level of the package, with the data types and the algorithm families under it.

## What Changes

- **BREAKING**: move `imblearn_extra.tabular` to `imblearn_extra.classification.tabular` and `imblearn_extra.text` to
  `imblearn_extra.classification.text`, with their families and names unchanged:
  `imblearn_extra.classification.tabular.clover`, `imblearn_extra.classification.tabular.smote`, and
  `imblearn_extra.classification.text.generation`. No deprecation period.
- Add the `classification` task package, whose `__init__` carries its docstring only.
- Amend the constitution: the domains are tasks, each holding data-type subpackages with algorithm families, and
  estimators that work on any data type live in the task's own surface. A task does not import another task. Bump it to
  3.0.0, since it redefines the domains.
- Move the tests to `tests/classification/`, mirroring the source, and update the docstrings, the user guide with a
  migration table, the examples, the README, and the plans that name the old paths.

## Capabilities

### New Capabilities

### Modified Capabilities

- `package-layout`: the package is grouped by task, then data type, then algorithm family.

## Impact

- Every import path of 0.4.0 under `imblearn_extra.tabular` and `imblearn_extra.text` changes.
- `openspec/constitution.md`, `src/`, `tests/`, `docs/`, the README, and the open plans.
