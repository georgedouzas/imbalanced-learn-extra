## 1. Constitution

- [ ] 1.1 Amend the module rules: shared leaves in private top-level modules instead of `core`, named exceptions in a top-level `_errors` module, no import between data types, and imports between families of one data type only through the public surface and without a cycle, and bump the version to 2.0.0

## 2. Move

- [ ] 2.1 Move the type aliases from `clover/__init__.py` to `imblearn_extra/_types.py`
- [ ] 2.2 Move `gsmote` into `imblearn_extra/tabular/gsmote/` with a private implementation module
- [ ] 2.3 Move `clover` into `imblearn_extra/tabular/clover/`, turning its `over_sampling`, `clusterer`, and `distribution` subpackages into private modules re-exported from one surface
- [ ] 2.4 Remove the old `imblearn_extra/clover/` and `imblearn_extra/gsmote/` packages

## 3. Tests

- [ ] 3.1 Move the tests under `tests/tabular/clover/` and `tests/tabular/gsmote/`, and point them and the estimator-check harness at the new family subpackages
- [ ] 3.2 Test every scenario of the spec, including that the old paths no longer import

## 4. Documentation

- [ ] 4.1 Update the user guide, the docstrings, and the README to the new paths, and check the generated API pages
- [ ] 4.2 Add a changelog entry with a table from each old path to the new one
