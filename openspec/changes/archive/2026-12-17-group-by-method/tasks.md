# Tasks

## 1. Source

- [x] 1.1 Move the families to `smote`, `clover`, and `generative`, remove `tabular`, `text`, and
  `classification/_base.py`, and verify that mypy passes and the recorded outputs are identical
- [x] 1.2 Merge the text modules into one flat package, and verify that every public name of the two families is
  importable from `classification.generative.text`

## 2. Tests

- [x] 2.1 Move the tests to mirror the source, and verify that no test function is lost
- [x] 2.2 Test that every old path raises `ModuleNotFoundError` and that a `_base` module beside subpackages is imported
  by every one of them

## 3. Documentation

- [x] 3.1 Update the docstrings, the user guide with its migration table, and the examples, and verify that no old path
  remains outside the migration table, and that the docs build without warnings
- [x] 3.2 Update the rules and the Project Profile of the constitution

## 4. Verification

- [x] 4.1 Run the linters, the doctests, and the suite on Python 3.11, Python 3.15, and the lowest supported versions
