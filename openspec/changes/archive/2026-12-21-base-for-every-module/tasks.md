# Tasks

## 1. Baseline

- [x] 1.1 Record the outputs of every public sampler and generator for fixed seeds, on dense, sparse, mixed, and text
  data, outside the repository, and verify that two runs on the current code agree

## 2. Base classes

- [x] 2.1 Add `BaseSMOTE` to `smote/_base.py`, make `GeometricSMOTE` and `BaseSimplicialSMOTE` inherit from it, and
  verify that the recorded outputs are identical
- [x] 2.2 Split `clover/_smote.py` and `clover/_som.py` into `clover/_kmeans_smote.py` and `clover/_somo.py`, and verify
  that the surface of `clover` is unchanged
- [x] 2.3 Move `BaseGenerator` to `generative/_base.py`, remove `generative/models/_base.py`, and verify that the
  recorded outputs are identical
- [x] 2.4 Move `template` from `LLMMixin` to its users, make `TextualGradientOptimizer` inherit from `LLMMixin`, and
  verify with tests that `max_calls` stops it and `memory` replays its calls

## 3. Rule

- [x] 3.1 Test that every module beside a `_base` module, and every subpackage below it, inherits from one of its
  classes, and verify that the test fails on the code before this change
- [x] 3.2 State the rule in the constitution, and update the API docs and the user guide for the new optimizer
  parameters

## 4. Verification

- [x] 4.1 Run the linters, the doctests, the docs build, and the suite on Python 3.12, Python 3.14, and the lowest
  supported versions
