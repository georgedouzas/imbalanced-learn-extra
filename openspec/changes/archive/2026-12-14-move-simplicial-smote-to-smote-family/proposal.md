## Why

`add-simplicial-smote` put `SimplicialSMOTE`, `SimplicialBorderlineSMOTE`, and `SimplicialADASYN` in a family of their
own, `imblearn_extra.classification.tabular.simplicial`. They are variations of the SMOTE data generation mechanism, the
definition of the `smote` family, next to `GeometricSMOTE`. A family per SMOTE variant would split one family into many.
The samplers are not released yet, so moving them breaks no user code.

## What Changes

- Move the three samplers into `imblearn_extra.classification.tabular.smote`, in one module `_simplicial_smote.py`
  that also holds the clique complex helpers as private functions, and remove the `simplicial` subpackage.
- Move their tests, merged into one `tests/classification/tabular/smote/test_simplicial_smote.py`, mirroring the
  source.
- Update the import paths in the user guide, the example, the docstrings, and the family lists.

## Capabilities

### New Capabilities

### Modified Capabilities

- `simplicial-oversampling`: the samplers are imported from the `smote` family.

## Impact

- `src/imblearn_extra/classification/tabular/smote/` gains `_simplicial_smote.py`.
- `src/imblearn_extra/classification/tabular/simplicial/` is removed before any release.
- Not breaking for released versions.
