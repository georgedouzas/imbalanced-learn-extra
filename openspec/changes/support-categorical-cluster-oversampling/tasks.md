## 1. Clustering space

- [x] 1.1 Add tests with `SMOTENC` and categorical `GeometricSMOTE` inside clusters, and see them fail
- [x] 1.2 Add `transformer` and cluster on its output while generating in the original space
- [x] 1.3 Choose the validation dtype from the inner oversampler's tags
- [x] 1.4 Declare `GeometricSMOTE`'s string tag when `categorical_features` is given

## 2. Deprecation

- [x] 2.1 Warn when `oversampler` is a `Pipeline`, and test the warning

## 3. Wrap-up

- [x] 3.1 Update the user guide section on clustering-based oversampling and add a changelog entry in the commit message
