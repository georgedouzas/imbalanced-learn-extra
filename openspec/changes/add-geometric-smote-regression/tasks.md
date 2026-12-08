## 1. Refactor

- [ ] 1.1 Add a snapshot test of the `GeometricSMOTE` output
- [ ] 1.2 Move the geometric generation into a private module used by `GeometricSMOTE`, keeping the snapshot green

## 2. Regressor sampler

- [ ] 2.1 Add the relevance function with the box-plot default and user control points
- [ ] 2.2 Add `GeometricSMOTERegressor` with `relevance`, `relevance_threshold`, `sampling_strategy`, `k_neighbors`, `truncation_factor`, `deformation_factor`, `selection_strategy`, and `random_state`
- [ ] 2.3 Validate the continuous target against a declared schema

## 3. Verification

- [ ] 3.1 Test every scenario, and use inside an imbalanced-learn `Pipeline` with a regressor
- [ ] 3.2 Compare against SMOGN on three of the paper's datasets and record the results

## 4. Documentation

- [ ] 4.1 Add an example on a skewed regression target, the citation, and a changelog entry
