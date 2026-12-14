## ADDED Requirements

### Requirement: Part of the SMOTE family

`SimplicialSMOTE`, `SimplicialBorderlineSMOTE`, and `SimplicialADASYN` SHALL be imported from
`imblearn_extra.classification.tabular.smote`, the family of variations of the SMOTE data generation mechanism.

#### Scenario: Import from the SMOTE family

- **WHEN** a user runs `from imblearn_extra.classification.tabular.smote import GeometricSMOTE, SimplicialSMOTE`
- **THEN** both samplers import

#### Scenario: No family of their own

- **WHEN** a user imports `imblearn_extra.classification.tabular.simplicial`
- **THEN** a `ModuleNotFoundError` is raised
