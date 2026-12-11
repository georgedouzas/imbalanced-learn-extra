# sparse-input Specification

## Purpose

Define which samplers accept sparse matrices and arrays, and how they keep the input format in their output, so sparse data flows through them as it does through scikit-learn and imbalanced-learn estimators.

## Requirements

### Requirement: Sparse format is preserved

A sampler whose tags declare sparse support SHALL accept `csr` and `csc` matrices and arrays and SHALL return the same
sparse type and format.

#### Scenario: Sparse array in, sparse array out

- **WHEN** `GeometricSMOTE(random_state=0).fit_resample(csr_array(X), y)` runs
- **THEN** it returns a `csr_array`

#### Scenario: Clustering-based sampler with sparse input

- **WHEN** `KMeansSMOTE(random_state=0).fit_resample(csr_matrix(X), y)` runs
- **THEN** it returns a `csr_matrix` with the classes balanced

### Requirement: Tags tell the truth

A sampler that cannot handle sparse input SHALL declare `input_tags.sparse=False` and SHALL raise a `TypeError` naming
the sampler for sparse input.

#### Scenario: SOMO rejects sparse input clearly

- **WHEN** `SOMO().fit_resample(csr_matrix(X), y)` runs
- **THEN** a `TypeError` says `SOMO` needs dense input
