## ADDED Requirements

### Requirement: Distributor interface

`ClusterOverSampler` SHALL accept as `distributor` an estimator with `fit(X, y, labels, neighbors)` that stores the
distributions in `intra_distribution_` and `inter_distribution_`, SHALL raise `InvalidParameterError` when the
distributor has no `fit`, and `BaseDistributor` SHALL have no `fit_distribute`.

#### Scenario: A distributor is fitted and read

- **WHEN** `DensityDistributor().fit(X, y, labels)` runs
- **THEN** it returns the distributor, with the distributions in `intra_distribution_` and `inter_distribution_`

#### Scenario: A distributor without fit is rejected

- **WHEN** `ClusterOverSampler` runs with a distributor that has no `fit`
- **THEN** it raises `InvalidParameterError` naming `fit`
