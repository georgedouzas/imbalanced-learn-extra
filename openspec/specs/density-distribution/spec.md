# density-distribution Specification

## Purpose

The split of each class's synthetic samples between filtered clusters and adjacent cluster pairs, by density.

## Requirements

### Requirement: Proportions of each class sum to one

`DensityDistributor` SHALL give every class it distributes intra-cluster and inter-cluster proportions that sum to 1,
using `distribution_ratio` only when the class has both filtered clusters and adjacent filtered pairs.

#### Scenario: No adjacent filtered clusters

- **WHEN** a class has filtered clusters but no adjacent pair of filtered clusters
- **THEN** its intra-cluster proportions sum to 1 and it gets no inter-cluster proportion

#### Scenario: SOMO default on binary data

- **WHEN** `SOMO(random_state=0).fit_resample(X, y)` runs on `make_classification(500, weights=[0.9, 0.1])`
- **THEN** it returns balanced classes without an error
