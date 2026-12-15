# simplicial-oversampling Specification

## Purpose

Oversample by sampling simplices of the neighborhood complex of the minority class, generalizing SMOTE beyond line segments.

## Requirements

### Requirement: Simplex sampling of the minority neighborhood complex

`SimplicialSMOTE` SHALL generate each synthetic sample of a class as a convex combination of the vertices of a simplex
drawn uniformly with replacement from the maximal simplices of the `max_dim`-skeleton of the clique complex of the
symmetric `k_neighbors` graph of that class, in which two samples are adjacent when either is a nearest neighbor of the
other, with combination weights drawn from a flat Dirichlet distribution.

#### Scenario: Synthetic samples lie in the convex hull of a minority simplex

- **WHEN** `SimplicialSMOTE(k_neighbors=5, max_dim=3, random_state=0).fit_resample(X, y)` runs on numeric data
- **THEN** every synthetic sample is a convex combination of at most four minority samples that are pairwise
  neighbors in the symmetric k-nearest-neighbor graph

#### Scenario: Dimension one reduces to SMOTE sampling

- **WHEN** `max_dim=1`
- **THEN** every synthetic sample lies on a segment between two neighboring minority samples, as in SMOTE

#### Scenario: No isolated minority samples

- **WHEN** the symmetric graph joins two samples when either is among the nearest neighbors of the other
- **THEN** every minority sample is a vertex of a simplex of dimension at least one

### Requirement: Simplicial borderline and density-weighted variants

`SimplicialBorderlineSMOTE` SHALL draw simplices only among those containing a minority sample in danger, as
Borderline-SMOTE defines danger, and `SimplicialADASYN` SHALL draw simplices with probability proportional to the
ADASYN difficulty weight of their vertices.

#### Scenario: Borderline variant ignores safe regions

- **WHEN** `SimplicialBorderlineSMOTE` resamples data whose minority class has a safe core and a noisy border
- **THEN** every sampled simplex contains at least one minority sample whose neighbors are mostly majority samples

### Requirement: Estimator contract

Every simplicial oversampler SHALL pass the scikit-learn and imbalanced-learn estimator checks, SHALL be reproducible
for a fixed `random_state`, and SHALL be accepted as the `oversampler` of `ClusterOverSampler`.

#### Scenario: Reproducible resampling

- **WHEN** `fit_resample` runs twice with the same data and `random_state`
- **THEN** both calls return identical arrays

#### Scenario: Use inside clustering-based oversampling

- **WHEN** `ClusterOverSampler(oversampler=SimplicialSMOTE(), clusterer=KMeans())` resamples data
- **THEN** synthetic samples are generated within each selected cluster

### Requirement: Part of the SMOTE family

`SimplicialSMOTE`, `SimplicialBorderlineSMOTE`, and `SimplicialADASYN` SHALL be imported from
`imblearn_extra.classification.tabular.smote`, the family of variations of the SMOTE data generation mechanism.

#### Scenario: Import from the SMOTE family

- **WHEN** a user runs `from imblearn_extra.classification.tabular.smote import GeometricSMOTE, SimplicialSMOTE`
- **THEN** both samplers import

#### Scenario: No family of their own

- **WHEN** a user imports `imblearn_extra.classification.tabular.simplicial`
- **THEN** a `ModuleNotFoundError` is raised
