## ADDED Requirements

### Requirement: Simplex sampling of the minority neighborhood complex

`SimplicialSMOTE` SHALL generate each synthetic sample of a class as a convex combination of the vertices of a simplex
drawn uniformly with replacement from the maximal simplices, of dimension at most `max_dim`, of the clique complex of
the symmetric `k_neighbors` graph of that class, with combination weights drawn from a flat Dirichlet distribution.

#### Scenario: Synthetic samples lie in the convex hull of a minority simplex

- **WHEN** `SimplicialSMOTE(k_neighbors=5, max_dim=3, random_state=0).fit_resample(X, y)` runs on numeric data
- **THEN** every synthetic sample is a convex combination of at most four minority samples that are pairwise
  neighbors in the symmetric k-nearest-neighbor graph

#### Scenario: Dimension one reduces to SMOTE sampling

- **WHEN** `max_dim=1`
- **THEN** every synthetic sample lies on a segment between two neighboring minority samples, as in SMOTE

#### Scenario: Isolated minority samples

- **WHEN** a minority sample has no mutual neighbor
- **THEN** it forms a zero-dimensional simplex and contributes copies of itself only if the class has no simplex of
  higher dimension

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
