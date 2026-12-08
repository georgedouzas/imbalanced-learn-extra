## ADDED Requirements

### Requirement: Explicit cluster-level parallelism

Every clustering-based sampler SHALL accept `n_jobs` and SHALL use it, and nothing else, as the number of parallel
cluster jobs, and its output SHALL not depend on it.

#### Scenario: Same output for any number of jobs

- **WHEN** `KMeansSMOTE(random_state=0, n_jobs=1)` and `KMeansSMOTE(random_state=0, n_jobs=2)` resample the same data
- **THEN** the outputs are identical
