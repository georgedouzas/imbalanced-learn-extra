## ADDED Requirements

### Requirement: MiniSom settings are parameters

`SOM` SHALL accept `decay_function`, `sigma_decay_function`, `init`, and `n_iterations` and SHALL pass them to MiniSom.

#### Scenario: PCA initialization

- **WHEN** `SOM(init='pca', random_state=0).fit(X)` runs
- **THEN** the map's weights are initialized with MiniSom's `pca_weights_init` before training
