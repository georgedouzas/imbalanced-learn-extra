## Why

MiniSom 2.3.6, the newest release, has options the `SOM` wrapper does not expose: `sigma_decay_function`, the decay
functions `inverse_decay_to_one` and `linear_decay_to_one`, and PCA initialization of the weights with
`pca_weights_init`. The wrapper's docstring lists three decay functions only (`clover/clusterer/_som.py:85-88`), and
the number of training iterations is fixed at 1000 (`:246`).

## What Changes

- Add `sigma_decay_function`, `init` with the values `'random'` and `'pca'`, and `n_iterations` to `SOM`.
- Document every decay function MiniSom offers.
- Raise the MiniSom lower bound to the version that introduced these options.

## Capabilities

### New Capabilities

### Modified Capabilities

- `som-clustering`: the map exposes MiniSom's decay, initialization, and iteration settings.

## Impact

- `src/imblearn_extra/clover/clusterer/_som.py` and `pyproject.toml`.
