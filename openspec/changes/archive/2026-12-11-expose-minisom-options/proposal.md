## Why

MiniSom has options the `SOM` wrapper does not expose: `sigma_decay_function`, with the decay functions
`inverse_decay_to_one`, `linear_decay_to_one`, and `asymptotic_decay`, and PCA initialization of the weights with
`pca_weights_init`. The wrapper's docstring says `decay_function` reduces both the learning rate and sigma, while it
reduces the learning rate only (`clover/clusterer/_som.py:85-88`), and the number of training iterations is fixed at
1000 (`:246`).

## What Changes

- Add `sigma_decay_function`, `init` with the values `'random'` and `'pca'`, and `n_iterations` to `SOM`.
- Document every decay function MiniSom offers, each under the parameter it applies to.
- Keep the MiniSom lower bound: 2.3.3, the current floor, already has these options.

## Capabilities

### New Capabilities

### Modified Capabilities

- `som-clustering`: the map exposes MiniSom's decay, initialization, and iteration settings.

## Impact

- `src/imblearn_extra/clover/clusterer/_som.py`.
