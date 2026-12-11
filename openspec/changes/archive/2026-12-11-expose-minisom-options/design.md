## Decisions

- `n_iterations` replaces the fixed 1000 and keeps 1000 as its default, so outputs do not change.
- `num_iteration` passed through `fit` keeps working, so existing code does not break.
- `sigma_decay_function` defaults to `'asymptotic_decay'` and `init` to `'random'`, MiniSom's own defaults, so outputs
  do not change.
- The new parameters follow `random_state`, so positional calls keep their meaning.
- PCA initialization runs on the min-max scaled data that training uses, as MiniSom recommends.
