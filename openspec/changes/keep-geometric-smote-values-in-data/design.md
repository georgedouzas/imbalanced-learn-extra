## Context

`_make_geometric_samples` calls `make_geometric_sample(center, surface_point, truncation_factor, deformation_factor,
random_state)` per synthetic sample, on the encoded matrix whose first `continuous_features_.size` columns are the
continuous features and whose remaining columns are the scaled one-hot encoding of the categorical features, which
`_populate_categorical_features` overwrites afterwards. It then records `parents_` and `parent_distances_`, which
`RegressionOverSampler` uses for the synthetic targets.

## Goals / Non-Goals

**Goals:**

- Synthetic samples that tree models cannot separate from real ones by a value no real sample has.
- A way to get the exact geometry of the paper.

**Non-Goals:**

- Removing the detectability that remains in high dimensions with a full hypersphere, `deformation_factor=0`. That is
  the geometry of the method; the user guide points to `deformation_factor` for it.
- Rounding to the precision of the data, or snapping to observed values.

## Decisions

- **Keep a value its parents share.** Setting a coordinate to the shared value of the center and the surface point is
  the projection of the sample onto the affine subspace where the parents differ, so the sample stays inside the
  truncated and deformed hypersphere, and SMOTE's segment already behaves this way. On abalone, this alone brings the
  detection ROC AUC from 1.0 to 0.74.
- **Clip to the range of each continuous feature in the data the sampler receives**, all classes together, the same
  range a scikit-learn `MinMaxScaler` would learn. A minority-only range would forbid values the majority shows are
  possible.
- **Only continuous columns.** The categorical columns are filled by the SMOTE-NC mechanism afterwards.
- **`restrict_to_data=True` by default.** Values outside the range of a feature are invalid data more often than
  not, and the measured artifact makes the default worse than SMOTE for tree models. The paper's geometry stays one
  parameter away. The alternative, `False` by default, keeps 0.5.0 outputs but leaves every default user with the
  artifact.
- **Parent distances after the restriction**, so the inverse-distance targets of `RegressionOverSampler` match the
  returned sample.
- **No fitted range attribute.** The range is computed per `fit_resample` call from its input, like the neighbors.

## Risks / Trade-offs

- [Breaking default] → 0.x release with a `feat!` commit, a changelog note, and `restrict_to_data=False` to restore it.
- [Clipping piles values at the feature bounds] → Those bounds are real values of the data, so the pile does not
  identify synthetic samples; measured detection stays below SMOTE on abalone.
- [Sparse input] → The restriction compares dense center and surface rows, which `_make_geometric_samples` already
  builds, so sparse input needs no other path.
