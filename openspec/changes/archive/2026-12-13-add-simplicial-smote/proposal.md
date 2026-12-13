## Why

SMOTE draws each synthetic sample on the segment between a minority sample and one neighbor, so it only ever fills
the edges of the minority neighborhood graph. Simplicial SMOTE (Kachan, Savchenko, Gusev, KDD 2025,
<https://arxiv.org/abs/2503.03418>, doi:10.1145/3690624.3709268) samples inside the simplices of the clique complex of
that graph instead, which covers the minority region more evenly. On 21 benchmark datasets with imbalance ratios from 9
to 130 it beat SMOTE, Borderline-SMOTE, Safe-level SMOTE, and ADASYN with both k-NN and gradient boosting classifiers,
at about 1.4 times the cost of SMOTE. No maintained Python package ships it, and it fits the geometric theme of the
library next to Geometric SMOTE.

## What Changes

- Add `SimplicialSMOTE`, an oversampler that builds the symmetric k-nearest-neighbor graph of each minority class,
  enumerates its maximal cliques up to a maximum dimension, samples simplices uniformly with replacement, and places
  each synthetic sample at a Dirichlet-weighted convex combination of the simplex vertices.
- Add `SimplicialBorderlineSMOTE` and `SimplicialADASYN`, which keep the seed selection of Borderline-SMOTE and the
  density weighting of ADASYN and replace the edge sampling with simplex sampling, as in the paper.
- Make all three usable as the `oversampler` of `ClusterOverSampler`.
- Add a documentation example comparing them with SMOTE and Geometric SMOTE.

## Capabilities

### New Capabilities

- `simplicial-oversampling`: oversampling of numeric data inside the simplices of the clique complex of the minority
  k-nearest-neighbor graph, in its plain, borderline, and density-weighted forms.

### Modified Capabilities

## Impact

- New family `src/imblearn_extra/classification/tabular/simplicial/` with its tests under `tests/classification/tabular/simplicial/`. Depends on
  `restructure-by-data-type` for the layout.
- No new runtime dependency, since the clique enumeration is bounded by `max_dim` and is written with numpy and scipy.
- Public API grows by three estimators re-exported from `imblearn_extra.classification.tabular.simplicial`.
- Registers its estimators in the estimator-check harness that `comply-with-estimator-checks` adds, so they pass
  the scikit-learn and imbalanced-learn checks from the start.
