## Context

The library has Geometric SMOTE and the clustering-based wrapper. imbalanced-learn ships SMOTE, Borderline-SMOTE, and
ADASYN, and their seed selection and weighting logic is reusable through its public samplers. The authors publish a
research implementation at <https://github.com/oleg-kachan/simplicial-smote-kdd25>, which uses `gudhi` or `networkx`
for the clique complex.

## Goals / Non-Goals

**Goals:**

- Faithful implementations of the three variants of the paper, numerically matching the reference code on its
  benchmark datasets within sampling noise.
- No heavy dependency.

**Non-Goals:**

- Categorical features. Mixed data is out of scope until a categorical strategy is designed, as `SMOTENC` does.
- Safe-level SMOTE, which imbalanced-learn does not ship.

## Decisions

- Clique enumeration is a bounded Bron–Kerbosch search over the symmetric k-nearest-neighbor graph, written with
  numpy, and capped at cliques of `max_dim + 1` vertices. `networkx` and `gudhi` are rejected as dependencies because
  the graph is small and sparse, with at most `k` neighbors per vertex.
- Maximal simplices are sampled uniformly, then weights are drawn from `Dirichlet(1, ..., 1)`, as in the paper. A
  `simplex_weighting` parameter is not added until there is evidence for an alternative.
- The variants share one private simplex sampler, and differ only in how they choose seeds and weights, so the
  sampling lives in one place.
- A simplicial version of Geometric SMOTE is a follow-up change, not part of this one.

## Risks / Trade-offs

- The number of cliques grows quickly with `k_neighbors`. `max_dim` defaults to 3 and the documentation states the
  cost.
- Dirichlet sampling in high dimensions concentrates near the simplex barycenter. This matches the paper and is
  documented.
