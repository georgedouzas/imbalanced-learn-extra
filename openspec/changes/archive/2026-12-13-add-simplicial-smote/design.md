## Context

The library has Geometric SMOTE and the clustering-based wrapper. imbalanced-learn ships SMOTE, Borderline-SMOTE, and
ADASYN, but their danger and difficulty logic is private to its samplers, so it is reimplemented here with the same
definitions. The paper links a code repository, <https://github.com/oleg-kachan/simplicial-smote-kdd25>, which is
empty, so there is no reference implementation to port or to compare against. The implementation follows Algorithm 1
and Section 3.2 of the paper.

## Goals / Non-Goals

**Goals:**

- Faithful implementations of the three variants of the paper, numerically matching the reference code on its
  benchmark datasets within sampling noise.
- No heavy dependency.

**Non-Goals:**

- Categorical features. Mixed data is out of scope until a categorical strategy is designed, as `SMOTENC` does.
- Safe-level SMOTE, which imbalanced-learn does not ship.

## Decisions

- **The graph is the union of the k-nearest-neighbor relations.** Two minority samples are adjacent when either is
  among the `k_neighbors` nearest neighbors of the other. The paper calls the graph symmetrized without saying union
  or mutual; union is the usual reading, and it leaves no sample isolated, since every sample has its own neighbors.
- **The simplices are the maximal simplices of the `max_dim`-skeleton**, as Algorithm 1 states: every clique of
  `max_dim + 1` vertices and every smaller maximal clique. The faces of larger maximal cliques are included, which
  "maximal cliques up to `max_dim + 1` vertices" alone would miss.
- **Danger and difficulty follow imbalanced-learn.** A sample is in danger when at least half, but not all, of its
  `m_neighbors` nearest neighbors among all samples belong to other classes, and its difficulty is the share of its
  `n_neighbors` nearest neighbors among all samples in other classes. The borderline variant draws, uniformly, only the
  simplices with a vertex in danger, and generates nothing for a class without one, as Borderline-SMOTE does. The ADASYN
  variant draws each simplex with probability proportional to the mean difficulty of its vertices, the paper's
  averaging of the values of a pair over a simplex, and raises a `RuntimeError` when no sample is difficult, as ADASYN
  does.
- **Parameter names follow the imbalanced-learn counterparts**: `k_neighbors` for `SimplicialSMOTE`, `k_neighbors`
  and `m_neighbors` for `SimplicialBorderlineSMOTE`, and `n_neighbors` for `SimplicialADASYN`, so that
  `ClusterOverSampler` adapts them to small clusters as it does for the originals.
- **Sparse input is supported**, since a convex combination is a sparse matrix product of barycentric weights and the
  vertices.
- Clique enumeration is a Bron–Kerbosch search with pivoting over the symmetric k-nearest-neighbor graph, written in
  Python with sets, whose maximal cliques larger than `max_dim + 1` vertices are split into their faces of that size. `networkx` and `gudhi` are rejected as dependencies because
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
