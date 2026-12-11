## Context

imbalanced-learn's `KMeansSMOTE` has not changed in releases 0.12 to 0.14 apart from compatibility.

## Decisions

- Keep the class, since its multiclass handling is better and it shares the density distributor with `SOMO` and
  `GeometricSOMO`.
- Keep the name `KMeansSMOTE` without an alias. The two classes live in different modules, so the clash arises only
  when both are imported unqualified, which an import alias solves, as the user guide shows. The name is the one of
  the paper, and a rename would force a deprecation cycle on every user for that case alone. An alias such as
  `ClusterKMeansSMOTE` was the option evaluated.
- The comparison lists only differences that were checked against imbalanced-learn 0.14 on the current versions: the
  cluster filtering, the handling of clusters with few class samples, the density exponent, and the default
  `k_neighbors`. The multiclass example of the user guide shows imbalanced-learn's error next to the balanced result.
