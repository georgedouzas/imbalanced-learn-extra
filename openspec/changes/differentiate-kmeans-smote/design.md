## Context

imbalanced-learn's `KMeansSMOTE` has not changed in releases 0.12 to 0.14 apart from compatibility.

## Decisions

- Keep the class, since its multiclass handling is better and it shares the density distributor with `SOMO` and
  `GeometricSOMO`.
- An alias such as `ClusterKMeansSMOTE` with a deprecation cycle on the old name is the option to evaluate. Keeping the
  name is the alternative, since the two live in different namespaces.
