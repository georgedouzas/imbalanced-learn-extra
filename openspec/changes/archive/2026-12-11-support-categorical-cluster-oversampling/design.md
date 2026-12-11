## Context

Clustering needs numeric data, while `SMOTENC` and `GeometricSMOTE` handle categories themselves.

## Decisions

- Separate the clustering space from the generation space, since they have different needs. This replaces the pipeline
  trick, which mixed them.
- The tags of the inner oversampler decide the validation dtype, so the wrapper never accepts strings its oversampler
  cannot handle. `KMeansSMOTE`, `SOMO`, and `GeometricSOMO` reject strings, since their oversamplers have no categorical
  features.
- `GeometricSMOTE` declares the string tag only when `categorical_features` is given, the only case it accepts strings.
  A constant tag would let the default instance claim strings it rejects. This moves the tag out of
  `extend-gsmote-categorical-features`, which this change needs it from.
- The transformer is fitted with the targets, and its output feeds both the clusterer and the distributor, since the
  density of a cluster needs numeric distances. `transformer_` holds the fitted clone.
- The deprecated pipeline path keeps its behavior through a private attribute, with its steps now fitted with the
  targets. The warning names 0.3.0 for the deprecation and 0.5.0 for the removal.

## Risks / Trade-offs

- Users of the pipeline trick must migrate within a deprecation cycle of two minor releases.
