## Decisions

- The aliases stay in one place, the type vocabulary of the package, and are corrected there.
- `InputData` and `Targets` describe what the public entry points accept, and `FeatureArray` and `TargetArray` the
  arrays they hold after validation, since the internal code indexes and stacks them and cannot be typed against
  `ArrayLike`. The entry points bind the validated arrays to annotated names, because the validators return `Any`.
- `**fit_params` is annotated as `object`, since the keywords are only forwarded and the linter forbids `Any` there.
- The parameter constraints of `comply-with-estimator-checks` and these annotations must agree, so both are reviewed
  together if they land in the same release.
