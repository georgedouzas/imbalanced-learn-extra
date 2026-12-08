## Context

The subclasses `KMeansSMOTE`, `SOMO`, and `GeometricSOMO` already take `sampling_strategy` and pass it to their inner
oversampler.

## Decisions

- The wrapper's strategy wins, matching the subclasses, so the four samplers behave the same.
- A warning rather than an error for a conflicting inner strategy, so existing code keeps running for one release.
