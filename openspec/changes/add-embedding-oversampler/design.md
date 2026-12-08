## Context

imbalanced-learn oversamplers do not report the parents of a synthetic sample. Decoding with interpolation prompting
needs them.

## Goals / Non-Goals

**Goals:**

- Embedding-space oversampling with any numeric oversampler.
- Optional decoding to text with a verified distance to the target.

**Non-Goals:**

- Shipping Vec2Text. It can be passed as a `decoder` by the caller.

## Decisions

- Parents are recovered by solving for the convex combination of the nearest minority embeddings to each synthetic
  point, which works for every oversampler without changing it. The library's own oversamplers may later expose their
  parents directly.
- `output` decides the return type, since an imbalanced-learn pipeline step must return one consistent type.

## Risks / Trade-offs

- Recovering parents is approximate for samplers that deform the space, such as Geometric SMOTE. The decoder verifies
  the distance of the result, so a bad recovery costs a rejected sample, not a wrong one.
- Decoding quality is research-grade, so the documentation marks the text output as experimental.
