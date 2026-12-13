## Context

imbalanced-learn oversamplers do not report the parents of a synthetic sample. Decoding with interpolation prompting
needs them. `add-text-oversampling` adds `TextOverSampler` with a generator interface of scikit-learn estimators,
fitted, one clone per class, on the real texts of the class and asked for texts with `sample(n_samples)`.

## Goals / Non-Goals

**Goals:**

- Embedding-space oversampling with any numeric oversampler.
- Decoding to text as a generator, with a verified distance to the target.

**Non-Goals:**

- Shipping Vec2Text. It can be passed as a `decoder` by the caller.
- A text output on `EmbeddingOverSampler`. Text comes from `TextOverSampler` with an `InterpolationGenerator`.

## Decisions

- `EmbeddingOverSampler` returns embeddings only, so it has no `output` parameter. An imbalanced-learn pipeline step
  must return one consistent type, and the text path already has its sampler.
- Parents are recovered by solving for the convex combination of the nearest minority embeddings to each synthetic
  point, which works for every oversampler without changing it. The library's own oversamplers may later expose their
  parents directly.
- `InterpolationGenerator` takes its own `embedder`, embeds the real texts in `fit`, and embeds each decoded text with
  the same embedder to check its distance, so one encoder defines the target and the check.
- The distance check belongs to the generator, since only it knows the target point. Decodings it drops are counted in
  its `n_rejected_`, and the sampler's filters still apply to the texts it returns.

## Risks / Trade-offs

- Recovering parents is approximate for samplers that deform the space, such as Geometric SMOTE. The decoder verifies
  the distance of the result, so a bad recovery costs a rejected sample, not a wrong one.
- Decoding quality is research-grade, so the documentation marks `InterpolationGenerator` as experimental.
- Open: `TextOverSampler` fits each generator on the texts of one class, while an imbalanced-learn `oversampler`
  needs at least two classes, and some, such as Borderline SMOTE, use the other classes to place samples. To resolve
  before implementation.
