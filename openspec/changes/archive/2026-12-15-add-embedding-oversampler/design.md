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
- An imbalanced-learn pipeline skips samplers when it predicts, so `EmbeddingOverSampler` cannot stand in for the
  vectorizer of a pipeline: the test texts would reach the classifier unembedded. It builds an oversampled embedding
  training set for a classifier head. In a pipeline, a transformer embeds the texts and the numeric oversampler follows
  it, which the user guide shows.
- Parents are recovered by solving for the convex combination of the nearest minority embeddings to each synthetic
  point, which works for every oversampler without changing it. The library's own oversamplers may later expose their
  parents directly.
- `InterpolationGenerator` takes its own `embedder`, embeds the real texts in `fit`, and embeds each decoded text with
  the same embedder to check its distance, so one encoder defines the target and the check.
- `TextOverSampler` fits each generator on the texts of one class, while an imbalanced-learn oversampler needs at
  least two classes, and some, such as Borderline SMOTE, use the other classes to place samples. A generator whose
  `sample` takes a `y` argument is conditional, as in `GenerativeOverSampler`. `TextOverSampler` fits one clone of a
  conditional generator on the non-held-out texts of every class, exposes it in `generators_` under every class to
  oversample, and asks it for the texts of a class with `sample(n_samples, y=label)`. Other generators keep one clone
  per class. `InterpolationGenerator` is conditional: `sample(n_samples, y)` runs the oversampler with a strategy of
  `n_samples` new points for `y` alone, on the embeddings of every class.
- Parents are found by non-negative least squares on the `n_parents` nearest real embeddings of the class to each
  synthetic point, with a heavily weighted row forcing the weights to sum to one. In an embedding space of more
  dimensions than parents, the convex combination is unique, so SMOTE's two parents are recovered exactly. Weights
  below 1e-3 are dropped and the rest renormalized.
- Without a `max_decode_distance`, a decoded text is kept when its embedding is no farther from the target point than
  the farthest parent, so the decoding must land inside the neighborhood it was asked for.
- `InterpolationPromptDecoder` reaches the `llm` through the shared runtime, with `max_calls` and `memory`. When the
  budget is spent, `CallBudgetExhaustedError` reaches `TextOverSampler`, which stops asking for that class.
- The distance check belongs to the generator, since only it knows the target point. Decodings it drops are counted in
  its `n_rejected_`, and the sampler's filters still apply to the texts it returns.

## Measured Results

The benchmark in `benchmark/results.md`, with balanced classes of 75 texts, an LSA encoder, and Claude Haiku, found
SMOTE on the embeddings level with SMOTE on TF-IDF features. `InterpolationGenerator` was far below `PromptGenerator`
on SMS, 0.627 against 0.901 balanced accuracy, and level with it on 20 Newsgroups, 0.613 against 0.625. It stays
experimental.

## Risks / Trade-offs

- Recovering parents is approximate for samplers that deform the space, such as Geometric SMOTE. The decoder verifies
  the distance of the result, so a bad recovery costs a rejected sample, not a wrong one.
- Decoding quality is research-grade, so the documentation marks `InterpolationGenerator` as experimental.
- A conditional generator shares one `max_calls` budget across the classes it writes for, while per-class generators
  have one each. The user guide states it.
