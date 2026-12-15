## Why

The geometric oversamplers of the library work on numeric vectors, so they cannot be applied to text directly. A
frozen encoder maps texts to embeddings where those samplers apply. Choudhary, Thiels, and Salehinejad (IEEE SSCI
2025, <https://arxiv.org/abs/2501.06434>) showed that oversampling in the embedding space of a language model improves
the classifier head on imbalanced text.

Returning text instead of embeddings is unpublished. Vec2Text (Morris et al., EMNLP 2023,
<https://aclanthology.org/2023.emnlp-main.765>) inverts some encoders, and an LLM can write a text whose embedding lands
near a synthetic point. Decoding is a way of generating minority texts, so it belongs in `TextOverSampler`
(`add-text-oversampling`) as a generator, where it shares the filters, the call budget, and the benchmark with every
other generator. That brings SMOTE, Geometric SMOTE, and Simplicial SMOTE to text.

## What Changes

- Add `EmbeddingOverSampler`, which embeds texts with a caller-supplied `embedder`, runs an inner numeric
  `oversampler` in embedding space, and returns the original and synthetic embeddings with their labels.
- Add `InterpolationGenerator`, a conditional generator for `TextOverSampler` that embeds the real texts of every
  class with its own `embedder`, runs an inner numeric oversampler on those embeddings, decodes each synthetic point with a `decoder`, and keeps a
  decoded text only if its embedding lies within `max_decode_distance` of the target point.
- Add `InterpolationPromptDecoder`, which asks a caller-supplied `llm` for a text blending the parent texts of a
  synthetic point in the proportions of their interpolation weights. A caller can pass another decoder, such as
  Vec2Text.

## Capabilities

### New Capabilities

- `embedding-oversampling`: oversampling of text in the embedding space of a frozen encoder, returning embeddings, and
  decoding synthetic embeddings to text as a generator of `TextOverSampler`.

### Modified Capabilities

- `text-oversampling`: `TextOverSampler` fits a conditional generator, one whose `sample` takes the class `y`, once on
  the real texts of every class, and asks it for the texts of each class, as `GenerativeOverSampler` does for tabular
  generators.

## Impact

- New family `imblearn_extra.classification.text.embedding` in the `text` subpackage, which `add-text-oversampling` creates.
  `InterpolationGenerator` imports the generator interface from the public surface of `imblearn_extra.classification.text.generation`.
- Depends on `add-text-oversampling` for the generator interface and the shared LLM runtime, and changes how
  `TextOverSampler` fits conditional generators.
- The inner oversampler can be any library or imbalanced-learn oversampler, including `SimplicialSMOTE` once
  `add-simplicial-smote` lands.
- Registers its estimators in the estimator-check harness, so they pass the scikit-learn and imbalanced-learn checks
  from the start.
