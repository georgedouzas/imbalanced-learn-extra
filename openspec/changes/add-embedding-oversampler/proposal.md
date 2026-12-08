## Why

The geometric oversamplers of the library work on numeric vectors, so they cannot be applied to text directly. A
frozen encoder maps texts to embeddings where those samplers apply. Choudhary, Thiels, and Salehinejad (IEEE SSCI
2025, <https://arxiv.org/abs/2501.06434>) showed that oversampling in the embedding space of a language model improves
the classifier head on imbalanced text. Returning text instead of embeddings is unpublished. Vec2Text (Morris et al.,
EMNLP 2023, <https://aclanthology.org/2023.emnlp-main.765>) inverts some encoders, and an LLM can write a text whose
embedding lands near a synthetic point. Bringing SMOTE, Geometric SMOTE, and Simplicial SMOTE to text this way is new.

## What Changes

- Add `EmbeddingOverSampler`, which embeds texts with a caller-supplied `embedder`, runs an inner numeric oversampler
  in embedding space, and returns either the embeddings with the synthetic ones, or texts.
- For `output='text'`, decode each synthetic point with a caller-supplied `decoder`. The library provides an
  interpolation-prompting decoder that asks a generator for a text blending the parent texts and keeps it only if its
  embedding lies within `max_decode_distance` of the target point.

## Capabilities

### New Capabilities

- `embedding-oversampling`: oversampling of text in the embedding space of a frozen encoder, returning embeddings or
  decoded texts.

### Modified Capabilities

## Impact

- New module in `src/imblearn_extra/text/`, which `add-llm-text-oversampler` creates.
- Depends on the shared LLM runtime of `add-llm-text-oversampler` for the interpolation-prompting decoder.
- The inner oversampler can be any library or imbalanced-learn oversampler, including `SimplicialSMOTE` once
  `add-simplicial-smote` lands.
- Registers its estimators in the estimator-check harness that `comply-with-estimator-checks` adds, so they pass
  the scikit-learn and imbalanced-learn checks from the start.
