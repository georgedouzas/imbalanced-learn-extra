## Why

The library oversamples numeric feature vectors, so it cannot help the most common imbalanced task today, text
classification, where minority classes such as rare intents, fraud reports, or adverse events have a few dozen
examples. A large language model can write new minority texts, and it brings prior knowledge of the domain that
interpolation cannot. Zero-shot generation alone is not enough. Li et al. (EMNLP 2023,
<https://aclanthology.org/2023.emnlp-main.647>) found that synthetic texts help less as the task gets more subjective,
and that models trained on them trail models trained on real data. The generation prompt therefore has to be tuned
against the real data of the task.

TextGrad (Yuksekgonul et al., Nature 2025, <https://www.nature.com/articles/s41586-025-08661-4>) optimizes a prompt by
backpropagating textual feedback from a loss. Gen-n-Val (<https://arxiv.org/abs/2506.04676>) uses it to refine
image-generation prompts. No published method optimizes the prompt of a text oversampler against the downstream
classifier, so this change is a new algorithm and a candidate for a publication.

## What Changes

- Add `LLMTextOverSampler`, which takes raw texts and labels and returns them with synthetic minority texts appended.
- For each minority class, split the real texts into seed examples shown to the model and a validation split the model
  never sees, generate batches with a prompt, and keep a text only when it passes three filters:
  - label fidelity, a proxy classifier on embeddings of the real texts assigns it the target class with probability at
    least `fidelity_threshold`,
  - novelty, its embedding is not a near duplicate of a real or an already accepted text,
  - support, its distance to the nearest real texts of the class stays within the spread of the class.
- Optionally optimize the prompt with a `prompt_optimizer`. The loss is the minority recall of the proxy classifier,
  retrained on real and accepted texts, on the validation split. The textual feedback lists misclassified validation
  texts, rejected samples with the filter that rejected them, and acceptance and diversity statistics. The prompt with
  the best validation loss is kept.
- Add `TextGradPromptOptimizer`, the TextGrad adapter, behind the optional extra `textgrad`.
- Add the shared LLM runtime used by every LLM-based sampler: the generator protocol, a call budget, and an optional
  response cache.

## Capabilities

### New Capabilities

- `llm-text-oversampling`: oversampling of text classification data with an LLM, filtered for label fidelity,
  novelty, and support, with an optional prompt optimization against the real data.
- `llm-generation-runtime`: the caller-supplied generator protocol, the call budget, and the response cache shared by
  the LLM-based samplers.

### Modified Capabilities

## Impact

- New subpackage `src/imblearn_extra/text/` and the shared runtime in `src/imblearn_extra/core/`.
- New optional extra `textgrad` for the adapter. The default install gains no dependency, since the model and the
  embedder are callables the caller passes.
- Network calls happen only inside the callables the caller supplies, so tests use fakes and recorded responses.
- Registers its estimators in the estimator-check harness that `comply-with-estimator-checks` adds, so they pass
  the scikit-learn and imbalanced-learn checks from the start.
