## Context

imbalanced-learn validates `X` as a numeric two-dimensional array, so a text sampler must bypass that validation while
keeping the `fit_resample` contract, as `FunctionSampler(validate=False)` does. The constitution requires that a
credential or a choice of model stays with the caller and that a capability needing a network call lives behind an
optional extra.

## Goals / Non-Goals

**Goals:**

- A text oversampler usable inside an imbalanced-learn `Pipeline` in front of a text vectorizer.
- A prompt-optimization loop that is provider-agnostic, auditable, and bounded in cost.

**Non-Goals:**

- Fine-tuning a model.
- Shipping a client for any provider.

## Decisions

- `generator`, `embedder`, and the optional `judge` are callables. The default proxy classifier is a logistic
  regression on the embeddings of the real texts, retrained on real and accepted texts for the loss.
- `TextGradPromptOptimizer` wraps a TextGrad engine the caller builds. The prompt is a TextGrad variable, the loss is a
  textual critique built from the failure cases, and the step is TextGrad's optimizer step. GEPA is a possible second
  adapter behind its own extra.
- Each class gets its own prompt, since the failure cases differ per class.
- The validation split lives inside `fit_resample`, so the method stays leak-free inside cross-validation of a
  pipeline. The documentation states that calling it on the full dataset before splitting leaks the validation data.
- The runtime of budget, cache, and generator protocol goes in `core`, so the tabular LLM sampler reuses it.

## Risks / Trade-offs

- The proxy loss can be gamed, giving texts that please the proxy but are not useful. Keeping the best prompt on the
  validation split and the novelty and support filters limit it.
- LLM sampling is not reproducible across provider versions. The cache and `history_` make a run auditable and
  replayable.
- Minority texts are sent to the caller's model provider. The documentation states this privacy cost once, in the
  user guide.
