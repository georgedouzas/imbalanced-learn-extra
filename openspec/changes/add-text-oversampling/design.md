## Context

imbalanced-learn validates `X` as a numeric two-dimensional array, so a text sampler must bypass that validation while
keeping the `fit_resample` contract, as `FunctionSampler(validate=False)` does. The constitution requires that a
credential or a choice of model stays with the caller and that a capability needing a network call lives behind an
optional extra.

Two earlier plans each had their own generate, filter, and refill loop: the LLM text sampler, with prompt optimization
built in, and the text output of the embedding sampler. This change extracts the loop they shared.

## Goals / Non-Goals

**Goals:**

- One text oversampler, usable inside an imbalanced-learn `Pipeline` in front of a text vectorizer, whose generation
  strategy is a parameter.
- Filters and a call budget that every generator shares, so generators can be compared on equal terms.

**Non-Goals:**

- Prompt optimization, which `add-prompt-optimization` adds as an option of `PromptGenerator`.
- Embedding interpolation, which `add-embedding-oversampler` adds as a generator.
- A generator that needs no LLM, such as paraphrasing or word-level edits. It fits the interface and can follow as its
  own change, giving a free baseline.
- Fine-tuning a model, or shipping a client for any provider.

## Decisions

- The generator is a scikit-learn estimator, not a callable, so it holds its settings as parameters and what it
  learns from the real texts as fitted attributes. The sampler clones it once per fit, sets its `random_state` when it
  has one and it is `None`, fits it on the real texts, and exposes it as `generator_`, so a call budget counts across
  classes.
- A generator that needs embeddings takes its own `embedder` parameter, so the interface stays `fit(X, y)` and
  `generate(target_class, n_samples)`.
- A filter is an object fitted on the embeddings and labels of the real texts, which returns, for each candidate, either
  nothing or the reason it rejects it. The novelty filter also sees the texts accepted so far.
- The default proxy classifier of `FidelityFilter` is a logistic regression with balanced class weights on the
  embeddings of the real texts. Unweighted, it is trained on the imbalanced data and rarely gives a minority candidate
  the probability `threshold`, so the filter would reject the very texts the sampler needs.
- `filters=None` uses the three default filters, and an empty list accepts every candidate, so the effect of filtering
  can be measured.
- A round asks for the number of samples still missing per class. When `max_rounds` stops the loop first, the sampler
  warns with the counts obtained per class.
- The runtime of LLM protocol, budget, and caching goes in the top-level module `utils.py`, so the tabular LLM sampler
  reuses it without importing from `text`. The named errors go in the public top-level `errors.py`, which this change
  creates.
- `TextOverSampler`, `PromptGenerator`, and the filters form one family, `imblearn_extra.text.generation`, which
  `add-prompt-optimization` extends.

## Risks / Trade-offs

- The proxy classifier can be fooled, so texts can please it without being useful. The novelty and support filters limit
  this, and `add-prompt-optimization` measures usefulness on held-out real texts.
- LLM sampling is not reproducible across provider versions. The `memory` cache and `history_` make a run
  auditable and replayable.
- Minority texts are sent to the caller's model provider. The documentation states this privacy cost once, in the
  user guide.
