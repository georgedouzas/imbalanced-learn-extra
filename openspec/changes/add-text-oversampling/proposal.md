## Why

The library oversamples numeric feature vectors, so it cannot help the most common imbalanced task today, text
classification, where minority classes such as rare intents, fraud reports, or adverse events have a few dozen
examples. imbalanced-learn does not fill the gap. `RandomOverSampler` duplicates texts, and a vectorizer followed by
`SMOTE` in a pipeline makes synthetic vectors that no text corresponds to. Neither writes a new minority text.

There are several ways to write one. A large language model prompted with real examples brings prior knowledge of the
domain that interpolation cannot. Interpolation in the embedding space of a frozen encoder, decoded back to text, stays
close to the data. Every way needs the same loop around it: generate candidates, reject those that are off-label, near
copies, or outside the support of the class, and generate again until the sampling strategy is met. Li et al. (EMNLP
2023, <https://aclanthology.org/2023.emnlp-main.647>) found that synthetic texts help less as the task gets more
subjective, so the filtering matters as much as the generation.

Building that loop once, with the generator as a parameter, lets every generator share the filters, the call budget,
and the benchmark. Prompt optimization (`add-prompt-optimization`) and embedding interpolation
(`add-embedding-oversampler`) then plug in as generators instead of being samplers of their own.

## What Changes

- Add `TextOverSampler`, which takes raw texts and labels and returns them with synthetic minority texts appended. It
  embeds the texts with a caller-supplied `embedder`, asks a `generator` for candidates of each class the sampling
  strategy names, keeps the candidates that pass every filter of `filters`, and repeats for at most `max_rounds`.
- Add the generator interface: a scikit-learn estimator with `fit(X, y)` on the real texts and
  `generate(target_class, n_samples)` returning a list of strings. The sampler clones it, seeds it from its own
  `random_state`, and fits it, as `ClusterOverSampler` does with its inner estimators.
- Add `PromptGenerator`, which writes a few-shot prompt from `n_seed_examples` real texts of the target class with a
  `template` and asks a caller-supplied `llm` callable for new texts.
- Add the filter interface and three default filters:
  - `FidelityFilter`, a proxy classifier on embeddings of the real texts assigns the candidate the target class with
    probability at least `threshold`,
  - `NoveltyFilter`, the candidate's embedding is not a near duplicate of a real or an already accepted text,
  - `SupportFilter`, its distance to the nearest real texts of the class stays within the spread of the class.
- Record every candidate with its class, round, outcome, and the filter that rejected it in `history_`.
- Add the shared LLM runtime used by every LLM-based component: the LLM protocol, a call budget, and response caching
  through a joblib `memory` as in scikit-learn.

## Capabilities

### New Capabilities

- `text-oversampling`: oversampling of text classification data with a pluggable generator, filtered for label
  fidelity, novelty, and support.
- `llm-generation-runtime`: the caller-supplied LLM protocol, the call budget, and the response caching shared by the
  LLM-based components.

### Modified Capabilities

## Impact

- New data-type subpackage `src/imblearn_extra/text/` with the family `imblearn_extra.text.generation`, and the shared
  runtime and named errors in the top-level public modules `src/imblearn_extra/utils.py` and
  `src/imblearn_extra/errors.py`, with the errors re-exported from `imblearn_extra`.
- Depends on `restructure-by-data-type` for the layout.
- The default install gains no dependency, since the LLM and the embedder are callables the caller passes.
- Network calls happen only inside the callables the caller supplies, so tests use fakes and recorded responses.
- `add-prompt-optimization`, `add-embedding-oversampler`, and `add-llm-tabular-oversampler` build on this change.
- Registers its estimators in the estimator-check harness, so they pass the scikit-learn and imbalanced-learn checks
  from the start.
