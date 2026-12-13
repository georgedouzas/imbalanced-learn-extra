## Why

The text oversampling components invent two methods that scikit-learn already names. A generator writes texts with
`generate(target_class, n_samples)`, where scikit-learn's generative models, such as `GaussianMixture` and
`KernelDensity`, draw new samples with `sample(n_samples)`. A filter judges a candidate with
`reject(embedding, target_class, accepted)` and returns a reason string, where scikit-learn's outlier detectors, such as
`IsolationForest` and `LocalOutlierFactor(novelty=True)`, return 1 for an inlier and -1 for an outlier from
`predict(X)`, and estimators that grow with new data take it through `partial_fit(X)`.

Both methods take a `target_class` only because one generator and one filter serve every class. Fitting one clone per
class removes the argument and leaves the standard methods.

## What Changes

- **BREAKING**: generators expose `sample(n_samples)` instead of `generate(target_class, n_samples)`. The sampler fits
  one clone of the generator per class to oversample, on the real texts of that class, and exposes them as
  `generators_`, a dict from class to fitted generator, instead of `generator_`. `PromptGenerator` names in its prompts
  the classes of the labels it was fitted on.
- **BREAKING**: filters expose `predict(X)`, returning 1 for a candidate they accept and -1 for one they reject,
  instead of `reject(embedding, target_class, accepted)`. The sampler fits one clone of each filter per class to
  oversample, on the embeddings of all real texts and a `y` that marks the texts of that class, and exposes them as
  `filters_`, a dict from class to list of fitted filters. `NoveltyFilter` takes the accepted candidates through
  `partial_fit(X)`, which the sampler calls after accepting a candidate.
- **BREAKING**: `history_` records as `reason` the class name of the filter that rejected a candidate, such as
  `'NoveltyFilter'`, instead of `'novelty'`.
- **BREAKING**: `max_calls` of `PromptGenerator` caps the calls of each fitted generator, so each class has its own
  budget. A class whose budget is spent gets no more rounds, and the other classes go on.
- No deprecation period, as for the restructure.

## Capabilities

### New Capabilities

### Modified Capabilities

- `text-oversampling`: the generator and filter methods, the per-class clones, and the recorded reason.
- `llm-generation-runtime`: the call budget is per fitted component.

## Impact

- `src/imblearn_extra/text/generation/_sampler.py`, `_prompt.py`, and `_filters.py`.
- `tests/text/generation/`.
- `docs/overview/user_guide.md` and `docs/examples/plot_text_oversampling.py`.
- The plans `add-embedding-oversampler` and `add-prompt-optimization`, which name the old methods.
