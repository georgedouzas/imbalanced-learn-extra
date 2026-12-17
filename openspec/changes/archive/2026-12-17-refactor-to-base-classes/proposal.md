# Proposal

## Why

Classes that do the same job repeat the same code instead of sharing a base class, as scikit-learn and imbalanced-learn
do, and several small modules serve a single sibling. The repetition has already led to defects: the same check exists
in one LLM sampler and is missing in another, and three components change the objects their caller passed.

## What Changes

Defects:

- `InterpolationGenerator` and the prompt optimization clone the `decoder` and the `prompt_optimizer` on fit, and
  expose the clones as `decoder_` and `prompt_optimizer_`. A second fit starts with a full call budget and an empty
  critique history.
- `ClusterOverSampler` fits clones of the steps of a pipeline passed as `oversampler`, not the steps themselves.
- Every LLM component checks its template before the first call and raises `InvalidTemplateError`, a `ValueError`.
- `TextOverSampler` keeps no copy of the training data or of its working state after `fit_resample`.

Base classes:

- `BaseClusterOverSampler` holds the cluster flow of `ClusterOverSampler`, `KMeansSMOTE`, and `BaseSOMO`, and
  `BaseSOMO` holds what `SOMO` and `GeometricSOMO` share.
- `BaseIterativeOverSampler` holds the rounds, the missing counts, and the warning of `GenerativeOverSampler`,
  `CuratedOverSampler`, `TextOverSampler`, and `LLMTabularOverSampler`.
- `BaseTextOverSampler` holds the text validation and tags of `TextOverSampler` and `EmbeddingOverSampler`.
- `BaseGenerator` holds the validation, seeding, and fitted checks of the three tabular generators.
- `PromptOptimizationMixin` checks templates itself, and `BaseSimplicialSMOTE` loses its underscore and becomes
  abstract.

Modules and smaller issues:

- Merge the 24 modules of six families into 15.
- Move the repeated dense conversion, stacking, and seed bound to `utils`.
- Make the round size of a refining generator public, so a custom generator can use it.
- Support a pipeline as the `oversampler` of `ClusterOverSampler` for good, and remove its deprecation warning.
- Split the three longest methods, and run the skipped docstring examples.
- Amend the constitution with a rule for shared base classes and a rule against needless modules.

Breaking changes:

- **BREAKING**: `KMeansSMOTE`, `SOMO`, and `GeometricSOMO` are no longer instances of `ClusterOverSampler`.
- **BREAKING**: `MissingMethodError` is removed. A component without a required method raises scikit-learn's
  `InvalidParameterError`.
- **BREAKING**: `PromptGenerator` rejects a template whose fields are not exactly `{label}`, `{examples}`, and
  `{n_samples}`.

Every other public import, parameter, and output for a fixed seed stays the same.

## Capabilities

### New Capabilities

### Modified Capabilities

- `cluster-oversampling`: the ready-made samplers are not `ClusterOverSampler` instances, and a pipeline as the
  `oversampler` is supported instead of deprecated.
- `estimator-compliance`: fitting leaves the components passed as parameters unchanged.
- `generative-oversampling`: a generator without `fit` or `sample` raises `InvalidParameterError`.
- `llm-generation-runtime`: the call budget starts again at every fit.
- `llm-tabular-oversampling`: the warning reports the counts reached per class, as in the other samplers.
- `prompt-optimization`: templates are checked before the first call, and a wrong optimizer raises
  `InvalidParameterError`.
- `text-oversampling`: the sampler keeps no training data, and the round size of a refining generator is public.

## Impact

- Code: all of `src/imblearn_extra` except `regression/_relevance.py`.
- Tests: merged to mirror the new modules, with a regression test for each defect.
- Docs: the user guide sections on clustering pipelines, text generators, and errors.
- Constitution: version 3.2.0.
- Dependencies: none.
