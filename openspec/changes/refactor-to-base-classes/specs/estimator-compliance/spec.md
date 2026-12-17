# Spec Delta

## ADDED Requirements

### Requirement: Fitting leaves the passed components unchanged

Every estimator of the package SHALL fit clones of the components it receives as parameters, SHALL expose them as
learned attributes, and SHALL NOT change the objects the caller passed, so a second fit gives what the first gave.

#### Scenario: Decoder of the interpolation generator

- **WHEN** `InterpolationGenerator` is fitted and sampled with an `InterpolationPromptDecoder`
- **THEN** `decoder_` holds the number of calls, and the decoder the caller passed has no `n_calls_`

#### Scenario: Prompt optimizer of the tabular sampler

- **WHEN** `LLMTabularOverSampler` runs `fit_resample` twice with the same `TextualGradientOptimizer`
- **THEN** `prompt_optimizer_.critiques_` has the same length after both runs, and the optimizer the caller passed has
  no `critiques_`
