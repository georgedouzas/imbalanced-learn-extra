# llm-generation-runtime Specification

## Purpose

Call caller-supplied LLMs the same way in every method, with output checks, a call budget, and caching.

## Requirements

### Requirement: LLM protocol

The runtime SHALL define an LLM as a callable taking a prompt and a number of samples and returning a list of strings,
and SHALL validate the returned value, raising a named error that states the expected type when it is wrong.

#### Scenario: Wrong return type

- **WHEN** an LLM callable returns a string instead of a list of strings
- **THEN** a named error is raised that names the callable and the expected return type

### Requirement: Call budget

Every fitted component that calls an LLM SHALL accept `max_calls` and SHALL stop calling the LLM when it is reached,
and the sampler that uses the component SHALL stop asking it for samples, go on with the other classes, and warn with
the number of samples obtained per class.

#### Scenario: Budget exhausted

- **WHEN** the budget is reached before the sampling strategy is met
- **THEN** no further LLM call happens and a warning reports the obtained counts

### Requirement: Response caching

Every component that calls an LLM SHALL accept `memory`, a joblib cache location as in scikit-learn, and SHALL cache
each response keyed by the prompt, the number of samples, and the request number, so a run with the same prompts and
`memory` reproduces its outputs without calling the LLM. A cached response SHALL NOT count against `max_calls`.

#### Scenario: Cached rerun

- **WHEN** a sampler runs twice with the same data, `random_state`, and the same `memory`
- **THEN** the second run makes no LLM call and returns the same output

### Requirement: Call budget per fit

The budget of `max_calls` SHALL start again at every fit of the estimator that uses the LLM component.

#### Scenario: Refit after the budget is spent

- **WHEN** an `InterpolationGenerator` whose decoder has `max_calls=3` spends its budget, is fitted again, and samples
  three texts
- **THEN** the three calls are made and no `CallBudgetExhaustedError` is raised
