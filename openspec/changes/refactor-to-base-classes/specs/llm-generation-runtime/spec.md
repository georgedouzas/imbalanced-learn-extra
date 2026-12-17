# Spec Delta

## ADDED Requirements

### Requirement: Call budget per fit

The budget of `max_calls` SHALL start again at every fit of the estimator that uses the LLM component.

#### Scenario: Refit after the budget is spent

- **WHEN** an `InterpolationGenerator` whose decoder has `max_calls=3` spends its budget, is fitted again, and samples
  three texts
- **THEN** the three calls are made and no `CallBudgetExhaustedError` is raised
