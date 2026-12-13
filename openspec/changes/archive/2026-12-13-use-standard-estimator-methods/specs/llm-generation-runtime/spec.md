## MODIFIED Requirements

### Requirement: Call budget

Every fitted component that calls an LLM SHALL accept `max_calls` and SHALL stop calling the LLM when it is reached,
and the sampler that uses the component SHALL stop asking it for samples, go on with the other classes, and warn with
the number of samples obtained per class.

#### Scenario: Budget exhausted

- **WHEN** the budget is reached before the sampling strategy is met
- **THEN** no further LLM call happens and a warning reports the obtained counts
