## ADDED Requirements

### Requirement: Generator protocol

The runtime SHALL define a generator as a callable taking a prompt and a number of samples and returning a list of
strings, and SHALL validate the returned value, raising a named error that states the expected type when it is wrong.

#### Scenario: Wrong return type

- **WHEN** a generator returns a string instead of a list of strings
- **THEN** a named error is raised that names the generator and the expected return type

### Requirement: Call budget

Every LLM-based sampler SHALL accept `max_calls` and SHALL stop calling the generator when it is reached, warning with
the number of samples obtained per class.

#### Scenario: Budget exhausted

- **WHEN** the budget is reached before the strategy is met
- **THEN** no further generator call happens and a warning reports the obtained counts

### Requirement: Response cache

The runtime SHALL accept an optional cache mapping from a prompt and a sample index to a response, so a run with the
same prompts and cache reproduces its outputs without calling the generator.

#### Scenario: Cached rerun

- **WHEN** a sampler runs twice with the same data, `random_state`, and a filled cache
- **THEN** the second run makes no generator call and returns the same output
