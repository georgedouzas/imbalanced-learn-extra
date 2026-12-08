## ADDED Requirements

### Requirement: Declared lower bounds work

The package SHALL import and pass its tests with the lowest version of every direct dependency its manifest allows.

#### Scenario: Lowest direct versions

- **WHEN** the CI job installs the dependencies with the lowest direct resolution and runs the tests
- **THEN** the tests pass
