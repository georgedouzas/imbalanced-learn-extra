# user-guide Specification

## Purpose

TBD - created by archiving change fix-user-guide-examples. Update Purpose after archive.

## Requirements

### Requirement: Runnable examples

Every doctest example of the user guide SHALL run in order in one namespace and match its shown output, and the test
suite SHALL run them.

#### Scenario: The guide runs

- **WHEN** the test suite runs
- **THEN** every example of `docs/overview/user_guide.md` runs without error and prints its shown output

#### Scenario: A broken example fails the suite

- **WHEN** an example of the guide raises or prints other output than it shows
- **THEN** the test suite fails and names the line of the example
