# test-suite Specification

## Purpose

Keep the tests bound to the behavior users see, so private code can change without changing a test.

## Requirements

### Requirement: Tests use the public surface

The tests SHALL import names of the package only from its public modules and the `__init__` surfaces, and SHALL NOT
import a name from a private module or call a private method of a public estimator, so a private helper can be renamed,
merged, or moved without changing a test. A docstring example SHALL import only public names.

#### Scenario: No private import

- **WHEN** the imports of every file under `tests` are listed
- **THEN** none of them names a module of `imblearn_extra` whose path has a part that starts with an underscore

#### Scenario: No private doctest import

- **WHEN** the docstring examples under `src` are listed
- **THEN** none of them imports from a module whose path has a part that starts with an underscore
