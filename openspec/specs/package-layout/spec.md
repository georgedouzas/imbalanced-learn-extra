# package-layout Specification

## Purpose

Group the public names by task and method, and keep every import pointing one way.

## Requirements

### Requirement: Import surface by method

The package SHALL group its public names by task, then by method, each family subpackage exposing one flat surface. The
classification families SHALL be `smote`, `clover`, and, inside the group `generative` of the methods that ask for
samples until each class is full, `models`, `curation`, `llm`, and `text`. An estimator that works on any data type
SHALL be exposed from its task's surface.

#### Scenario: Family surfaces

- **WHEN** a user runs `from imblearn_extra.classification.clover import KMeansSMOTE, SOM, DensityDistributor`,
  `from imblearn_extra.classification.smote import GeometricSMOTE`, and
  `from imblearn_extra.classification.generative.text import EmbeddingOverSampler, TextOverSampler`
- **THEN** the imports succeed without a warning, and each class behaves as before the move

### Requirement: Old paths removed

The import paths of 0.3.0 under `imblearn_extra.clover` and `imblearn_extra.gsmote`, of 0.4.0 under
`imblearn_extra.tabular` and `imblearn_extra.text`, and of 0.5.0 and 0.6.0 under
`imblearn_extra.classification.tabular` and `imblearn_extra.classification.text`, SHALL no longer exist.

#### Scenario: Old path fails

- **WHEN** a user runs `from imblearn_extra.classification.tabular.clover import KMeansSMOTE`
- **THEN** a `ModuleNotFoundError` is raised

### Requirement: Shared modules serve every package beside them

Modules shared by more than one task, such as the type aliases, SHALL be private modules at the top level of the
package, and no `core` subpackage SHALL exist. A task subpackage SHALL NOT import another task. A family subpackage
SHALL import a sibling family only through its public surface and without a cycle.

#### Scenario: Base of a group

- **WHEN** the imports of the families of `imblearn_extra.classification.generative` are listed
- **THEN** every family imports the `_base` module of the group, and `imblearn_extra.classification` has no `_base`
  module

#### Scenario: Imports between families

- **WHEN** the imports between the classification families are listed
- **THEN** `clover` reaches `smote` and `text` reaches `llm`, each through the public surface, and there is no other

#### Scenario: LLM code in one family

- **WHEN** a user runs
  `from imblearn_extra.classification.generative.llm import LLMTabularOverSampler, TextualGradientOptimizer, ask_llm`
- **THEN** the import succeeds, and `from imblearn_extra.utils import ask_llm` raises an `ImportError`

### Requirement: Base modules serve every module beside them

Every base class SHALL live in a `_base` module, which SHALL hold as few base classes as the shared logic allows. Every
module beside a `_base` module SHALL define a class that inherits from one of its classes, and every subpackage beside
it SHALL hold such a module.

#### Scenario: Every module beside a base inherits from it

- **WHEN** the classes of the modules beside each `_base` module, and of the subpackages beside it, are listed
- **THEN** every module and every subpackage holds a class that inherits from a class of that `_base` module, and
  `GeometricSMOTE` and `SimplicialSMOTE` share `BaseSMOTE`
