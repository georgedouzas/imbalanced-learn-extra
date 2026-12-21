# Spec Delta

## MODIFIED Requirements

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

## ADDED Requirements

### Requirement: Base modules serve every module beside them

Every base class SHALL live in a `_base` module, which SHALL hold as few base classes as the shared logic allows. Every
module beside a `_base` module SHALL define a class that inherits from one of its classes, and every subpackage beside
it SHALL hold such a module.

#### Scenario: Every module beside a base inherits from it

- **WHEN** the classes of the modules beside each `_base` module, and of the subpackages beside it, are listed
- **THEN** every module and every subpackage holds a class that inherits from a class of that `_base` module, and
  `GeometricSMOTE` and `SimplicialSMOTE` share `BaseSMOTE`
