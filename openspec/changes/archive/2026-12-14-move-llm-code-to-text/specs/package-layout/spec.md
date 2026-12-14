## MODIFIED Requirements

### Requirement: Flat shared modules

Modules shared by more than one task, such as the type aliases, SHALL be private modules at the top level of the
package, and no `core` subpackage SHALL exist. A helper SHALL sit in the lowest package that holds all its users. A task
subpackage SHALL NOT import another task. The `tabular` data type MAY import the public surface of the `text` data type,
and `text` SHALL NOT import `tabular`. A family subpackage SHALL import a sibling family only through its public
surface and without a cycle.

#### Scenario: Imports stay inside the data type

- **WHEN** the imports of `imblearn_extra.classification.tabular` are listed
- **THEN** none of them reaches another task, the only import from `text` is `imblearn_extra.classification.text.llm`,
  `clover` reaches `smote` only through `imblearn_extra.classification.tabular.smote`, `smote` does not import
  `clover`, and the type aliases come from `imblearn_extra._types`

#### Scenario: Text does not import tabular

- **WHEN** the imports of `imblearn_extra.classification.text` are listed
- **THEN** none of them reaches `imblearn_extra.classification.tabular`

#### Scenario: LLM code under text

- **WHEN** a user runs `from imblearn_extra.classification.text.llm import TextualGradientOptimizer, ask_llm`
- **THEN** the import succeeds, and `from imblearn_extra.utils import ask_llm` raises an `ImportError`
