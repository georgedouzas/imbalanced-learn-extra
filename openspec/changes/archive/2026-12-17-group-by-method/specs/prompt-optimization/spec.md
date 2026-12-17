# Spec Delta

## MODIFIED Requirements

### Requirement: Textual gradient optimizer

`TextualGradientOptimizer`, public in `imblearn_extra.classification.generative.llm`, SHALL take a caller-supplied
`llm`, SHALL ask it for a critique of the prompt from the feedback, the textual gradient, and SHALL ask it for a
rewritten prompt from the critique that keeps the placeholders found in the prompt, returning the rewritten prompt
from `step`.

#### Scenario: Critique then rewrite

- **WHEN** `step` runs with a recording fake LLM
- **THEN** the first call holds the prompt and the feedback, the second holds the prompt and the critique, and the
  returned prompt is the response of the second call
