## Why

The constitution requires a test to use the public API the way a user does, and never to import a private name from a
private module. Eight test files break this rule: they import helpers from `curation._dynamics`, `tabular.llm._rows`,
`tabular.llm._optimization`, `smote._simplicial_smote`, `generative._generators`, `embedding._parents`,
`generation._optimization`, and `regression._relevance`. A test bound to a private helper breaks when the helper is
renamed or merged, although no user-visible behavior changed.

## What Changes

- Rewrite each of these tests to reach the behavior through the public estimator that uses the helper: its output, its
  fitted attributes, its warnings, or the prompts and feedback it sends to a fake LLM or optimizer.
- Test the prompt refinement of `PromptGenerator` through `TextOverSampler`, instead of calling its private `_refine`
  and reading its private `_template`.
- Remove the docstring examples of the helpers in private modules that nothing re-exports, since the doctest run is
  part of the test suite and those examples import private modules.
- Keep the coverage of every source module at least at its current level.
- Change no source behavior. Where a behavior cannot be reached through the public API, report it instead of making the
  helper public.

## Capabilities

### New Capabilities

- `test-suite`: the tests reach the package only through its public surface.

### Modified Capabilities

## Impact

- Tests: `tests/classification/tabular/curation/test_dynamics.py`, `tests/classification/tabular/llm/test_rows.py`,
  `tests/classification/tabular/llm/test_optimization.py`, `tests/classification/tabular/smote/test_simplicial_smote.py`,
  `tests/classification/tabular/generative/test_generators.py`, `tests/classification/text/embedding/test_parents.py`,
  `tests/classification/text/generation/test_optimization.py`, and `tests/regression/test_relevance.py`.
- Tests: also `tests/classification/text/generation/test_prompt.py` and `tests/classification/text/llm/test_base.py`.
- Source: the docstrings of `curation/_dynamics.py`, `tabular/llm/_rows.py`, `tabular/llm/_optimization.py`,
  `embedding/_parents.py`, and `generation/_optimization.py`. No behavior changes.
