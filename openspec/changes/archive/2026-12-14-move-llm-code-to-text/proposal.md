## Why

The package splits first by task, `classification` and `regression`, and then classification by data type, `tabular`
and `text`. The LLM code does not follow this split. `ask_llm`, `check_strings`, and `template_fields` sit in the
top-level `utils`, which both tasks share, although only classification calls an LLM. The prompt optimizer sits in
`classification` itself, which holds no other code. An LLM reads and writes text, and the tabular LLM sampler writes its
rows as text lines before it calls the model, so the LLM code belongs to `text`, and `tabular` uses it from there.
Two smaller problems sit next to it: the `embedding` family imports private names of the `generation` family, and the
tabular helper `share_of_other_classes` sits in the top-level `utils`.

## What Changes

- Add the public family `imblearn_extra.classification.text.llm`, which exports `ask_llm`, `check_strings`,
  `template_fields`, `PromptOptimizationMixin`, and `TextualGradientOptimizer`.
  - `_calls.py` holds `ask_llm` and `check_strings`, and `_templates.py` holds `template_fields`, all moved from
    `utils`.
  - `_base.py` holds `PromptOptimizationMixin`, and imports no sibling.
  - `_optimizer.py` holds `TextualGradientOptimizer` and its prompts.
- Make `check_optimizer` and `format_feedback` private, and test them through `TextualGradientOptimizer` and the
  samplers.
- Remove `imblearn_extra.classification._prompt_optimization`. `classification/__init__.py` keeps its docstring only.
- Let `tabular` import the public surface of `text`, and never the reverse. `tabular.llm` imports the LLM code from
  `imblearn_extra.classification.text.llm`.
- Move `check_texts` and `embed` from `text/generation/_texts.py` to `text/_texts.py`, shared by the text families, and
  test them through the samplers.
- Move `share_of_other_classes` and `DANGER_SHARE` from `utils` to `tabular/_neighbors.py`.
- Keep `seed_unseeded` and `is_conditional` in `utils`.
- **BREAKING**: `ask_llm`, `check_strings`, and `template_fields` move from `imblearn_extra.utils` to
  `imblearn_extra.classification.text.llm`, and `share_of_other_classes` and `DANGER_SHARE` leave the public surface.
  `TextualGradientOptimizer` moves from `imblearn_extra.classification` to `imblearn_extra.classification.text.llm`,
  which is unreleased, so no alias is kept.
- Amend the Project Profile of the constitution with the one-way import from `tabular` to `text`.

## Capabilities

### New Capabilities

### Modified Capabilities

- `package-layout`: `tabular` may import the public surface of `text`, a task holds no code of its own unless an
  estimator works on any data type, and shared helpers sit in the lowest package that holds all their users.
- `prompt-optimization`: `TextualGradientOptimizer` is public in `imblearn_extra.classification.text.llm`.

## Impact

- Code: `utils.py`, `classification/_prompt_optimization.py`, `classification/__init__.py`, the new `text/llm/`,
  `text/_texts.py`, `tabular/_neighbors.py`, and the imports of every LLM family and of `smote` and `generative`.
- Tests: `tests/test_utils.py`, `tests/classification/test_prompt_optimization.py`, the `_texts` and feedback tests,
  and `tests/test_init.py`.
- Docs: the user guide, `plot_text_oversampling.py`, the docstring links, and the API pages.
- Constitution: the Project Profile.
