## 1. LLM code under text

- [x] 1.1 Add `text/llm/` with `_calls.py`, `_templates.py`, `_base.py`, and `_optimizer.py`, and export `ask_llm`,
  `check_strings`, `template_fields`, `PromptOptimizationMixin`, and `TextualGradientOptimizer`
- [x] 1.2 Make `check_optimizer` and `format_feedback` private
- [x] 1.3 Remove `classification/_prompt_optimization.py` and the export from `classification/__init__.py`
- [x] 1.4 Import the LLM code in `generation`, `embedding`, and `tabular.llm` from `text.llm`

## 2. Shared helpers

- [x] 2.1 Move `check_texts` and `embed` to `text/_texts.py`
- [x] 2.2 Move `share_of_other_classes` and `DANGER_SHARE` to `tabular/_neighbors.py`
- [x] 2.3 Keep only `seed_unseeded` and `is_conditional` in `utils`

## 3. Tests, docs, and constitution

- [x] 3.1 Move the tests to mirror the new modules, and remove the imports of the private names this change moves
- [x] 3.2 Update the user guide, the text example, the docstring links, and `tests/test_init.py`
- [x] 3.3 Amend the Project Profile with the one-way import from `tabular` to `text`
