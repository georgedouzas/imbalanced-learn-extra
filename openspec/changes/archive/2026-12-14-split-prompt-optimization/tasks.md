## 1. Shared code

- [x] 1.1 Move `template_fields` to the top-level `utils.py`
- [x] 1.2 Move the optimizer core to `imblearn_extra.classification._prompt_optimization` and export
  `TextualGradientOptimizer` from `imblearn_extra.classification`
- [x] 1.3 Word `format_feedback` for any data type
- [x] 1.4 Add `PromptOptimizationMixin`, the shared refinement of `PromptGenerator` and `LLMTabularOverSampler`

## 2. Data types

- [x] 2.1 Add `text.generation._optimization` with the template check and the feedback builder, used by
  `PromptGenerator` and `TextOverSampler`
- [x] 2.2 Add `tabular.llm._optimization` with the template check and the feedback builder, used by
  `LLMTabularOverSampler`

## 3. Verification and documentation

- [x] 3.1 Move and extend the tests to mirror the new modules
- [x] 3.2 Update the user guide, the text example, and the docstring links
