## Why

The prompt optimizer lives in the top-level module `_prompt_optimization.py` and is exported from `imblearn_extra`,
although the package is grouped by task, then data type, then family. Everything in it is about classification: the
critique asks for examples that help a classifier, and the feedback is the recall of a class. It also mixes in a
task-agnostic helper, `template_fields`, and words the feedback for text, naming the filter that rejected each
candidate, while the tabular sampler passes drop reasons in that slot.

## What Changes

- Move `template_fields` to the top-level `utils.py`, next to the other task-agnostic LLM helpers.
- Move `TextualGradientOptimizer`, its prompts, `check_optimizer`, and `format_feedback` to
  `imblearn_extra.classification._prompt_optimization`, and export `TextualGradientOptimizer` from
  `imblearn_extra.classification` instead of `imblearn_extra`. It is unreleased, so no alias is kept.
- Add `PromptOptimizationMixin` to `imblearn_extra.classification._prompt_optimization`, the base of
  `PromptGenerator` and `LLMTabularOverSampler`. It owns the flow both copied: start from the template, score the
  prompt of each round, keep the best one, and step the optimizer while steps remain. Each data type implements
  `_check_template`. The tabular sampler now records a discarded optimizer prompt in `history_` with a score of
  `None`, as the text generator does.
- Word `format_feedback` for any data type: rejected examples are listed with the reason each was rejected.
- Add `imblearn_extra.classification.text.generation._optimization`, which holds the text template check of
  `PromptGenerator` and the feedback of a round built from the held-out texts, the proxy classifier, and the filters.
- Add `imblearn_extra.classification.tabular.llm._optimization`, which holds the tabular template check and the
  feedback of a round built from the held-out rows, written as CSV, and the drop reasons.

## Capabilities

### New Capabilities

### Modified Capabilities

- `prompt-optimization`: the optimizer is public in `imblearn_extra.classification`, and the feedback it reads has one
  shape for every data type.

## Impact

- **BREAKING** for code on `development` only: `from imblearn_extra import TextualGradientOptimizer` becomes
  `from imblearn_extra.classification import TextualGradientOptimizer`. No release has it.
- Imports in `text.generation`, `text.embedding`, and `tabular.llm`, the user guide, the text example, and the tests
  move with the code. Behavior is unchanged apart from the wording of the rejected examples in the feedback and the
  record of a discarded prompt in the tabular `history_`.
