## Context

The package splits by task, then by data type, then by algorithm family. A helper should sit in the lowest package that
holds all its users. The LLM code breaks this: the call and template helpers sit in the top-level `utils`, used only by
classification, and the prompt optimizer sits in `classification`, which otherwise holds no code. The constitution
forbids a data type to import another, which is why the shared LLM code ended up above both data types.

## Goals / Non-Goals

**Goals:**

- Put the LLM code under `text`, and let `tabular.llm` use it through the public surface of `text.llm`.
- Put every shared helper in the lowest package that holds all its users.
- Remove the imports of private names across families and from tests.

**Non-Goals:**

- Flatten the family surfaces into data-type surfaces.
- Rename or regroup the existing families.
- Change any behavior.

## Decisions

- **`tabular` imports `text`, one way.** An LLM reads and writes text, and the tabular LLM sampler writes rows as text
  lines, so the tabular LLM method is a client of the text LLM code. `text` never imports `tabular`, so no cycle can
  form. The alternative, keeping the shared code in `classification`, puts LLM code in a package that is about the
  task, not about the data.
- **`text.llm` is a public family.** The other text families and `tabular.llm` import it through its surface, as the
  constitution requires between families. `PromptOptimizationMixin` is re-exported because `tabular.llm` subclasses it.
- **The base class sits in its own module.** `_base.py` holds `PromptOptimizationMixin` and the optimizer check, and
  imports no sibling, as the constitution requires of a base module. The optimizer and its prompts sit in
  `_optimizer.py`, which uses `_calls` and `_templates`.
- **The base class keeps its name.** `PromptOptimizationMixin` is mixed into `BaseEstimator` and `BaseOverSampler`,
  as scikit-learn mixins are, and `BasePromptOptimizer` would read as the base of the optimizers.
- **The `_texts` helpers move to `text/_texts.py`.** Both text families use `check_texts` and `embed`, so their lowest
  common package is `text`. Their tests go through `EmbeddingOverSampler`, which calls both.
- **`utils` keeps the helpers of both tasks or of any data type.** `seed_unseeded` is used by both tasks, and
  `is_conditional` by both data types. `share_of_other_classes` and `DANGER_SHARE` are used by `smote` and
  `generative` only, so they move to `tabular/_neighbors.py`.

## Risks / Trade-offs

- [Code that imports `ask_llm`, `check_strings`, or `template_fields` from `imblearn_extra.utils` breaks] → The
  changelog lists the new path. The package is pre-1.0, and the next release is 0.6.0.
