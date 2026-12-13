## Context

`add-text-oversampling` adds `TextOverSampler` with a pluggable generator, the three filters, and `PromptGenerator`
with a fixed prompt. This change was first planned as a text sampler of its own with the optimization built in. It now
adds only what optimization needs on top of the shared loop.

## Goals / Non-Goals

**Goals:**

- A prompt-optimization loop that is provider-agnostic, auditable, and bounded in cost.
- A feedback report that any generator can use, not only `PromptGenerator`.

**Non-Goals:**

- Fine-tuning a model.
- Optimizing anything other than the prompt text, such as the number of seed examples.

## Decisions

- The sampler builds the feedback, and the generator decides what to do with it. A generator without `refine` gets
  none, so generators that do not learn pay nothing for it.
- The validation split lives inside `fit_resample`, so the method stays leak-free inside cross-validation of a
  pipeline. The documentation states that calling it on the full dataset before splitting leaks the validation data.
- The loss is the minority recall on the validation split of the proxy classifier of `FidelityFilter`, retrained on
  real and accepted texts. Reusing the fidelity proxy keeps one definition of the proxy classifier.
- Each class gets its own prompt, since the failure cases differ per class.
- Each optimization step starts from the best-scoring prompt so far, not the last one, and after `n_iterations` steps
  the prompt of the class stays fixed.
- Texts accepted in earlier rounds are kept whatever prompt wrote them, since they passed the filters.
- The optimizer interface and `TextGradPromptOptimizer` are shared by the text and the tabular samplers, so they live
  in the top-level `_prompt_optimization.py` and are re-exported from `imblearn_extra`.
- `TextGradPromptOptimizer` wraps a TextGrad engine the caller builds. The prompt is a TextGrad variable, the loss is a
  textual critique built from the feedback, and the step is TextGrad's optimizer step. GEPA is a possible second
  adapter behind its own extra.

## Risks / Trade-offs

- The proxy loss can be gamed, giving texts that please the proxy but are not useful. Keeping the best prompt on the
  validation split and the novelty filter limit it.
- Holding out validation texts leaves fewer seed texts for classes that are already small. The documentation gives a
  minimum class size below which `validation_size` should stay unset.
- Each optimization step costs LLM calls of its own. They count against the `max_calls` budget of the class's generator.
