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

- The sampler builds the feedback, and the generator decides what to do with it. A generator without `_refine` gets
  none, so generators that do not learn pay nothing for it.
- `_refine` is private. The feedback is a report, not training data, so `partial_fit` would bend its meaning, and
  scikit-learn has no method for it. Only `TextOverSampler` calls it and only `PromptGenerator` implements it, so it
  stays an internal agreement of the package, and custom generators get no feedback. Users turn the optimization on
  through the public `validation_size`, `prompt_optimizer`, and `n_iterations`. It can be made public under a
  deliberate name when a custom generator needs it.
- The optimization cannot run inside `fit`: the generator is fitted on the texts of one class, while the feedback
  needs a proxy classifier of all classes and the decisions of the sampler's filters.
- The validation split lives inside `fit_resample`, so the method stays leak-free inside cross-validation of a
  pipeline. The documentation states that calling it on the full dataset before splitting leaks the validation data.
- The loss is the minority recall on the validation split of the proxy classifier of `FidelityFilter`, retrained on
  real and accepted texts. Reusing the fidelity proxy keeps one definition of the proxy classifier.
- Each class gets its own prompt, held by its own fitted generator, since the failure cases differ per class.
- Each optimization step starts from the best-scoring prompt so far, not the last one, and after `n_iterations` steps
  the prompt of the class stays fixed.
- Texts accepted in earlier rounds are kept whatever prompt wrote them, since they passed the filters.
- The optimizer interface and `TextualGradientOptimizer` are shared by the text and the tabular samplers, so they live
  in the top-level `_prompt_optimization.py` and are re-exported from `imblearn_extra`.
- `TextualGradientOptimizer` implements TextGrad's textual gradient descent on the caller's `llm`, without TextGrad.
  One call turns the feedback into a critique of the prompt, the textual gradient, and a second call rewrites the
  prompt from the critique, the step. Both ask the model to keep the template fields, and `PromptGenerator` discards a
  returned prompt whose fields do not format, so a malformed step costs a round, not a crash. GEPA is a possible second
  optimizer on the same interface.
- The missing `step` of an optimizer raises `MissingMethodError`, a `TypeError` that names the method, shared with the
  generator check of `GenerativeOverSampler`.
- The feedback is built when `validation_size` is set and the generator has `_refine`. Without a validation split
  there is no loss, so no feedback.

## Measured Results

The benchmark in `benchmark/results.md` found no gain from optimization on two text datasets with 15 minority
texts. The recall on 4 held-out texts is too coarse to rank prompts, and two rewrites changed the output format, so
the rewrite instruction now asks to keep it. The user guide presents optimization as an option for classes with
enough real texts to hold out a few dozen.

## Risks / Trade-offs

- The proxy loss can be gamed, giving texts that please the proxy but are not useful. Keeping the best prompt on the
  validation split and the novelty filter limit it.
- Holding out validation texts leaves fewer seed texts for classes that are already small. The documentation gives a
  minimum class size below which `validation_size` should stay unset.
- Each optimization step costs LLM calls of its own, two for `TextualGradientOptimizer`. They are bounded by
  `n_iterations` per class, and are not counted against `max_calls`, since a custom optimizer may call another model.
