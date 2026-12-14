## Why

`TextOverSampler` (`add-text-oversampling`) writes minority texts with a `PromptGenerator` and a fixed prompt. Li et al.
(EMNLP 2023, <https://aclanthology.org/2023.emnlp-main.647>) found that models trained on synthetic texts trail models
trained on real data, and more so as the task gets more subjective, so a fixed or zero-shot prompt is not enough. The
generation prompt has to be tuned against the real data of the task.

TextGrad (Yuksekgonul et al., Nature 2025, <https://www.nature.com/articles/s41586-025-08661-4>) optimizes a prompt by
backpropagating textual feedback from a loss. Gen-n-Val (<https://arxiv.org/abs/2506.04676>) uses it to refine
image-generation prompts. No published method optimizes the prompt of a text oversampler against the downstream
classifier, so this change is a new algorithm and a candidate for a publication.

Prompt optimization is one setting of one generator, not a sampler of its own. The feedback it learns from, though, is
useful to any generator with settings worth tuning, so the sampler builds it once for every generator.

## What Changes

- `TextOverSampler` gains `validation_size`, which splits the real texts of each minority class, with `random_state`,
  into texts the generator may see and validation texts that never reach it.
- After each round, the sampler builds a feedback report for each class and passes it to the private `_refine(feedback)` of the
  class's fitted generator when the generator has one. The report holds the loss, the minority recall on the validation split of the proxy classifier
  retrained on real and accepted texts, the misclassified validation texts, the rejected candidates with the filter that
  rejected them, and acceptance and diversity statistics.
- `PromptGenerator` gains `prompt_optimizer` and `n_iterations`. Its `_refine` asks the optimizer for a better prompt for
  its class, starting from the best-scoring prompt so far, and later rounds use the best-scoring prompt.
- Add the prompt optimizer interface and `TextualGradientOptimizer`, a native implementation of TextGrad's textual
  gradient descent on the caller's `llm`. TextGrad itself is not a dependency: its package is at 0.1.8, without a
  release since March 2025, and pulls in several LLM clients, so its code is a source of ideas only.

## Capabilities

### New Capabilities

- `prompt-optimization`: optimization of a generator's prompt per class against the feedback of held-out real texts.

### Modified Capabilities

- `text-oversampling`: adds the validation split and the feedback report passed to `PromptGenerator`.

## Impact

- Depends on `add-text-oversampling` for `TextOverSampler`, `PromptGenerator`, and the shared runtime.
- No new dependency and no optional extra.
- The optimizer interface and `TextualGradientOptimizer` live in the top-level private module
  `src/imblearn_extra/_prompt_optimization.py` and are re-exported from `imblearn_extra`, since
  `add-llm-tabular-oversampler` reuses them and one data type does not import another. The `_refine` of
  `PromptGenerator` stays in `imblearn_extra.classification.text.generation`.
- Tests use fake LLMs and fake optimizers, without network access.
