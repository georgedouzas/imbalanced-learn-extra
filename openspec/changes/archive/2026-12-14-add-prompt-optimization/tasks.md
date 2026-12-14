## 1. Feedback in the sampler

- [x] 1.1 Add `validation_size` to `TextOverSampler` and the per-class validation split
- [x] 1.2 Build the feedback report from the validation loss, the misclassified validation texts, the rejected candidates, and the acceptance and diversity statistics, and pass it to generators that have the private `_refine`

## 2. Prompt optimization

- [x] 2.1 Add the optimizer interface check with its named error
- [x] 2.2 Add `prompt_optimizer` and `n_iterations` to `PromptGenerator`, and the private `_refine` that keeps the best-scoring prompt of its class
- [x] 2.3 Add `TextualGradientOptimizer`, a native textual gradient step on the caller's `llm`

## 3. Verification

- [x] 3.1 Test every scenario of both specs with fake generators, fake LLMs, and fake optimizers, without network access
- [x] 3.2 Benchmark on the datasets of `add-text-oversampling` against `PromptGenerator` without optimization, and record the results

## 4. Documentation

- [x] 4.1 Extend the text oversampling user guide with prompt optimization, the leakage rule, and its cost
- [x] 4.2 Add an example with a fake optimizer, and a changelog entry
