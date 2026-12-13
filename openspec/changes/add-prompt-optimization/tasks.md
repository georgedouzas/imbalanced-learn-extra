## 1. Feedback in the sampler

- [ ] 1.1 Add `validation_size` to `TextOverSampler` and the per-class validation split
- [ ] 1.2 Build the feedback report from the validation loss, the misclassified validation texts, the rejected candidates, and the acceptance and diversity statistics, and pass it to generators that have the private `_refine`

## 2. Prompt optimization

- [ ] 2.1 Add the optimizer interface check with its named error
- [ ] 2.2 Add `prompt_optimizer` and `n_iterations` to `PromptGenerator`, and the private `_refine` that keeps the best-scoring prompt of its class
- [ ] 2.3 Add `TextGradPromptOptimizer` behind the `textgrad` extra, with a lazy import carrying a suppression and its reason

## 3. Verification

- [ ] 3.1 Test every scenario of both specs with fake generators, fake optimizers, and recorded TextGrad responses, without network access
- [ ] 3.2 Benchmark on the datasets of `add-text-oversampling` against `PromptGenerator` without optimization, and record the results

## 4. Documentation

- [ ] 4.1 Extend the text oversampling user guide with prompt optimization, the leakage rule, and its cost
- [ ] 4.2 Add an example with a fake optimizer, and a changelog entry
