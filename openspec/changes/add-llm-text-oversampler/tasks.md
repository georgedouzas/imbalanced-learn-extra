## 1. Shared LLM runtime

- [ ] 1.1 Add the generator protocol, its return-value validation, and the named error in `src/imblearn_extra/core/`
- [ ] 1.2 Add the call budget with its warning, and the optional response cache
- [ ] 1.3 Test the runtime with fake generators

## 2. Text oversampler

- [ ] 2.1 Add `LLMTextOverSampler` with `generator`, `embedder`, `sampling_strategy`, `n_seed_examples`, `validation_size`, `fidelity_threshold`, `duplicate_threshold`, `support_quantile`, `batch_size`, `max_calls`, `cache`, and `random_state`
- [ ] 2.2 Implement the seed and validation split, the default prompt template, and the three filters
- [ ] 2.3 Record every generated text with its outcome and reason in `history_`

## 3. Prompt optimization

- [ ] 3.1 Add the optimizer protocol and the loop that keeps the best-scoring prompt per class
- [ ] 3.2 Add `TextGradPromptOptimizer` behind the `textgrad` extra, with a lazy import carrying a suppression and its reason
- [ ] 3.3 Build the textual feedback from misclassified validation texts, rejected samples, and acceptance and diversity statistics

## 4. Verification

- [ ] 4.1 Test every scenario of both specs with fake generators and recorded TextGrad responses, without network access
- [ ] 4.2 Test the sampler inside an imbalanced-learn `Pipeline` with a text vectorizer under cross-validation
- [ ] 4.3 Benchmark on two public imbalanced text datasets against random oversampling, zero-shot generation, and generation without optimization, and record the results

## 5. Documentation

- [ ] 5.1 Add a user guide section on LLM oversampling covering the leakage rule, the cost, and the privacy cost
- [ ] 5.2 Add an example that runs with a fake generator in the documentation build and shows the code for a real provider
- [ ] 5.3 Add a changelog entry
