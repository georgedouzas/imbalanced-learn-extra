## 1. Shared LLM runtime

- [ ] 1.1 Add the LLM protocol, its return-value validation, and the named error in `src/imblearn_extra/_llm.py` and `src/imblearn_extra/_errors.py`
- [ ] 1.2 Add the call budget with its warning, and the optional response cache
- [ ] 1.3 Test the runtime with fake LLM callables

## 2. Text oversampler

- [ ] 2.1 Add the generation context and the generator interface check with its named error
- [ ] 2.2 Add `TextOverSampler` with `generator`, `embedder`, `filters`, `sampling_strategy`, `max_rounds`, and `random_state`, and the refill loop with its warning
- [ ] 2.3 Record every candidate with its class, round, outcome, and reason in `history_`

## 3. Generator and filters

- [ ] 3.1 Add `PromptGenerator` with `llm`, `template`, `n_seed_examples`, `batch_size`, `max_calls`, and `cache`, and the default template
- [ ] 3.2 Add the filter interface and `FidelityFilter`, `NoveltyFilter`, and `SupportFilter`

## 4. Verification

- [ ] 4.1 Test every scenario of both specs with fake LLMs and embedders, without network access
- [ ] 4.2 Test the sampler inside an imbalanced-learn `Pipeline` with a text vectorizer under cross-validation
- [ ] 4.3 Benchmark on two public imbalanced text datasets against no oversampling and random oversampling, with and without the filters, and record the results

## 5. Documentation

- [ ] 5.1 Add a user guide section on text oversampling covering the generators, the filters, the cost, and the privacy cost
- [ ] 5.2 Add an example that runs with a fake LLM in the documentation build and shows the code for a real provider
- [ ] 5.3 Add a changelog entry
