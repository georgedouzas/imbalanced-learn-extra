## 1. Embedding output

- [ ] 1.1 Add `EmbeddingOverSampler` with `embedder`, `oversampler`, `output`, and `random_state`, and the embedding output

## 2. Text output

- [ ] 2.1 Add the parent recovery for synthetic points
- [ ] 2.2 Add the interpolation-prompting decoder on the shared LLM runtime
- [ ] 2.3 Add the distance check, `max_decode_distance`, and `n_rejected_`

## 3. Verification

- [ ] 3.1 Test every scenario with a fake embedder and generator
- [ ] 3.2 Benchmark the embedding output against oversampling of TF-IDF features on two imbalanced text datasets, and record the results

## 4. Documentation

- [ ] 4.1 Add an example and a changelog entry, marking the text output as experimental
