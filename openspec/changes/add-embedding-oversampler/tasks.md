## 1. Embedding output

- [x] 1.1 Add `EmbeddingOverSampler` with `embedder`, `oversampler`, and `random_state`

## 2. Text generator

- [x] 2.0 Fit conditional generators of `TextOverSampler` once on every class, and ask them per class with `y`
- [x] 2.1 Add the parent recovery for synthetic points
- [x] 2.2 Add `InterpolationPromptDecoder` on the shared LLM runtime
- [x] 2.3 Add `InterpolationGenerator` with `oversampler`, `decoder`, and `max_decode_distance`, the distance check, and `n_rejected_`

## 3. Verification

- [x] 3.1 Test every scenario with a fake embedder and LLM
- [x] 3.2 Benchmark the embedding output against oversampling of TF-IDF features, and `InterpolationGenerator` against `PromptGenerator` on the datasets of `add-text-oversampling`, and record the results

## 4. Documentation

- [x] 4.1 Add an example and a changelog entry, marking `InterpolationGenerator` as experimental
