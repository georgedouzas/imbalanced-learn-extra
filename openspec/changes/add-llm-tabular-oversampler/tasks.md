## 1. Prompting

- [ ] 1.1 Add the CSV serializer with unique column tokens and data-derived numeric precision
- [ ] 1.2 Add the balanced, grouped prompt builder

## 2. Parsing and validation

- [ ] 2.1 Add the row parser and the schema validator with `range_tolerance`
- [ ] 2.2 Record dropped rows with their reason in `history_`

## 3. Sampler

- [ ] 3.1 Add `LLMTabularOverSampler` on the shared runtime, with an optional `prompt_optimizer`
- [ ] 3.2 Preserve the input dtypes in the output

## 4. Verification

- [ ] 4.1 Test every scenario with fake generators, without network access
- [ ] 4.2 Benchmark against SMOTENC and random oversampling on two of EPIC's datasets and record the results

## 5. Documentation

- [ ] 5.1 Add an example with a fake generator, and a changelog entry
