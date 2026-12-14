## 1. Prompting

- [x] 1.1 Add the CSV serializer with unique categorical tokens and data-derived numeric precision
- [x] 1.2 Add the EPIC prompt builder of balanced, grouped sets ending with the header

## 2. Parsing and validation

- [x] 2.1 Add the row parser and the schema validator with `range_tolerance`
- [x] 2.2 Record dropped rows with their reason in `history_`

## 3. Sampler

- [x] 3.1 Add `LLMTabularOverSampler` on the shared runtime, with an optional `prompt_optimizer`
- [x] 3.2 Make `TextualGradientOptimizer` keep the placeholders of the prompt it rewrites
- [x] 3.3 Preserve the input type and dtypes in the output

## 4. Verification

- [x] 4.1 Test every scenario with fake LLMs, without network access
- [x] 4.2 Benchmark against SMOTENC and random oversampling on two of EPIC's datasets and record the results

## 5. Documentation

- [x] 5.1 Add a user guide section, an example with a fake LLM, and a changelog entry
