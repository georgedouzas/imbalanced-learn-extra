# Embedding oversampling benchmark

`run.py` draws 75 majority and 15 minority texts per run, and evaluates on 1000 majority and 100 minority test texts.
Seeds 0, 1, and 2. Every oversampler balances the classes, adding 60 texts or embeddings. The frozen encoder is LSA, a
TF-IDF vectorizer followed by a 100-dimensional truncated SVD fitted on the training texts. The embedding methods train
a logistic regression on the features they return; the text methods train a TF-IDF logistic regression on the
resampled texts. The LLM is Claude Haiku through `claude -p`, cached with joblib. `TextOverSampler` runs with
`filters=[]`, `PromptGenerator` with `batch_size=20`, and `InterpolationGenerator` with SMOTE and
`InterpolationPromptDecoder`.

| Dataset | Method | Balanced accuracy | Minority F1 |
| --- | --- | --- | --- |
| SMS Spam Collection | No oversampling | 0.500 ± 0.000 | 0.000 ± 0.000 |
| SMS Spam Collection | SMOTE on TF-IDF | 0.808 ± 0.043 | 0.725 ± 0.039 |
| SMS Spam Collection | SMOTE on LSA embeddings | 0.793 ± 0.024 | 0.702 ± 0.020 |
| SMS Spam Collection | PromptGenerator | 0.901 ± 0.017 | 0.775 ± 0.049 |
| SMS Spam Collection | InterpolationGenerator | 0.627 ± 0.088 | 0.374 ± 0.218 |
| 20 Newsgroups, autos vs medicine | No oversampling | 0.500 ± 0.000 | 0.000 ± 0.000 |
| 20 Newsgroups, autos vs medicine | SMOTE on TF-IDF | 0.528 ± 0.012 | 0.107 ± 0.042 |
| 20 Newsgroups, autos vs medicine | SMOTE on LSA embeddings | 0.528 ± 0.012 | 0.107 ± 0.042 |
| 20 Newsgroups, autos vs medicine | PromptGenerator | 0.625 ± 0.026 | 0.345 ± 0.052 |
| 20 Newsgroups, autos vs medicine | InterpolationGenerator | 0.613 ± 0.015 | 0.359 ± 0.039 |

The two "No oversampling" rows, on embeddings and on texts, both predict the majority only and are merged here.
`results.csv` holds every run. Its `n_calls` column counts the calls not read from the cache, so it understates the
calls of a run from scratch. The distance check dropped about 7 decodings per SMS run and 1 per Newsgroups run.

## Findings

- SMOTE on the LSA embeddings was level with SMOTE on TF-IDF features: 0.015 lower on SMS, and identical on 20
  Newsgroups, where both classifiers flag the same few unmistakable medical posts. LSA is a linear map of TF-IDF, so a
  language model encoder, which this benchmark does not use, is where embedding-space oversampling can differ.
- `InterpolationGenerator` was far below `PromptGenerator` on SMS, 0.627 against 0.901, with a large spread across
  seeds, and level with it on 20 Newsgroups, 0.613 against 0.625, with a slightly higher minority F1. Blending two
  parents makes texts close to the real ones, which adds less than texts the LLM writes from a handful of examples.
- `InterpolationGenerator` stays experimental, and `PromptGenerator` remains the generator to start with.
