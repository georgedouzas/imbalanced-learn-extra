# Text oversampling benchmark

`run.py` trains a TF-IDF and logistic regression classifier on a low-resource imbalanced training set, 300 majority
and 15 minority texts, and scores it on a held-out set of 1000 majority and 100 minority texts, over seeds 0, 1, and 2.
The LLM is Claude Haiku through the Claude Code CLI, with `PromptGenerator(batch_size=20)` and the default template.
The embedder of the filters is a TF-IDF vectorizer fitted on the training texts. The per-split scores are in
`results.csv`.

| Dataset | Method | Balanced accuracy | Minority F1 | Synthetic texts |
| --- | --- | --- | --- | --- |
| SMS Spam Collection | No oversampling | 0.500 ± 0.000 | 0.000 ± 0.000 | 0 |
| SMS Spam Collection | Random oversampling | 0.681 ± 0.015 | 0.526 ± 0.027 | 0 |
| SMS Spam Collection | Text oversampling, default filters | 0.836 ± 0.020 | 0.774 ± 0.018 | 285 |
| SMS Spam Collection | Text oversampling, no filters | 0.887 ± 0.013 | 0.807 ± 0.021 | 285 |
| 20 Newsgroups, autos vs medicine | No oversampling | 0.500 ± 0.000 | 0.000 ± 0.000 | 0 |
| 20 Newsgroups, autos vs medicine | Random oversampling | 0.520 ± 0.013 | 0.076 ± 0.050 | 0 |
| 20 Newsgroups, autos vs medicine | Text oversampling, default filters | 0.500 ± 0.000 | 0.000 ± 0.000 | 2 |
| 20 Newsgroups, autos vs medicine | Text oversampling, no filters | 0.600 ± 0.042 | 0.320 ± 0.108 | 285 |

## Findings

- Texts written by the LLM beat random oversampling on both datasets, by 0.21 and 0.08 in balanced accuracy without
  filters.
- The default filters lowered the scores on both datasets. `FidelityFilter` made almost every rejection: about half of
  the SMS candidates, and 2835 of 2838 or more newsgroup candidates per split, so the sampler stopped after
  `max_rounds` with almost no text and fell back to the original data.
- The cause is the embedder rather than the filter. A TF-IDF vectorizer fitted on 315 training texts gives the words
  of a new text that are absent from them no weight, so the proxy classifier sees a nearly empty vector and cannot
  assign it to a class learned from 15 examples. The filters assume an embedder that places unseen texts meaningfully,
  such as a sentence-embedding model, which this benchmark does not use to keep the default install free of
  dependencies.
- The user guide therefore recommends a semantic embedder with the default filters, and `filters=[]` when only a
  lexical one is available.
