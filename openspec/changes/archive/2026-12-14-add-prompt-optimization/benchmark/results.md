# Prompt optimization benchmark

`run.py` oversamples 15 minority texts to 300 per run, and evaluates a balanced TF-IDF logistic regression on
1000 majority and 100 minority test texts. Seeds 0, 1, and 2. The LLM is Claude Haiku through `claude -p`, cached
with joblib. `TextOverSampler` runs with `filters=[]` and a `PromptGenerator` of `batch_size=20`. The optimized
prompt uses `TextualGradientOptimizer` on the same model, `validation_size=0.3`, and `n_iterations=3`.

| Dataset | Method | Balanced accuracy | Minority F1 |
| --- | --- | --- | --- |
| SMS Spam Collection | Fixed prompt | 0.885 ± 0.009 | 0.808 ± 0.022 |
| SMS Spam Collection | Fixed prompt, held-out split | 0.893 ± 0.021 | 0.826 ± 0.031 |
| SMS Spam Collection | Optimized prompt | 0.860 ± 0.033 | 0.781 ± 0.037 |
| 20 Newsgroups, autos vs medicine | Fixed prompt | 0.618 ± 0.037 | 0.367 ± 0.086 |
| 20 Newsgroups, autos vs medicine | Fixed prompt, held-out split | 0.591 ± 0.032 | 0.301 ± 0.083 |
| 20 Newsgroups, autos vs medicine | Optimized prompt | 0.598 ± 0.063 | 0.323 ± 0.158 |

## Findings

- Prompt optimization did not improve the downstream classifier. On SMS it lost 0.03 balanced accuracy to the fixed
  prompt with the same held-out split, and on 20 Newsgroups it was within one standard deviation of it.
- The score that selects the prompt is the recall on 4 held-out minority texts, so it moves in steps of 0.25. In
  two of six runs every prompt tied, and the default prompt was kept. With so few minority texts the score is too
  coarse to rank prompts.
- The rewritten prompts grew long and specific, naming sub-genres and traits of the misclassified texts. Two of them
  changed the output format, to a numbered list and to posts separated by `---`, against the caller's format
  instruction. The rewrite instruction of `TextualGradientOptimizer` now asks to keep the output format of the
  prompt. This fix is not measured.
- Holding out 30% of the 15 minority texts cost little on SMS and 0.03 balanced accuracy on 20 Newsgroups, which is
  the price of feedback with few minority texts.

Prompt optimization is therefore documented as an option for classes with enough real texts to hold out a few dozen,
not as a default.
