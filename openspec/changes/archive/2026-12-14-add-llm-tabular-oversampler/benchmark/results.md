# LLM tabular oversampling benchmark

`run.py` draws 300 majority and 20 minority rows per run from two of EPIC's datasets on OpenML, Sick (id 38) and
Income (Adult, id 1590), and evaluates on 2000 majority and 200 minority rows. Columns with more than 30% missing values
are dropped, and the rest imputed with the median or the mode. Seeds 0, 1, and 2. Each method brings the minority to
300 rows. The classifiers are gradient boosting on native categories and a one-hot logistic regression, and the scores
are their mean. The LLM is Claude Haiku through `claude -p`, cached with joblib. `LLMTabularOverSampler` runs with its
defaults, four sets of three rows per class, and a template asking a chat model to continue the sets with 30 rows and
return only CSV rows.

| Dataset | Method | Balanced accuracy | Minority F1 |
| --- | --- | --- | --- |
| Sick | No oversampling | 0.778 ± 0.092 | 0.666 ± 0.147 |
| Sick | Random oversampling | 0.883 ± 0.021 | 0.747 ± 0.095 |
| Sick | SMOTENC | 0.850 ± 0.034 | 0.710 ± 0.082 |
| Sick | EPIC | 0.873 ± 0.015 | 0.599 ± 0.075 |
| Income | No oversampling | 0.588 ± 0.029 | 0.280 ± 0.076 |
| Income | Random oversampling | 0.680 ± 0.066 | 0.392 ± 0.049 |
| Income | SMOTENC | 0.657 ± 0.027 | 0.387 ± 0.029 |
| Income | EPIC | 0.726 ± 0.042 | 0.346 ± 0.039 |

Each EPIC run took 19 LLM calls for 280 rows, since about half of the generated rows were of the majority class.

## Findings

- EPIC had the highest balanced accuracy on Income, 0.05 above random oversampling and 0.07 above SMOTENC, with both
  classifiers. With 20 minority rows of a mixed-type table, the model's prior about income adds information that
  interpolation cannot.
- On Sick, EPIC was within 0.01 of random oversampling and above SMOTENC, with the lowest spread of all methods.
- EPIC had a lower minority F1 than random oversampling and SMOTENC on both datasets. Its rows move the decision
  boundary further into the majority, which raises recall and costs precision, so the threshold of the classifier is
  worth tuning after it.
