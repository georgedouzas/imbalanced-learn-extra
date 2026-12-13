## Decisions

- The example uses public benchmark data and runs in the documentation build, so its numbers stay current.
- The guidance is stated once, in the user guide, and the README links to it.
- The example uses imbalanced-learn's abalone benchmark, fetched with `fetch_datasets`, and SMOTE as the oversampler.
  Geometric SMOTE draws inside a hypersphere, so it never repeats an exact value of the data and places about a tenth
  of its values outside the range of their feature; a gradient-boosting model separates its synthetic samples from the
  real ones with a ROC AUC of 1.0 on abalone, and largely ignores them. That would confound the comparison with
  threshold tuning, so it is left to its own issue.
- The section names only samplers the package ships. The LLM and generative tabular samplers join the list when they
  are added.
