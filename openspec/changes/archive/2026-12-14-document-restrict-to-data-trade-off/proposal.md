## Why

`keep-geometric-smote-values-in-data` made `restrict_to_data=True` the default of `GeometricSMOTE`, because without it a
gradient-boosting model separates the synthetic samples from the real ones with a ROC AUC of 1.0. A nested
cross-validation afterwards showed that removing the artifact is not the same as better held-out scores. On 16
imbalanced-learn benchmark datasets, with an inner 3-fold randomized search over the oversampler and classifier
parameters on F1 and an outer 5-fold estimate, restricted against unrestricted Geometric SMOTE had:

| Classifier | F1, wins/ties/losses | Balanced accuracy, wins/ties/losses | ROC AUC, wins/ties/losses |
| --- | --- | --- | --- |
| Logistic regression | 12/0/4 | 11/0/5 | 9/0/7 |
| k-NN | 5/1/10, Wilcoxon p=0.04 | 11/1/4 | 4/2/10 |
| Random forest | 7/1/8 | 9/1/6, Wilcoxon p=0.03 | 7/0/9 |
| Gradient boosting | 5/1/10 | 9/1/6 | 6/1/9 |

The default stays `True`, so users need to know what it trades.

## What Changes

- Add the trade-off to the user guide section on keeping synthetic values within the data: the restriction raises
  balanced accuracy, can lower F1, significantly so with k-NN, and leaves the ROC AUC about the same, so
  `restrict_to_data` is worth tuning with the other parameters.
- Add the same in one sentence to the `restrict_to_data` docstring.

## Capabilities

### New Capabilities

### Modified Capabilities

## Impact

- Documentation only: `docs/overview/user_guide.md` and the `GeometricSMOTE` docstring.
