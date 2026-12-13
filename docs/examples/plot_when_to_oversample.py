"""# When to oversample.

This example compares oversampling with tuning the decision threshold, for a weak classifier, k-nearest neighbors,
and a strong one, gradient boosting, on the abalone benchmark of imbalanced-learn. It measures how well each one
classifies the minority class, with the F1 score, how well it ranks the samples, with the ROC AUC, and how calibrated
its probabilities are, with the Brier score.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# Licence: MIT

import matplotlib.pyplot as plt
import pandas as pd
from imblearn.datasets import fetch_datasets
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, TunedThresholdClassifierCV, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 0
SCORING = {'F1': 'f1', 'ROC AUC': 'roc_auc', 'Brier score': 'neg_brier_score'}

# %%
# ## Imbalanced data
#
# The abalone dataset has 4177 samples and 10 features, one of ten samples in the minority class.

dataset = fetch_datasets(filter_data=('abalone',))['abalone']
X, y = dataset.data, (dataset.target == 1).astype(int)
print(f'Minority samples: {y.sum()} of {y.size}')

# %%
# ## Three ways to train each classifier
#
# Each classifier is trained as it is, with the default threshold of 0.5 on its predicted probability, after SMOTE
# balances the training data, and with `TunedThresholdClassifierCV`, which keeps the data and the model as they are
# and picks the threshold that maximizes the F1 score by internal cross-validation.

classifiers = {
    'k-NN': make_pipeline(StandardScaler(), KNeighborsClassifier()),
    'Gradient boosting': HistGradientBoostingClassifier(random_state=RANDOM_STATE),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows = []
for classifier_name, classifier in classifiers.items():
    methods = {
        'Default threshold': classifier,
        'SMOTE': make_pipeline(SMOTE(random_state=RANDOM_STATE), classifier),
        'Tuned threshold': TunedThresholdClassifierCV(classifier, scoring='f1', cv=3, random_state=RANDOM_STATE),
    }
    for method_name, estimator in methods.items():
        cv_scores = cross_validate(estimator, X, y, cv=cv, scoring=SCORING)
        rows += [
            {
                'Classifier': classifier_name,
                'Method': method_name,
                'Metric': metric,
                'Score': abs(cv_scores[f'test_{metric}'].mean()),
            }
            for metric in SCORING
        ]
scores = pd.DataFrame(rows)
print(scores.pivot_table(index=['Classifier', 'Method'], columns='Metric', values='Score', sort=False).round(3))

# %%
# ## Results
#
# With the default threshold, both classifiers find few minority samples, so their F1 score is low. The tuned
# threshold raises it at least as much as SMOTE, for the weak and the strong classifier alike, without changing the
# model. For gradient boosting, SMOTE leaves the ROC AUC where it was, so it mostly moves the point where the model
# calls a sample positive, which the tuned threshold does directly. For k-NN, SMOTE also raises the ROC AUC: the
# synthetic samples give the minority class neighbors in regions where it had few, which a local learner cannot get
# from a threshold. The Brier score shows the cost of SMOTE. The tuned threshold keeps the probabilities of the model,
# while SMOTE trains it on a balanced class prior, so its probabilities overestimate the minority class.

fig, axes = plt.subplots(1, len(SCORING), figsize=(12, 4))
for ax, metric in zip(axes, SCORING, strict=True):
    metric_scores = scores[scores['Metric'] == metric]
    metric_scores.pivot_table(index='Classifier', columns='Method', values='Score', sort=False).plot.bar(
        ax=ax,
        rot=0,
        legend=False,
    )
    ax.set_title(metric)
    ax.set_xlabel('')
axes[0].legend(title='Method')
fig.tight_layout()
plt.show()
