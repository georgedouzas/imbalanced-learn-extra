"""# Curated oversampling.

This example shows which synthetic samples of SMOTE the curated oversampler keeps on data with label noise, and how
curation changes the scores of a k-nearest neighbors classifier.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# Licence: MIT

import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier

from imblearn_extra.classification.generative.curation import CuratedOverSampler

RANDOM_STATE = 0

# %%
# ## Data with label noise
#
# Ten percent of the labels are flipped, so some minority samples lie inside the majority region. SMOTE interpolates
# between them and their minority neighbors, and fills the majority region with minority samples.

X, y = make_classification(
    n_samples=600,
    n_features=2,
    n_informative=2,
    n_redundant=0,
    n_clusters_per_class=1,
    weights=[0.85, 0.15],
    flip_y=0.1,
    class_sep=1.5,
    random_state=RANDOM_STATE,
)

# %%
# ## Kept and discarded samples
#
# The curated oversampler fits a gradient boosting classifier on the real data, and scores every candidate of SMOTE by
# the mean probability of the minority class across the boosting iterations and by its aleatoric uncertainty. It keeps
# the candidates with a confidence of at least 0.8 and an uncertainty of at most 0.2, and asks SMOTE for more until the
# classes are balanced or five rounds have run.

sampler = CuratedOverSampler(SMOTE(), random_state=RANDOM_STATE)
X_resampled, y_resampled = sampler.fit_resample(X, y)
kept, discarded = sampler.candidates_[sampler.kept_mask_], sampler.candidates_[~sampler.kept_mask_]
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(*X[y == 0].T, s=8, c='lightgray', label='majority')
ax.scatter(*discarded.T, s=8, c='tab:red', alpha=0.4, label='discarded synthetic')
ax.scatter(*kept.T, s=8, c='tab:green', alpha=0.4, label='kept synthetic')
ax.scatter(*X[y == 1].T, s=14, c='tab:blue', label='minority')
ax.set_title(f'{kept.shape[0]} of {sampler.kept_mask_.size} candidates kept in {sampler.n_rounds_} rounds')
ax.legend(loc='lower left')

# %%
# ## Effect on a k-nearest neighbors classifier
#
# On this data, SMOTE raises the recall of k-nearest neighbors but lowers its precision more, since its samples inside
# the majority region pull the decision boundary there. Curation removes those samples and recovers the precision, and
# most of the recall gain goes with them. The scores come from a five-fold cross-validation, with the oversampler fitted
# inside each training fold.

scoring = ['balanced_accuracy', 'f1', 'precision', 'recall']
oversamplers = {
    'No oversampling': None,
    'SMOTE': SMOTE(random_state=RANDOM_STATE),
    'Curated SMOTE': CuratedOverSampler(SMOTE(), random_state=RANDOM_STATE),
}
results = {}
for name, oversampler in oversamplers.items():
    steps = [KNeighborsClassifier()] if oversampler is None else [oversampler, KNeighborsClassifier()]
    scores = cross_validate(
        make_pipeline(*steps),
        X,
        y,
        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
        scoring=scoring,
    )
    results[name] = {metric: scores[f'test_{metric}'].mean() for metric in scoring}
pd.DataFrame(results).T.round(3)
