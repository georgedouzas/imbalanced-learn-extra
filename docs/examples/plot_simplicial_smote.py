"""# Simplicial SMOTE.

This example shows where SMOTE, Geometric SMOTE, and Simplicial SMOTE place synthetic samples on two-dimensional data,
and compares them on benchmark datasets of imbalanced-learn.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# Licence: MIT

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.datasets import fetch_datasets
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from imblearn_extra.classification.tabular.simplicial import SimplicialSMOTE
from imblearn_extra.classification.tabular.smote import GeometricSMOTE

RANDOM_STATE = 0
DATASETS = ['ecoli', 'yeast_me2', 'abalone', 'spectrometer', 'libras_move', 'oil']

# %%
# ## Where the samples go
#
# The minority class is a sparse cloud of twelve samples among majority samples. SMOTE draws each sample on a segment
# between two neighbors, so its samples trace the edges of the neighborhood graph. Geometric SMOTE draws them in a
# hypersphere around each minority sample. Simplicial SMOTE draws them inside the triangles that three mutually
# neighboring samples form, so with `max_dim=2` its samples fill the area between the edges.

rng = np.random.RandomState(RANDOM_STATE)
X_minority = rng.uniform(-1, 1, size=(12, 2))
X_majority = 3 * rng.uniform(-1, 1, size=(120, 2))
X = np.vstack([X_majority, X_minority])
y = np.array([0] * 120 + [1] * 12)

samplers = {
    'SMOTE': SMOTE(k_neighbors=3, random_state=RANDOM_STATE),
    'Geometric SMOTE': GeometricSMOTE(k_neighbors=3, random_state=RANDOM_STATE),
    'Simplicial SMOTE': SimplicialSMOTE(k_neighbors=3, max_dim=2, random_state=RANDOM_STATE),
}
fig, axes = plt.subplots(1, len(samplers), figsize=(15, 5))
for ax, (name, sampler) in zip(axes, samplers.items(), strict=True):
    X_res, y_res = sampler.fit_resample(X, y)
    ax.scatter(*X_majority.T, s=10, color='lightgray', label='Majority')
    ax.scatter(*X_res[len(X) :].T, s=10, label='Synthetic')
    ax.scatter(*X_minority.T, s=40, edgecolor='black', label='Minority')
    ax.set_title(name)
    ax.set_aspect('equal')
axes[0].legend()
fig.tight_layout()
plt.show()

# %%
# ## Benchmark
#
# Each oversampler with its default parameters precedes a k-nearest neighbors and a gradient boosting classifier, and
# the F1 score of the minority class is estimated by stratified 5-fold cross-validation.

rows = []
for name, dataset in fetch_datasets(filter_data=tuple(DATASETS)).items():
    X_data, y_data = dataset.data, (dataset.target == 1).astype(int)
    classifiers = {
        'k-NN': make_pipeline(StandardScaler(), KNeighborsClassifier()),
        'Gradient boosting': GradientBoostingClassifier(random_state=RANDOM_STATE),
    }
    oversamplers = {
        'SMOTE': SMOTE(random_state=RANDOM_STATE),
        'Geometric SMOTE': GeometricSMOTE(random_state=RANDOM_STATE),
        'Simplicial SMOTE': SimplicialSMOTE(random_state=RANDOM_STATE),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for classifier_name, classifier in classifiers.items():
        for oversampler_name, oversampler in oversamplers.items():
            score = cross_val_score(make_pipeline(oversampler, classifier), X_data, y_data, cv=cv, scoring='f1')
            rows.append(
                {'Dataset': name, 'Classifier': classifier_name, 'Oversampler': oversampler_name, 'F1': score.mean()},
            )
scores = pd.DataFrame(rows)

# %%
# ## Results
#
# No oversampler wins on every dataset. With their default parameters, Simplicial SMOTE has the highest mean F1 score
# with k-nearest neighbors, and Geometric SMOTE with gradient boosting. The paper tuned `k_neighbors` per dataset, and
# so should any comparison that informs a choice, with nested cross-validation.

print(scores.pivot_table(index=['Classifier', 'Dataset'], columns='Oversampler', values='F1', sort=False).round(3))
print(scores.pivot_table(index='Classifier', columns='Oversampler', values='F1', sort=False).round(3))
