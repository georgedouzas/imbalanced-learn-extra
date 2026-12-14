"""# Generative oversampling.

This example shows where the generators of `GenerativeOverSampler` place synthetic samples on two-dimensional data,
next to SMOTE, and how the overlap class keeps them away from the region the classes share.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# Licence: MIT

import matplotlib.pyplot as plt
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.neighbors import KNeighborsClassifier

from imblearn_extra.classification.tabular.generative import (
    AdversarialRandomForest,
    ConditionalGAN,
    ForestFlow,
    GenerativeOverSampler,
)

RANDOM_STATE = 0
rng = np.random.RandomState(RANDOM_STATE)

# %%
# ## Data
#
# The majority class is a wide cloud, and the minority class is a smaller cloud whose left part lies inside it.

X_majority = rng.normal([0.0, 0.0], [1.5, 1.5], (400, 2))
X_minority = rng.normal([2.0, 0.0], [1.0, 0.6], (60, 2))
X = np.vstack([X_majority, X_minority])
y = np.repeat([0, 1], [X_majority.shape[0], X_minority.shape[0]])


def plot_samples(ax, X_resampled, title):
    """Plot the majority, minority, and synthetic samples."""
    synthetic = X_resampled[X.shape[0] :]
    ax.scatter(*X_majority.T, s=8, c='lightgray', label='majority')
    ax.scatter(*synthetic.T, s=8, c='tab:orange', alpha=0.5, label='synthetic')
    ax.scatter(*X_minority.T, s=14, c='tab:blue', label='minority')
    ax.set_title(title)
    ax.set_xlim(-5, 7)
    ax.set_ylim(-5, 5)


# %%
# ## Where the samples go
#
# SMOTE places samples on segments between minority neighbors. The generators learn the distribution of the class
# instead: the conditional GAN of Douzas and Bacao maps noise and the class label to a sample, the adversarial random
# forest draws from the leaves of a forest trained against its own samples, and ForestFlow follows a flow from noise to
# the data learned by tree ensembles. The memorization check rejects synthetic samples closer to a real sample than
# real samples of the class are to each other.

oversamplers = {
    'SMOTE': SMOTE(random_state=RANDOM_STATE),
    'Conditional GAN': GenerativeOverSampler(ConditionalGAN(), random_state=RANDOM_STATE),
    'Adversarial random forest': GenerativeOverSampler(AdversarialRandomForest(), random_state=RANDOM_STATE),
    'ForestFlow': GenerativeOverSampler(ForestFlow(n_t=10, duplicate_K=10), random_state=RANDOM_STATE),
}
fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
for ax, (name, oversampler) in zip(axes.ravel(), oversamplers.items(), strict=True):
    X_resampled, _ = oversampler.fit_resample(X, y)
    plot_samples(ax, X_resampled, name)
axes[0, 0].legend(loc='lower left')
fig.tight_layout()

# %%
# ## The overlap class
#
# With `overlap_class=True`, a sample is in the overlap when at least half, but not all, of its nearest neighbors
# belong to another class, shown with black crosses. The generator of the minority class is then fitted outside the
# overlap, so fewer synthetic minority samples land where the majority class is dense. The titles give the share of
# synthetic samples whose nearest real sample is of the majority class.

nearest_real = KNeighborsClassifier(n_neighbors=1).fit(X, y)

overlap_samplers = {
    'Without the overlap class': GenerativeOverSampler(AdversarialRandomForest(), random_state=RANDOM_STATE),
    'With the overlap class': GenerativeOverSampler(
        AdversarialRandomForest(),
        overlap_class=True,
        random_state=RANDOM_STATE,
    ),
}
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
for ax, (name, oversampler) in zip(axes, overlap_samplers.items(), strict=True):
    X_resampled, _ = oversampler.fit_resample(X, y)
    near_majority = np.mean(nearest_real.predict(X_resampled[X.shape[0] :]) == 0)
    plot_samples(ax, X_resampled, f'{name}\n{near_majority:.0%} nearest to a majority sample')
    ax.scatter(*X[oversampler.overlap_indices_].T, s=20, c='black', marker='x', label='overlap')
axes[1].legend(loc='lower left')
fig.tight_layout()
