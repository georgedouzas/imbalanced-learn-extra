"""# Regression oversampling.

This example oversamples the rare high values of a skewed regression target with `RegressionOverSampler`, which
converts any oversampler into a regression oversampler, and compares Geometric SMOTE for regression with no
resampling, random oversampling, and SMOTE.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# Licence: MIT

import matplotlib.pyplot as plt
import numpy as np
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from imblearn_extra.classification.tabular.smote import GeometricSMOTE
from imblearn_extra.regression import RegressionOverSampler

RANDOM_STATE = 0
GSMOTE_PARAMS = {'selection_strategy': 'majority', 'truncation_factor': 1.0, 'deformation_factor': 1.0}

# %%
# ## A skewed regression target
#
# The target grows exponentially with the first feature, so its high values are rare.

rng = np.random.RandomState(RANDOM_STATE)
X = rng.uniform(-2, 2, size=(1000, 4))
y = np.exp(1.5 * X[:, 0]) + X[:, 1] + 0.3 * rng.normal(size=1000)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=RANDOM_STATE)

# %%
# ## Rare values and bins
#
# The default relevance is 0 at the median and 1 beyond the upper adjacent value of the box plot. The samples with
# relevance at least 0.8 are rare and form the rare bin, which the oversampler brings to half the size of the normal
# bin, so that a third of the training set is rare.

sampler = RegressionOverSampler(
    GeometricSMOTE(**GSMOTE_PARAMS),
    sampling_strategy=0.5,
    extremes='upper',
    random_state=RANDOM_STATE,
)
X_res, y_res = sampler.fit_resample(X_train, y_train)
print('Target range of each bin:', sampler.bins_.round(2).tolist())
print('Samples generated per bin:', sampler.sampling_strategy_)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
order = np.argsort(y_train)
axes[0].plot(y_train[order], sampler.relevance_[order])
axes[0].axhline(sampler.relevance_threshold, linestyle='--', color='gray')
axes[0].set_xlabel('Target')
axes[0].set_ylabel('Relevance')
axes[0].set_title('Relevance of the target values')
axes[1].hist([y_train, y_res[len(y_train) :]], bins=30, stacked=True, label=['Original', 'Synthetic'])
axes[1].set_xlabel('Target')
axes[1].set_title('Target after oversampling')
axes[1].legend()
plt.tight_layout()

# %%
# ## Errors on the rare values
#
# Each oversampler is wrapped by `RegressionOverSampler` and placed before a random forest in an imbalanced-learn
# pipeline. The root mean squared error is measured on all the test samples and on the rare ones. As in the paper, the
# hyperparameters of Geometric SMOTE should be tuned: its default hypersphere generates samples far from both parents,
# whose interpolated targets are then less accurate. The values below generate on the segment between a rare sample
# and its nearest sample outside its bin, the setting that won most often in a benchmark on three of the paper's
# datasets. Which oversampler works best depends on the data and the learner, so compare them by cross-validation.

threshold = sampler.bins_[1, 0]
oversamplers = {
    'None': None,
    'Random oversampling': RandomOverSampler(),
    'SMOTE': SMOTE(),
    'Geometric SMOTE': GeometricSMOTE(**GSMOTE_PARAMS),
}
for name, oversampler in oversamplers.items():
    regressor = RandomForestRegressor(random_state=RANDOM_STATE)
    if oversampler is not None:
        regression_sampler = RegressionOverSampler(
            oversampler,
            sampling_strategy=0.5,
            extremes='upper',
            random_state=RANDOM_STATE,
        )
        regressor = make_pipeline(regression_sampler, regressor)
    error = (regressor.fit(X_train, y_train).predict(X_test) - y_test) ** 2
    rare = y_test >= threshold
    print(f'{name:>20}: RMSE {np.sqrt(error.mean()):.3f}, RMSE on rare values {np.sqrt(error[rare].mean()):.3f}')
