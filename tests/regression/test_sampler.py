"""Test the relevance of continuous targets and the regression oversampler."""

from collections import Counter

import numpy as np
import pytest
from imblearn.over_sampling import ADASYN, SMOTE, RandomOverSampler
from imblearn.pipeline import make_pipeline as make_imblearn_pipeline
from imblearn.utils.estimator_checks import parametrize_with_checks as parametrize_with_imblearn_checks
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.exceptions import NotFittedError
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils._param_validation import InvalidParameterError
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra.classification.tabular.smote import GeometricSMOTE
from imblearn_extra.classification.text.generation import PromptGenerator, TextOverSampler
from imblearn_extra.regression import BoxPlotRelevance, RegressionOverSampler

RANDOM_STATE = 0
RNG = np.random.RandomState(RANDOM_STATE)
X = RNG.normal(size=(200, 3))
Y = np.exp(X[:, 0] + RNG.normal(size=200)) - np.exp(-X[:, 1] + RNG.normal(size=200))
N_SAMPLES = X.shape[0]
N_BINS = 3
OVERSAMPLERS = [SMOTE(), ADASYN(), RandomOverSampler(), GeometricSMOTE()]
CHECKED_OVERSAMPLER = RegressionOverSampler(SMOTE(k_neighbors=2), random_state=RANDOM_STATE)
TEXTS = [f'review {index}' for index in range(12)] + ['great masterpiece', 'great classic', 'great gem']
TEXT_TARGETS = [5.0 + 0.1 * index for index in range(12)] + [9.5, 9.8, 10.0]
FOLD_Y = np.concatenate([np.linspace(0, 10, 60), np.linspace(30, 31, 10)])
FOLD_X = (FOLD_Y + RNG.normal(size=FOLD_Y.size)).reshape(-1, 1)
FOLD_TRAIN = np.concatenate([np.arange(0, 60, 4), np.arange(60, 70)])
FOLD_TEST = np.setdiff1d(np.arange(FOLD_Y.size), FOLD_TRAIN)
OUTLIER_Y = np.concatenate([[-30.0, -20.0], np.linspace(-5, 5, 21), [20.0, 30.0]])
Y_WITHOUT_OUTLIERS = np.linspace(-5, 5, 21)
OUTLIER_MEDIAN = 0.0
ADJACENT = 5.0
HALFWAY = 2.5
OUTLIER = 20.0
OUTLIER_X = OUTLIER_Y.reshape(-1, 1)
LOWER_RARE, UPPER_RARE = [0, 1], [23, 24]
N_NORMAL = 21


def outlier_relevance(y):
    """Return relevance 1 for the outliers and 0 for the other values."""
    return (np.abs(y) >= OUTLIER).astype(float)


def resample(oversampler, **params):
    """Return the fitted sampler and the resampled data of the shared continuous target."""
    sampler = RegressionOverSampler(oversampler, random_state=RANDOM_STATE, **params)
    X_res, y_res = sampler.fit_resample(X, Y)
    return sampler, X_res, y_res


def synthetic_bins(sampler, y_res):
    """Return the bin of each synthetic target, from the target ranges of the bins."""
    y_new = y_res[N_SAMPLES:]
    return np.array(
        [np.flatnonzero((sampler.bins_[:, 0] <= value) & (value <= sampler.bins_[:, 1]))[0] for value in y_new],
    )


class WordCounts:
    """Embed each text by the counts of a few words."""

    def __call__(self, texts):
        """Return the embeddings."""
        return np.array([[text.split().count(word) for word in ('review', 'great', 'classic')] for text in texts])

    def __repr__(self):
        """Return a repr without an address, so the test ids match across workers."""
        return 'WordCounts()'


def llm(prompt, n_samples):
    """Write new great reviews."""
    return [f'great film {index}' for index in range(n_samples)]


def test_relevance_both_extremes():
    """Test that the median has relevance 0 and the values beyond the adjacent values relevance 1."""
    relevance = BoxPlotRelevance('both').fit_transform(OUTLIER_Y)
    assert relevance[OUTLIER_Y == OUTLIER_MEDIAN] == 0
    assert np.all(relevance[np.abs(OUTLIER_Y) >= ADJACENT] == 1)
    assert np.all((relevance >= 0) & (relevance <= 1))


@pytest.mark.parametrize(
    ('extremes', 'other_side'),
    [('upper', OUTLIER_Y < OUTLIER_MEDIAN), ('lower', OUTLIER_Y > OUTLIER_MEDIAN)],
)
def test_relevance_one_extreme(extremes, other_side):
    """Test that the values on the other side of the median have relevance 0."""
    relevance = BoxPlotRelevance(extremes).fit_transform(OUTLIER_Y)
    assert np.all(relevance[other_side] == 0)
    assert relevance[~other_side].max() == 1


def test_relevance_hermite_step():
    """Test that the relevance is a cubic Hermite step with zero slopes from the median to the adjacent value."""
    relevance = BoxPlotRelevance('upper').fit_transform(OUTLIER_Y)
    assert relevance[OUTLIER_Y == HALFWAY] == pytest.approx(0.5)


def test_relevance_without_outliers():
    """Test that a side of the median without values beyond its adjacent value is not extreme."""
    relevance = BoxPlotRelevance('both').fit(Y_WITHOUT_OUTLIERS)
    assert relevance.lower_ is None
    assert relevance.upper_ is None
    assert np.all(relevance.transform(Y_WITHOUT_OUTLIERS) == 0)


@pytest.mark.parametrize(
    ('extremes', 'lower', 'upper'),
    [('both', -ADJACENT, ADJACENT), ('upper', None, ADJACENT), ('lower', -ADJACENT, None)],
)
def test_fitted_control_points(extremes, lower, upper):
    """Test that fit learns the median and the adjacent values of the extremes in use."""
    relevance = BoxPlotRelevance(extremes).fit(OUTLIER_Y)
    assert relevance.median_ == OUTLIER_MEDIAN
    assert relevance.lower_ == lower
    assert relevance.upper_ == upper


def test_transform_uses_fitted_control_points():
    """Test that a subset without outliers gets the relevance its values have in the fitted target."""
    relevance = BoxPlotRelevance().fit(OUTLIER_Y)
    is_subset = np.abs(OUTLIER_Y) <= ADJACENT
    assert np.array_equal(relevance.transform(OUTLIER_Y[is_subset]), relevance.transform(OUTLIER_Y)[is_subset])
    assert relevance.transform(OUTLIER_Y[is_subset]).max() == 1


def test_unfitted_and_cloned():
    """Test that transform requires a fit and that a clone keeps the parameters only."""
    relevance = BoxPlotRelevance('upper')
    with pytest.raises(NotFittedError):
        relevance.transform(OUTLIER_Y)
    cloned = clone(relevance.fit(OUTLIER_Y))
    assert cloned.get_params() == {'extremes': 'upper'}
    assert not hasattr(cloned, 'median_')


def test_invalid_extremes():
    """Test that an unknown extreme is rejected."""
    with pytest.raises(InvalidParameterError):
        BoxPlotRelevance('middle').fit(OUTLIER_Y)


def test_bins_by_increasing_target():
    """Test that the normal samples form bin 0 and each region of rare values a bin, by increasing target."""
    sampler = RegressionOverSampler(RandomOverSampler(random_state=0), relevance=outlier_relevance)
    sampler.fit_resample(OUTLIER_X, OUTLIER_Y)
    assert sampler.bins_.tolist() == [[-5, 5], [-30, -20], [20, 30]]
    assert sampler.sampling_strategy_ == {1: N_NORMAL - 2, 2: N_NORMAL - 2}
    drawn = sampler.oversampler_.sample_indices_[OUTLIER_Y.size :]
    assert set(drawn) == {*LOWER_RARE, *UPPER_RARE}
    assert np.isin(drawn, LOWER_RARE).sum() == N_NORMAL - 2


@pytest.mark.parametrize('oversampler', OVERSAMPLERS[:3])
def test_any_oversampler(oversampler):
    """Test that the original samples come first and every synthetic target lies in its bin."""
    sampler, X_res, y_res = resample(oversampler)
    assert np.array_equal(X_res[:N_SAMPLES], X)
    assert np.array_equal(y_res[:N_SAMPLES], Y)
    assert y_res.size > N_SAMPLES
    assert y_res.dtype.kind == 'f'
    bins = np.array([0 if value == 0 else 1 for value in synthetic_bins(sampler, y_res)])
    assert np.all(bins == 1)


def test_class_labels_pass_through():
    """Test that class labels are passed to the oversampler unchanged."""
    X_cls, y_cls = make_classification(weights=[0.8, 0.2], random_state=RANDOM_STATE)
    X_res, y_res = RegressionOverSampler(SMOTE(random_state=RANDOM_STATE)).fit_resample(X_cls, y_cls)
    X_exp, y_exp = SMOTE(random_state=RANDOM_STATE).fit_resample(X_cls, y_cls)
    assert np.array_equal(X_res, X_exp)
    assert np.array_equal(y_res, y_exp)


def test_whole_number_float_target():
    """Test that a float target of whole numbers is resampled as continuous, not passed through as class labels."""
    y_rounded = np.round(Y * 10)
    sampler = RegressionOverSampler(SMOTE(), random_state=RANDOM_STATE)
    _, y_res = sampler.fit_resample(X, y_rounded)
    assert hasattr(sampler, 'bins_')
    assert y_res.size > N_SAMPLES


def test_two_float_values_pass_through():
    """Test that a float target with two values is passed to the oversampler as class labels."""
    X_cls, y_cls = make_classification(weights=[0.8, 0.2], random_state=RANDOM_STATE)
    sampler = RegressionOverSampler(SMOTE(random_state=RANDOM_STATE))
    _, y_res = sampler.fit_resample(X_cls, y_cls.astype(float))
    assert not hasattr(sampler, 'bins_')
    assert Counter(y_res) == {0.0: Counter(y_cls)[0], 1.0: Counter(y_cls)[0]}


def test_rare_bins_reach_normal_size():
    """Test that the default sampling strategy brings every rare bin to the size of the normal bin."""
    sampler, _, y_res = resample(SMOTE())
    is_rare = sampler.relevance_ >= sampler.relevance_threshold
    counts = Counter(np.digitize(y_res, [sampler.bins_[0, 0], sampler.bins_[0, 1]], right=False))
    assert sampler.bins_.shape == (N_BINS, 2)
    assert set(sampler.sampling_strategy_) == {1, 2}
    assert len(y_res) == N_BINS * (~is_rare).sum()
    assert len(counts) == N_BINS


def test_float_sampling_strategy():
    """Test that a float brings every rare bin to that fraction of the normal bin."""
    sampler, _, y_res = resample(SMOTE(), sampling_strategy=0.5)
    n_normal = (sampler.relevance_ < sampler.relevance_threshold).sum()
    assert len(y_res) == n_normal + 2 * int(0.5 * n_normal)


def test_one_extreme():
    """Test that one extreme gives a single rare bin."""
    sampler, _, _ = resample(SMOTE(), extremes='upper')
    assert sampler.bins_.shape == (2, 2)
    assert sampler.bins_[1, 0] > np.median(Y)


@pytest.mark.parametrize(
    ('threshold', 'relevance', 'match'),
    [(1.0, lambda y: np.zeros_like(y) + 0.5, 'No target'), (0.1, np.ones_like, 'Every target')],
)
def test_rare_samples_required(threshold, relevance, match):
    """Test that a target without rare or without normal samples is rejected."""
    with pytest.raises(ValueError, match=match):
        resample(SMOTE(), relevance=relevance, relevance_threshold=threshold)


def test_invalid_relevance():
    """Test that a relevance outside [0, 1] is rejected."""
    with pytest.raises(ValueError, match='relevance function'):
        resample(SMOTE(), relevance=lambda y: y)


def test_relevance_estimator_left_unfitted():
    """Test that an unfitted relevance estimator gives the default relevance and stays unfitted."""
    relevance = BoxPlotRelevance(extremes='upper')
    sampler, _, y_res = resample(SMOTE(), relevance=relevance)
    default, _, y_default = resample(SMOTE(), extremes='upper')
    assert np.array_equal(sampler.relevance_, default.relevance_)
    assert np.array_equal(y_res, y_default)
    assert not hasattr(relevance, 'median_')


def test_frozen_relevance_in_cross_validation():
    """Test that a frozen relevance fitted on the whole target resamples a fold without outliers of its own."""
    cv = [(FOLD_TRAIN, FOLD_TEST)]
    sampler = RegressionOverSampler(SMOTE(k_neighbors=2), random_state=RANDOM_STATE)
    with pytest.raises(ValueError, match='No target'):
        cross_val_score(make_imblearn_pipeline(sampler, LinearRegression()), FOLD_X, FOLD_Y, cv=cv, error_score='raise')
    relevance = FrozenEstimator(BoxPlotRelevance().fit(FOLD_Y))
    pipeline = make_imblearn_pipeline(clone(sampler).set_params(relevance=relevance), LinearRegression())
    assert cross_val_score(pipeline, FOLD_X, FOLD_Y, cv=cv, error_score='raise').shape == (1,)
    fitted = pipeline.fit(FOLD_X[FOLD_TRAIN], FOLD_Y[FOLD_TRAIN])[0]
    assert np.array_equal(fitted.relevance_, relevance.transform(FOLD_Y[FOLD_TRAIN]))


def test_geometric_smote_parents():
    """Test that every synthetic target of Geometric SMOTE lies between its parents, closer to the closer one."""
    sampler, _, y_res = resample(GeometricSMOTE(selection_strategy='combined'))
    parents, distances = sampler.oversampler_.parents_, sampler.oversampler_.parent_distances_
    first, second, y_new = Y[parents[:, 0]], Y[parents[:, 1]], y_res[N_SAMPLES:]
    assert np.all((np.minimum(first, second) - 1e-9 <= y_new) & (y_new <= np.maximum(first, second) + 1e-9))
    closer_first = distances[:, 0] < distances[:, 1]
    assert np.all(np.abs(y_new - first)[closer_first] <= np.abs(y_new - second)[closer_first] + 1e-9)
    assert sampler.regressors_ == {}


def test_duplicates_keep_targets():
    """Test that random oversampling duplicates the targets of the originals."""
    _, X_res, y_res = resample(RandomOverSampler())
    for row, value in zip(X_res[N_SAMPLES:], y_res[N_SAMPLES:], strict=True):
        assert value == Y[np.flatnonzero((row == X).all(axis=1))[0]]


def test_custom_regressor():
    """Test that the synthetic targets are the clipped predictions of the regressor fitted per bin."""
    sampler, X_res, y_res = resample(SMOTE(), regressor=LinearRegression())
    for label, regressor in sampler.regressors_.items():
        assert isinstance(regressor, LinearRegression)
        low, high = sampler.bins_[label]
        predictions = np.clip(regressor.predict(X_res[N_SAMPLES:]), low, high)
        assert np.isin(y_res[N_SAMPLES:], predictions).any()


def test_pipeline_with_regressor():
    """Test that the sampler works in an imbalanced-learn pipeline with a regressor."""
    pipeline = make_imblearn_pipeline(RegressionOverSampler(SMOTE(), random_state=RANDOM_STATE), LinearRegression())
    assert pipeline.fit(X, Y).predict(X).shape == Y.shape


def test_text_regression():
    """Test that a text oversampler resamples texts with a regressor pipeline that embeds them."""
    regressor = make_pipeline(FunctionTransformer(WordCounts()), KNeighborsRegressor(n_neighbors=2, weights='distance'))
    oversampler = TextOverSampler(PromptGenerator(llm), WordCounts(), filters=[])
    sampler = RegressionOverSampler(oversampler, extremes='upper', regressor=regressor, random_state=RANDOM_STATE)
    texts, targets = sampler.fit_resample(TEXTS, TEXT_TARGETS)
    assert list(texts[: len(TEXTS)]) == TEXTS
    assert len(texts) == len(targets) > len(TEXTS)
    low, high = sampler.bins_[1]
    assert np.all((low <= targets[len(TEXTS) :]) & (targets[len(TEXTS) :] <= high))


@parametrize_with_checks([CHECKED_OVERSAMPLER])
def test_sklearn_checks(estimator, check):
    """Test that the estimator passes the checks of scikit-learn."""
    check(estimator)


@parametrize_with_imblearn_checks([CHECKED_OVERSAMPLER])
def test_imblearn_checks(estimator, check):
    """Test that the sampler passes the checks of imbalanced-learn."""
    check(estimator)
