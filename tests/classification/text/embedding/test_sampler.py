"""Test the embedding oversampler."""

from collections import Counter

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.utils.estimator_checks import parametrize_with_checks as parametrize_with_imblearn_checks
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra.classification.tabular.smote import GeometricSMOTE
from imblearn_extra.classification.text.embedding import EmbeddingOverSampler

TEXT_INPUT_REASON = (
    'imbalanced-learn runs its sampler checks on a numeric feature matrix, ignoring the tags that declare text input, '
    'while the sampler takes a one-dimensional sequence of texts.'
)
TEXT_INPUT_CHECKS = [
    'check_samplers_2d_target',
    'check_samplers_fit',
    'check_samplers_fit_resample',
    'check_samplers_list',
    'check_samplers_multiclass_ova',
    'check_samplers_one_label',
    'check_samplers_preserve_dtype',
    'check_samplers_sample_indices',
    'check_samplers_sampling_strategy_fit_resample',
    'check_samplers_string',
    'check_samplers_sparse',
    'check_samplers_pandas_sparse',
    'check_samplers_pandas',
]
EXPECTED_FAILED_CHECKS = dict.fromkeys(TEXT_INPUT_CHECKS, TEXT_INPUT_REASON)
RANDOM_STATE = 0
VOCABULARY = ['good', 'great', 'fine', 'bad', 'poor', 'awful']
POSITIVE = ['good movie', 'great film', 'fine plot', 'good great', 'great fine', 'fine good']
NEGATIVE = [f'{first} {second}' for first in ['bad', 'poor', 'awful'] for second in ['movie', 'film', 'plot', 'story']]
TEXTS = POSITIVE + NEGATIVE
LABELS = np.array([1] * len(POSITIVE) + [0] * len(NEGATIVE))
OVERSAMPLERS = [SMOTE(k_neighbors=3), GeometricSMOTE(k_neighbors=3), RandomOverSampler()]


class WordCounts:
    """Embed each text by the counts of the words of the vocabulary."""

    def __call__(self, texts):
        """Return the embeddings."""
        return np.array([[text.split().count(word) for word in VOCABULARY] + [1.0] for text in texts])

    def __repr__(self):
        """Return a repr without an address, so the test ids match across workers."""
        return 'WordCounts()'


def test_embedding_output():
    """Test that the output is the embeddings, originals first, with the classes balanced."""
    embeddings, labels = EmbeddingOverSampler(
        WordCounts(),
        SMOTE(k_neighbors=3),
        random_state=RANDOM_STATE,
    ).fit_resample(
        TEXTS,
        LABELS,
    )
    assert embeddings.shape == (2 * len(NEGATIVE), len(VOCABULARY) + 1)
    np.testing.assert_array_equal(embeddings[: len(TEXTS)], WordCounts()(TEXTS))
    assert Counter(labels.tolist()) == {0: len(NEGATIVE), 1: len(NEGATIVE)}


def test_sampling_strategy_replaces_the_oversampler_strategy():
    """Test that the sampler's strategy, not the oversampler's, sets the number of embeddings."""
    sampler = EmbeddingOverSampler(
        WordCounts(),
        SMOTE(k_neighbors=3, sampling_strategy='not majority'),
        sampling_strategy={1: len(POSITIVE) + 2},
        random_state=RANDOM_STATE,
    )
    _, labels = sampler.fit_resample(TEXTS, LABELS)
    assert Counter(labels.tolist())[1] == len(POSITIVE) + 2


def test_oversamplers():
    """Test that the library's and imbalanced-learn's oversamplers run in embedding space."""
    for oversampler in OVERSAMPLERS:
        _, labels = EmbeddingOverSampler(WordCounts(), oversampler, random_state=RANDOM_STATE).fit_resample(
            TEXTS,
            LABELS,
        )
        assert Counter(labels.tolist())[1] == len(NEGATIVE)


def test_reproducible():
    """Test that the same random state gives the same embeddings."""
    first = EmbeddingOverSampler(WordCounts(), SMOTE(k_neighbors=3), random_state=RANDOM_STATE).fit_resample(
        TEXTS,
        LABELS,
    )[0]
    second = EmbeddingOverSampler(WordCounts(), SMOTE(k_neighbors=3), random_state=RANDOM_STATE).fit_resample(
        TEXTS,
        LABELS,
    )[0]
    np.testing.assert_array_equal(first, second)


def test_series_input():
    """Test that a pandas Series of texts gives an array of embeddings and a Series of labels."""
    texts, labels = pd.Series(TEXTS), pd.Series(LABELS, name='label')
    embeddings, labels_resampled = EmbeddingOverSampler(
        WordCounts(),
        SMOTE(k_neighbors=3),
        random_state=RANDOM_STATE,
    ).fit_resample(texts, labels)
    assert isinstance(embeddings, np.ndarray)
    assert isinstance(labels_resampled, pd.Series)
    assert labels_resampled.name == 'label'


@parametrize_with_checks(
    [EmbeddingOverSampler(WordCounts(), random_state=RANDOM_STATE)],
    expected_failed_checks=lambda _: EXPECTED_FAILED_CHECKS,
)
def test_sklearn_checks(estimator, check):
    """Test that the sampler passes the checks of scikit-learn."""
    check(estimator)


@parametrize_with_imblearn_checks(
    [EmbeddingOverSampler(WordCounts(), random_state=RANDOM_STATE)],
    expected_failed_checks=lambda _: EXPECTED_FAILED_CHECKS,
)
def test_imblearn_checks(estimator, check):
    """Test that the sampler passes the checks of imbalanced-learn."""
    check(estimator)
