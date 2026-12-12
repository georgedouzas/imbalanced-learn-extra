"""Test the filters of the text oversampler."""

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra.text.generation import BaseFilter, FidelityFilter, NoveltyFilter, SupportFilter

EMBEDDINGS = np.array([[1.0, 0.0], [1.0, 0.2], [0.9, 0.1], [0.0, 1.0], [0.2, 1.0]])
LABELS = np.array([1, 1, 1, 0, 0])
NO_ACCEPTED = np.empty((0, 2))
FILTERS = [FidelityFilter(), NoveltyFilter(duplicate_threshold=0.999), SupportFilter()]


def test_base_filter_is_abstract():
    """Test that the base filter cannot be instantiated."""
    with pytest.raises(TypeError, match='abstract'):
        BaseFilter()


@pytest.mark.parametrize('filter_', FILTERS)
def test_accepts_typical_candidate(filter_):
    """Test that every filter accepts a new candidate inside its class."""
    filter_.fit(EMBEDDINGS, LABELS)
    assert filter_.reject(np.array([[0.1, 1.1]]), 0, NO_ACCEPTED) is None


def test_fidelity_rejects_off_label():
    """Test that a candidate assigned to another class is rejected."""
    filter_ = FidelityFilter().fit(EMBEDDINGS, LABELS)
    assert filter_.reject(np.array([[1.0, 0.1]]), 0, NO_ACCEPTED) == 'fidelity'


def test_fidelity_custom_classifier():
    """Test that a custom proxy classifier is cloned and used."""
    classifier = KNeighborsClassifier(n_neighbors=1)
    filter_ = FidelityFilter(classifier=classifier, threshold=1.0).fit(EMBEDDINGS, LABELS)
    assert filter_.classifier_ is not classifier
    assert filter_.reject(np.array([[0.0, 0.9]]), 0, NO_ACCEPTED) is None


def test_novelty_rejects_accepted_duplicate():
    """Test that a candidate duplicating an accepted candidate is rejected."""
    filter_ = NoveltyFilter().fit(EMBEDDINGS, LABELS)
    candidate = np.array([[0.5, -1.0]])
    assert filter_.reject(candidate, 0, NO_ACCEPTED) is None
    assert filter_.reject(candidate, 0, candidate) == 'novelty'


def test_support_rejects_far_candidate():
    """Test that a candidate far from its class is rejected."""
    filter_ = SupportFilter().fit(EMBEDDINGS, LABELS)
    assert filter_.reject(np.array([[5.0, 5.0]]), 0, NO_ACCEPTED) == 'support'


def test_support_accepts_class_with_one_text():
    """Test that a class with a single real text has no radius, so its candidates are accepted."""
    filter_ = SupportFilter().fit(EMBEDDINGS[:4], LABELS[:4])
    assert 0 not in filter_.radii_
    assert filter_.reject(np.array([[5.0, 5.0]]), 0, NO_ACCEPTED) is None


@parametrize_with_checks(FILTERS)
def test_sklearn_checks(estimator, check):
    """Test that the estimator passes the checks of scikit-learn."""
    check(estimator)
