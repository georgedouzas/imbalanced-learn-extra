"""Test the filters of the text oversampler."""

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra.classification.text.generation import BaseFilter, FidelityFilter, NoveltyFilter, SupportFilter

EMBEDDINGS = np.array([[1.0, 0.0], [1.0, 0.2], [0.9, 0.1], [0.0, 1.0], [0.2, 1.0]])
IS_CLASS = np.array([False, False, False, True, True])
FILTERS = [FidelityFilter(), NoveltyFilter(duplicate_threshold=0.999), SupportFilter()]


def test_base_filter_is_abstract():
    """Test that the base filter cannot be instantiated."""
    with pytest.raises(TypeError, match='abstract'):
        BaseFilter()


@pytest.mark.parametrize('filter_', FILTERS)
def test_accepts_typical_candidate(filter_):
    """Test that every filter accepts a new candidate inside its class."""
    filter_.fit(EMBEDDINGS, IS_CLASS)
    assert filter_.predict(np.array([[0.1, 1.1]])).tolist() == [1]


def test_fidelity_rejects_off_label():
    """Test that a candidate assigned to another class is rejected."""
    filter_ = FidelityFilter().fit(EMBEDDINGS, IS_CLASS)
    assert filter_.predict(np.array([[1.0, 0.1]])).tolist() == [-1]


def test_fidelity_custom_classifier():
    """Test that a custom proxy classifier is cloned and used."""
    classifier = KNeighborsClassifier(n_neighbors=1)
    filter_ = FidelityFilter(classifier=classifier, threshold=1.0).fit(EMBEDDINGS, IS_CLASS)
    assert filter_.classifier_ is not classifier
    assert filter_.predict(np.array([[0.0, 0.9]])).tolist() == [1]


def test_fidelity_without_class_texts():
    """Test that every candidate is rejected when no real text is of the class."""
    filter_ = FidelityFilter().fit(EMBEDDINGS, np.zeros(len(EMBEDDINGS), dtype=bool))
    assert filter_.predict(np.array([[0.0, 0.9]])).tolist() == [-1]


def test_novelty_rejects_partial_fitted_duplicate():
    """Test that a candidate duplicating an embedding added with `partial_fit` is rejected."""
    filter_ = NoveltyFilter().fit(EMBEDDINGS, IS_CLASS)
    candidate = np.array([[0.5, -1.0]])
    assert filter_.predict(candidate).tolist() == [1]
    assert filter_.partial_fit(candidate).predict(candidate).tolist() == [-1]


def test_novelty_partial_fit_before_fit():
    """Test that `partial_fit` on an unfitted filter fits it."""
    filter_ = NoveltyFilter().partial_fit(EMBEDDINGS)
    assert filter_.predict(EMBEDDINGS[:1]).tolist() == [-1]


def test_support_rejects_far_candidate():
    """Test that a candidate far from its class is rejected."""
    filter_ = SupportFilter().fit(EMBEDDINGS, IS_CLASS)
    assert filter_.predict(np.array([[5.0, 5.0]])).tolist() == [-1]


def test_support_accepts_class_with_one_text():
    """Test that a class with a single real text has no radius, so its candidates are accepted."""
    filter_ = SupportFilter().fit(EMBEDDINGS[:4], IS_CLASS[:4])
    assert filter_.radius_ is None
    assert filter_.predict(np.array([[5.0, 5.0]])).tolist() == [1]


@parametrize_with_checks(FILTERS)
def test_sklearn_checks(estimator, check):
    """Test that the estimator passes the checks of scikit-learn."""
    check(estimator)
