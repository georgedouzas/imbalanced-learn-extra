"""Test the template check and the feedback of text generation."""

import numpy as np
import pytest

from imblearn_extra.classification.text.generation._optimization import check_template, diversity, round_feedback

RECORDS = [
    {'text': 'a new review', 'accepted': True, 'reason': None},
    {'text': 'a copy', 'accepted': False, 'reason': 'NoveltyFilter'},
    {'text': 'off topic', 'accepted': False, 'reason': 'FidelityFilter'},
]
HELD_OUT = ['a missed review', 'a found review']
PREDICTED = np.array([False, True])
ACCEPTED_EMBEDDINGS = np.array([[1.0, 0.0]])


@pytest.mark.parametrize(
    ('template', 'valid'),
    [
        ('Write {n_samples} texts of {label}, like {examples}', True),
        ('Write texts of {label}, like {examples}', False),
        ('Write {n_samples} texts of {label}, like {examples} by {author}', False),
        ('Write {n_samples texts', False),
    ],
)
def test_check_template(template, valid):
    """Test that a text template is valid only with exactly its three fields."""
    assert check_template(template) is valid


@pytest.mark.parametrize(
    ('embeddings', 'value'),
    [(np.array([[1.0, 0.0], [0.0, 1.0]]), 1.0), (np.array([[1.0, 0.0], [2.0, 0.0]]), 0.0), (np.empty((1, 2)), 0.0)],
)
def test_diversity(embeddings, value):
    """Test that the diversity is one minus the mean cosine similarity, and zero for fewer than two texts."""
    assert diversity(embeddings) == pytest.approx(value)


def test_round_feedback():
    """Test that the feedback holds the recall, the missed texts, and the rejected texts with their filter."""
    feedback = round_feedback(1, 2, RECORDS, HELD_OUT, PREDICTED, ACCEPTED_EMBEDDINGS)
    assert feedback['class'] == 1
    assert feedback['round'] == 2  # noqa: PLR2004
    assert feedback['recall'] == pytest.approx(0.5)
    assert feedback['misclassified'] == ['a missed review']
    assert feedback['rejected'] == [('a copy', 'NoveltyFilter'), ('off topic', 'FidelityFilter')]
    assert (feedback['n_candidates'], feedback['n_accepted']) == (len(RECORDS), 1)
