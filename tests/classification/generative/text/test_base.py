"""Test the validation of texts and their embeddings, through the sampler that embeds them."""

import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import RandomOverSampler

from imblearn_extra import InvalidOutputError
from imblearn_extra.classification.generative.text import EmbeddingOverSampler

TEXTS = ['good movie', 'bad film', 'great plot', 'fine cast']
LABELS = [0, 0, 0, 1]
VALID_INPUTS = [TEXTS, tuple(TEXTS), np.array(TEXTS), pd.Series(TEXTS)]
INVALID_INPUTS = [np.zeros((4, 2)), [1, 2, 3, 4], [[text] for text in TEXTS]]
WRONG_EMBEDDINGS = [np.ones(4), np.ones((3, 2)), np.ones((4, 2, 2))]


def embed_lengths(texts):
    """Embed each text by its number of characters and words."""
    return [[len(text), len(text.split())] for text in texts]


def make_sampler(embedder=embed_lengths):
    """Return a sampler that embeds the texts and repeats the minority embeddings."""
    return EmbeddingOverSampler(embedder, RandomOverSampler(random_state=0))


@pytest.mark.parametrize('X', VALID_INPUTS)
def test_check_texts_accepts_sequences_of_strings(X):
    """Test that a one-dimensional sequence of strings is embedded one row per text."""
    X_res, y_res = make_sampler().fit_resample(X, LABELS)
    np.testing.assert_array_equal(X_res[: len(TEXTS)], embed_lengths(TEXTS))
    assert len(y_res) == X_res.shape[0]


@pytest.mark.parametrize('X', INVALID_INPUTS)
def test_check_texts_rejects_other_inputs(X):
    """Test that anything but a one-dimensional sequence of strings is rejected."""
    with pytest.raises(ValueError, match='one-dimensional sequence of strings'):
        make_sampler().fit_resample(X, LABELS)


@pytest.mark.parametrize('embeddings', WRONG_EMBEDDINGS)
def test_embed_rejects_wrong_shape(embeddings):
    """Test that an embedder not returning one row per text raises a named error."""

    def embedder(texts):
        return embeddings

    with pytest.raises(InvalidOutputError, match=r'shape \(n_texts, n_features\)'):
        make_sampler(embedder).fit_resample(TEXTS, LABELS)
