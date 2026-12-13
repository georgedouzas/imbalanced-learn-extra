"""Test the validation of texts and their embeddings."""

import numpy as np
import pandas as pd
import pytest

from imblearn_extra import InvalidOutputError
from imblearn_extra.classification.text.generation._texts import check_texts, embed

TEXTS = ['good movie', 'bad film']
VALID_INPUTS = [TEXTS, tuple(TEXTS), np.array(TEXTS), pd.Series(TEXTS)]
INVALID_INPUTS = [np.zeros((2, 2)), [1, 2], [['good movie'], ['bad film']], 'good movie']
WRONG_EMBEDDINGS = [np.ones(2), np.ones((3, 2)), np.ones((2, 2, 2))]


def embed_lengths(texts):
    """Embed each text by its number of characters and words."""
    return [[len(text), len(text.split())] for text in texts]


@pytest.mark.parametrize('X', VALID_INPUTS)
def test_check_texts_accepts_sequences_of_strings(X):
    """Test that a one-dimensional sequence of strings becomes an object array."""
    texts = check_texts(X)
    assert texts.dtype == object
    assert list(texts) == TEXTS


@pytest.mark.parametrize('X', INVALID_INPUTS)
def test_check_texts_rejects_other_inputs(X):
    """Test that anything but a one-dimensional sequence of strings is rejected."""
    with pytest.raises(ValueError, match='one-dimensional sequence of strings'):
        check_texts(X)


def test_embed_returns_one_row_per_text():
    """Test that the embeddings have one row per text."""
    assert embed(embed_lengths, TEXTS).shape[0] == len(TEXTS)


@pytest.mark.parametrize('embeddings', WRONG_EMBEDDINGS)
def test_embed_rejects_wrong_shape(embeddings):
    """Test that an embedder not returning one row per text raises a named error."""

    def embedder(texts):
        return embeddings

    with pytest.raises(InvalidOutputError, match=r'shape \(n_texts, n_features\)'):
        embed(embedder, TEXTS)
