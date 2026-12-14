"""Test the interpolation generator."""

from collections import Counter

import numpy as np
import pytest
from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra.classification.text.embedding import InterpolationGenerator
from imblearn_extra.classification.text.generation import TextOverSampler
from imblearn_extra.errors import CallBudgetExhaustedError

RANDOM_STATE = 0
N_FEATURES = 30
N_MAJORITY, N_MINORITY = 30, 10
TEXTS = [f'text {index}' for index in range(N_MAJORITY + N_MINORITY)]
LABELS = np.array([0] * N_MAJORITY + [1] * N_MINORITY)
N_SAMPLES = 5
BUDGET = 2


class Embedder:
    """Embed each known text as a fixed random vector, the minority shifted away from the majority."""

    def __init__(self):
        rng = np.random.RandomState(RANDOM_STATE)
        vectors = rng.normal(size=(len(TEXTS), N_FEATURES))
        vectors[N_MAJORITY:] += 1
        self.vectors = dict(zip(TEXTS, vectors, strict=True))

    def __call__(self, texts):
        """Return the vectors, and a far point for unknown texts."""
        return np.array([self.vectors.get(text, np.full(N_FEATURES, 100.0)) for text in texts])

    def __repr__(self):
        """Return a repr without an address, so the test ids match across workers."""
        return 'Embedder()'


class NearestParentDecoder:
    """Return the parent with the largest weight, and record every call."""

    def __init__(self, budget=None):
        self.budget = budget
        self.calls = []

    def decode(self, parents, weights):
        """Record the call and return the heaviest parent."""
        if self.budget is not None and len(self.calls) >= self.budget:
            raise CallBudgetExhaustedError
        self.calls.append((parents, weights))
        return parents[int(np.argmax(weights))]

    def __repr__(self):
        """Return a repr without an address, so the test ids match across workers."""
        return 'NearestParentDecoder()'


class OffTopicDecoder(NearestParentDecoder):
    """Return a text that embeds far from every point."""

    def decode(self, parents, weights):
        """Record the call and return an unknown text."""
        super().decode(parents, weights)
        return 'off topic'


EMBEDDER = Embedder()


def _generator(decoder, **params):
    """Return a fitted generator."""
    return InterpolationGenerator(EMBEDDER, decoder, random_state=RANDOM_STATE, **params).fit(TEXTS, LABELS)


def test_parents_are_passed_to_the_decoder():
    """Test that SMOTE's two parents and their weights reproduce the synthetic point."""
    decoder = NearestParentDecoder()
    _generator(decoder).sample(N_SAMPLES, y=1)
    assert len(decoder.calls) == N_SAMPLES
    for parents, weights in decoder.calls:
        assert len(parents) == len(weights) == 2  # noqa: PLR2004
        assert set(parents) <= set(TEXTS[N_MAJORITY:])
        assert sum(weights) == pytest.approx(1)
        assert min(weights) > 0


def test_on_target_decodings_kept():
    """Test that decodings within the neighborhood of their point are returned."""
    generator = _generator(NearestParentDecoder())
    texts = generator.sample(N_SAMPLES, y=1)
    assert len(texts) == N_SAMPLES
    assert generator.n_decoded_ == N_SAMPLES
    assert generator.n_rejected_ == 0


def test_off_target_decodings_dropped():
    """Test that a decoding embedding far from its point is dropped and counted."""
    generator = _generator(OffTopicDecoder())
    assert generator.sample(N_SAMPLES, y=1) == []
    assert generator.n_rejected_ == N_SAMPLES


def test_max_decode_distance():
    """Test that a zero distance drops every decoding that is not the point itself."""
    generator = _generator(NearestParentDecoder(), max_decode_distance=0.0)
    assert generator.sample(N_SAMPLES, y=1) == []
    assert generator.n_rejected_ == N_SAMPLES


def test_other_classes_reach_the_oversampler():
    """Test that an oversampler that uses the other classes runs on the embeddings of every class."""
    texts = _generator(NearestParentDecoder(), oversampler=BorderlineSMOTE(k_neighbors=3)).sample(N_SAMPLES, y=1)
    assert set(texts) <= set(TEXTS[N_MAJORITY:])


def test_budget_returns_decoded_texts():
    """Test that texts decoded before the budget ran out are returned, and the next call raises."""
    generator = _generator(NearestParentDecoder(budget=BUDGET))
    assert len(generator.sample(N_SAMPLES, y=1)) == BUDGET
    with pytest.raises(CallBudgetExhaustedError):
        generator.sample(N_SAMPLES, y=1)


def test_inside_the_text_sampler():
    """Test that the generator writes the texts of the minority inside the text sampler, after the originals."""
    generator = InterpolationGenerator(EMBEDDER, NearestParentDecoder(), oversampler=SMOTE(k_neighbors=3))
    sampler = TextOverSampler(generator, EMBEDDER, filters=[], random_state=RANDOM_STATE)
    texts, labels = sampler.fit_resample(TEXTS, LABELS)
    assert texts[: len(TEXTS)] == TEXTS
    assert set(texts[len(TEXTS) :]) <= set(TEXTS[N_MAJORITY:])
    assert Counter(labels) == {0: N_MAJORITY, 1: N_MAJORITY}
    assert sampler.generators_[1].embeddings_.shape == (len(TEXTS), N_FEATURES)


@parametrize_with_checks([InterpolationGenerator(EMBEDDER, NearestParentDecoder(), random_state=RANDOM_STATE)])
def test_sklearn_checks(estimator, check):
    """Test that the generator passes the checks of scikit-learn."""
    check(estimator)
