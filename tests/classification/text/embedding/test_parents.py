"""Test the recovery of parents, through the texts and weights the interpolation generator decodes."""

import numpy as np
import pytest
from sklearn.base import BaseEstimator

from imblearn_extra.classification.text.embedding import InterpolationGenerator

RANDOM_STATE = 0
RNG = np.random.RandomState(RANDOM_STATE)
N_FEATURES = 30
N_CLASS, N_OTHER = 20, 5
TEXTS = [f'text {index}' for index in range(N_CLASS + N_OTHER)]
LABELS = np.array([1] * N_CLASS + [0] * N_OTHER)
VECTORS = dict(zip(TEXTS, RNG.normal(size=(len(TEXTS), N_FEATURES)), strict=True))
N_PARENTS = 3
FIRST_PARENT, SECOND_PARENT = 3, 7
STEPS = [0.1, 0.3, 0.5, 0.9]


class Embedder:
    """Embed each known text as a fixed random vector, and an unknown text as the origin."""

    def __call__(self, texts):
        """Return the vectors."""
        return np.array([VECTORS.get(text, np.zeros(N_FEATURES)) for text in texts])

    def __repr__(self):
        """Return a repr without an address, so the test ids match across workers."""
        return 'Embedder()'


class RecordingDecoder:
    """Return the heaviest parent, and record the parents and weights of every call."""

    def __init__(self):
        self.calls = []

    def decode(self, parents, weights):
        """Record the call and return the heaviest parent."""
        self.calls.append((parents, weights))
        return parents[int(np.argmax(weights))]

    def __repr__(self):
        """Return a repr without an address, so the test ids match across workers."""
        return 'RecordingDecoder()'


class SegmentOverSampler(BaseEstimator):
    """Add points of the class on the segment between two of its samples, or a given point."""

    def __init__(self, step=0.5, point=None, sampling_strategy=None):
        self.step = step
        self.point = point
        self.sampling_strategy = sampling_strategy

    def fit_resample(self, X, y):
        """Append the points the strategy asks for."""
        [(label, n_total)] = self.sampling_strategy.items()
        first, second = X[np.flatnonzero(y == label)[[FIRST_PARENT, SECOND_PARENT]]]
        point = first + self.step * (second - first) if self.point is None else np.asarray(self.point)
        n_new = n_total - int(np.sum(y == label))
        return np.vstack([X, np.tile(point, (n_new, 1))]), np.concatenate([y, [label] * n_new])


def decode_one(oversampler, n_parents=None):
    """Return the parents and weights decoded for one synthetic point of the class."""
    decoder = RecordingDecoder()
    generator = InterpolationGenerator(Embedder(), decoder, oversampler, n_parents=n_parents).fit(TEXTS, LABELS)
    generator.sample(1, y=1)
    [(parents, weights)] = decoder.calls
    return parents, np.array(weights)


@pytest.mark.parametrize('step', STEPS)
def test_recover_parents_finds_smote_parents(step):
    """Test that the two parents of a point on a segment, and the step along it, are recovered exactly."""
    parents, weights = decode_one(SegmentOverSampler(step))
    assert parents == [TEXTS[FIRST_PARENT], TEXTS[SECOND_PARENT]]
    np.testing.assert_allclose(weights, [1 - step, step], atol=1e-6)


def test_convex_weights_are_convex():
    """Test that the weights are positive and sum to one, for a point that is no convex combination."""
    _, weights = decode_one(SegmentOverSampler(point=RNG.normal(size=N_FEATURES)))
    assert (weights > 0).all()
    assert weights.sum() == pytest.approx(1)


def test_recover_parents_real_point_is_its_own_parent():
    """Test that a real point is its own single parent."""
    parents, weights = decode_one(SegmentOverSampler(step=0.0))
    assert parents == [TEXTS[FIRST_PARENT]]
    np.testing.assert_allclose(weights, [1.0])


def test_recover_parents_nearest_candidates_only():
    """Test that with `n_parents` the parents are searched among the nearest real points of the class only."""
    parents, _ = decode_one(SegmentOverSampler(step=0.9), n_parents=N_PARENTS)
    assert len(parents) <= N_PARENTS
    assert TEXTS[FIRST_PARENT] not in parents
