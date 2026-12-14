"""Test the recovery of parents."""

import numpy as np
import pytest

from imblearn_extra.classification.text.embedding._parents import convex_weights, recover_parents

RANDOM_STATE = 0
RNG = np.random.RandomState(RANDOM_STATE)
CANDIDATES = RNG.normal(size=(20, 30))
N_PARENTS = 3
FIRST_PARENT, SECOND_PARENT = 3, 7


@pytest.mark.parametrize('step', [0.1, 0.3, 0.5, 0.9])
def test_smote_parents_recovered(step):
    """Test that the two parents of a point on a segment, and the step along it, are recovered exactly."""
    point = CANDIDATES[FIRST_PARENT] + step * (CANDIDATES[SECOND_PARENT] - CANDIDATES[FIRST_PARENT])
    [(indices, weights)] = recover_parents(point[None, :], CANDIDATES)
    np.testing.assert_array_equal(indices, [FIRST_PARENT, SECOND_PARENT])
    np.testing.assert_allclose(weights, [1 - step, step], atol=1e-6)


def test_weights_are_convex():
    """Test that the weights are non-negative and sum to one, for a point that is no convex combination."""
    weights = convex_weights(RNG.normal(size=30), CANDIDATES[:5])
    assert (weights >= 0).all()
    assert weights.sum() == pytest.approx(1)


def test_real_point_is_its_own_parent():
    """Test that a real point is its own single parent."""
    [(indices, weights)] = recover_parents(CANDIDATES[[4]], CANDIDATES)
    np.testing.assert_array_equal(indices, [4])
    np.testing.assert_allclose(weights, [1.0])


def test_nearest_candidates_only():
    """Test that with `n_parents` the parents are searched among the nearest candidates only."""
    point = CANDIDATES[FIRST_PARENT] + 0.9 * (CANDIDATES[SECOND_PARENT] - CANDIDATES[FIRST_PARENT])
    [(indices, _)] = recover_parents(point[None, :], CANDIDATES, N_PARENTS)
    assert indices.size <= N_PARENTS
    assert FIRST_PARENT not in indices
