"""Test the interpolation generator and its decoder."""

from collections import Counter

import numpy as np
import pytest
from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from joblib import Memory
from sklearn.base import BaseEstimator, clone
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra.classification.generative.text import (
    InterpolationGenerator,
    InterpolationPromptDecoder,
    TextOverSampler,
)
from imblearn_extra.errors import CallBudgetExhaustedError, InvalidTemplateError

RANDOM_STATE = 0
N_FEATURES = 30
N_MAJORITY, N_MINORITY = 30, 10
TEXTS = [f'text {index}' for index in range(N_MAJORITY + N_MINORITY)]
LABELS = np.array([0] * N_MAJORITY + [1] * N_MINORITY)
N_SAMPLES = 5
BUDGET = 2
MINORITY_TEXTS = TEXTS[N_MAJORITY:]
N_PARENTS = 3
FIRST_PARENT, SECOND_PARENT = 0, 7
STEPS = [0.1, 0.3, 0.5, 0.9]
POINT = np.random.RandomState(RANDOM_STATE).normal(size=N_FEATURES)
PARENTS = ['a good movie', 'a dull movie']
WEIGHTS = [0.7, 0.3]


class LLM:
    """Return a fixed text and record the prompts."""

    def __init__(self, response='a fairly good movie'):
        self.response = response
        self.prompts = []

    def __call__(self, prompt, n_samples):
        """Record the prompt and return the response."""
        self.prompts.append(prompt)
        return [self.response] if self.response is not None else []

    def __repr__(self):
        """Return a repr without an address, so the test ids match across workers."""
        return 'LLM()'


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


EMBEDDER = Embedder()


def _generator(decoder, **params):
    """Return a fitted generator."""
    return InterpolationGenerator(EMBEDDER, decoder, random_state=RANDOM_STATE, **params).fit(TEXTS, LABELS)


def _decode_one(oversampler, n_parents=None):
    """Return the parents and weights decoded for one synthetic point of the minority."""
    generator = _generator(NearestParentDecoder(), oversampler=oversampler, n_parents=n_parents)
    generator.sample(1, y=1)
    [(parents, weights)] = generator.decoder_.calls
    return parents, np.array(weights)


def test_prompt_holds_parents_and_weights():
    """Test that the prompt holds both parent texts and their weights."""
    llm = LLM()
    assert InterpolationPromptDecoder(llm).decode(PARENTS, WEIGHTS) == 'a fairly good movie'
    assert '- (weight 0.70) a good movie' in llm.prompts[0]
    assert '- (weight 0.30) a dull movie' in llm.prompts[0]


def test_empty_response():
    """Test that an empty response decodes to an empty string."""
    assert InterpolationPromptDecoder(LLM(response=None)).decode(PARENTS, WEIGHTS) == ''


def test_custom_template():
    """Test that a custom template receives the parents."""
    llm = LLM()
    InterpolationPromptDecoder(llm, template='Blend:\n{parents}').decode(PARENTS, WEIGHTS)
    assert llm.prompts[0].startswith('Blend:\n- (weight 0.70)')


def test_invalid_template():
    """Test that a template without the single field `{parents}` is rejected before any LLM call."""
    llm = LLM()
    with pytest.raises(InvalidTemplateError, match=r'exactly the fields `\{parents\}`'):
        InterpolationPromptDecoder(llm, template='{examples}').decode(PARENTS, WEIGHTS)
    assert not llm.prompts


def test_call_budget():
    """Test that the decoder raises when its call budget is spent."""
    decoder = InterpolationPromptDecoder(LLM(), max_calls=1)
    decoder.decode(PARENTS, WEIGHTS)
    with pytest.raises(CallBudgetExhaustedError):
        decoder.decode(PARENTS, WEIGHTS)


def test_cached_responses_cost_no_call(tmp_path):
    """Test that a second decoder with the same requests reads them from the cache."""
    memory = Memory(location=tmp_path, verbose=0)
    InterpolationPromptDecoder(LLM(), memory=memory).decode(PARENTS, WEIGHTS)
    decoder = InterpolationPromptDecoder(LLM(), memory=memory)
    decoder.decode(PARENTS, WEIGHTS)
    assert decoder.n_calls_ == 0


def test_clone():
    """Test that the decoder clones with its parameters and without its call count."""
    decoder = InterpolationPromptDecoder(LLM(), max_calls=3)
    decoder.decode(PARENTS, WEIGHTS)
    cloned = clone(decoder)
    assert cloned.get_params()['max_calls'] == decoder.max_calls
    assert not hasattr(cloned, 'n_calls_')


def test_parents_are_passed_to_the_decoder():
    """Test that SMOTE's two parents and their weights reproduce the synthetic point."""
    generator = _generator(NearestParentDecoder())
    generator.sample(N_SAMPLES, y=1)
    assert len(generator.decoder_.calls) == N_SAMPLES
    for parents, weights in generator.decoder_.calls:
        assert len(parents) == len(weights) == 2  # noqa: PLR2004
        assert set(parents) <= set(TEXTS[N_MAJORITY:])
        assert sum(weights) == pytest.approx(1)
        assert min(weights) > 0


@pytest.mark.parametrize('step', STEPS)
def test_recover_parents_finds_smote_parents(step):
    """Test that the two parents of a point on a segment, and the step along it, are recovered exactly."""
    parents, weights = _decode_one(SegmentOverSampler(step))
    assert parents == [MINORITY_TEXTS[FIRST_PARENT], MINORITY_TEXTS[SECOND_PARENT]]
    np.testing.assert_allclose(weights, [1 - step, step], atol=1e-6)


def test_convex_weights_are_convex():
    """Test that the weights are positive and sum to one, for a point that is no convex combination."""
    _, weights = _decode_one(SegmentOverSampler(point=POINT))
    assert (weights > 0).all()
    assert weights.sum() == pytest.approx(1)


def test_recover_parents_real_point_is_its_own_parent():
    """Test that a real point is its own single parent."""
    parents, weights = _decode_one(SegmentOverSampler(step=0.0))
    assert parents == [MINORITY_TEXTS[FIRST_PARENT]]
    np.testing.assert_allclose(weights, [1.0])


def test_recover_parents_nearest_candidates_only():
    """Test that with `n_parents` the parents are searched among the nearest real points of the class only."""
    parents, _ = _decode_one(SegmentOverSampler(step=0.9), n_parents=N_PARENTS)
    assert len(parents) <= N_PARENTS
    assert MINORITY_TEXTS[SECOND_PARENT] in parents
    assert MINORITY_TEXTS[FIRST_PARENT] not in parents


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


def test_refit_restarts_the_budget():
    """Test that a refit after a spent budget decodes again, and that the decoder passed is unchanged."""
    decoder = NearestParentDecoder(budget=BUDGET)
    generator = _generator(decoder)
    assert len(generator.sample(N_SAMPLES, y=1)) == BUDGET
    assert len(generator.fit(TEXTS, LABELS).sample(N_SAMPLES, y=1)) == BUDGET
    assert decoder.calls == []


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
