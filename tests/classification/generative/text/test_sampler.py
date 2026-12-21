"""Test the text oversampler."""

from collections import Counter

import numpy as np
import pytest
from imblearn.pipeline import Pipeline
from imblearn.utils.estimator_checks import parametrize_with_checks as parametrize_with_imblearn_checks
from sklearn.base import BaseEstimator
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.utils._param_validation import InvalidParameterError
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra import InvalidOutputError
from imblearn_extra.classification.generative.llm import TextualGradientOptimizer
from imblearn_extra.classification.generative.text import (
    BaseFilter,
    FidelityFilter,
    NoveltyFilter,
    PromptGenerator,
    TextOverSampler,
)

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
]
EXPECTED_FAILED_CHECKS = dict.fromkeys(TEXT_INPUT_CHECKS, TEXT_INPUT_REASON)

POSITIVE = [
    'good movie',
    'great film',
    'nice plot',
    'good acting',
    'great music',
    'nice story',
    'good plot',
    'great movie',
]
NEGATIVE = ['bad movie', 'awful film', 'poor plot']
NEUTRAL = ['fine movie', 'okay film']
TEXTS = POSITIVE + NEGATIVE
LABELS = [1] * len(POSITIVE) + [0] * len(NEGATIVE)
N_MISSING = len(POSITIVE) - len(NEGATIVE)
VALIDATION_SIZE = 0.3
INSTRUCTION = ' Use short sentences.'
N_ITERATIONS = 2
N_ROUNDS = 5
VOCABULARY = ['good', 'great', 'nice', 'bad', 'awful', 'poor', 'movie', 'film', 'plot', 'acting', 'music', 'story']
CANDIDATES = [(['good', 'great'], 0.5), (['good', 'good'], 0.0), (['good'], 0.0)]


class LLM:
    """Write numbered reviews starting with a word, and record the prompts it is asked."""

    def __init__(self, word='bad', n_returned=None):
        self.word = word
        self.n_returned = n_returned
        self.prompts = []
        self.n_reviews = 0

    def __call__(self, prompt, n_samples):
        """Record the prompt and return new reviews."""
        self.prompts.append(prompt)
        n_reviews = n_samples if self.n_returned is None else self.n_returned
        reviews = [
            f'{self.word} {VOCABULARY[(self.n_reviews + index) % len(VOCABULARY)]}' for index in range(n_reviews)
        ]
        self.n_reviews += n_reviews
        return reviews

    def __repr__(self):
        """Return a repr without an address, so the test ids match across workers."""
        return f'LLM(word={self.word!r}, n_returned={self.n_returned})'


class FixedGenerator(BaseEstimator):
    """Return the same reviews on every call and count the calls."""

    def __init__(self, reviews=('awful story',), random_state=None):
        self.reviews = reviews
        self.random_state = random_state

    def fit(self, X, y):
        """Store the number of real reviews and reset the call count."""
        self.n_reviews_ = len(X)
        self.calls_ = 0
        return self

    def sample(self, n_samples=1):
        """Return the fixed reviews, however many are asked for."""
        self.calls_ += 1
        return list(self.reviews)


class WordCounts:
    """Embed each review by the counts of the words of the vocabulary."""

    def __call__(self, texts):
        """Return the embeddings."""
        return np.array([[text.split().count(word) for word in VOCABULARY] + [1.0] for text in texts])

    def __repr__(self):
        """Return a repr without an address, so the test ids match across workers."""
        return 'WordCounts()'


class ConditionalGenerator(FixedGenerator):
    """Return reviews naming the class asked for, and record the classes and texts it was fitted on."""

    def fit(self, X, y):
        """Store the real reviews and classes."""
        self.classes_ = sorted(set(y))
        return super().fit(X, y)

    def sample(self, n_samples=1, y=None):
        """Return reviews of class `y`."""
        self.calls_ += 1
        return [f'awful {VOCABULARY[index % len(VOCABULARY)]} {y}' for index in range(n_samples)]


class RefiningGenerator(FixedGenerator):
    """Return the same reviews on every call and record the feedback it receives."""

    def fit(self, X, y):
        """Store the real reviews and reset the feedback."""
        self.texts_ = list(X)
        self.feedback_ = []
        return super().fit(X, y)

    def refine(self, feedback):
        """Record the feedback."""
        self.feedback_.append(feedback)


class SizedGenerator(RefiningGenerator):
    """Ask for one review per round, and record the number asked for."""

    def fit(self, X, y):
        """Store the real reviews and reset the sizes."""
        self.sizes_ = []
        return super().fit(X, y)

    def round_size(self, n_samples):
        """Return one review."""
        return 1

    def sample(self, n_samples=1):
        """Record the number of reviews asked for and return a new one."""
        self.sizes_.append(n_samples)
        return [f'awful {VOCABULARY[len(self.sizes_) - 1]}']


class AppendingOptimizer:
    """Append an instruction to the prompt and count the steps."""

    def __init__(self):
        self.n_steps = 0

    def step(self, prompt, feedback):
        """Return the prompt with the instruction."""
        self.n_steps += 1
        return prompt + INSTRUCTION

    def __repr__(self):
        """Return a repr without an address, so the test ids match across workers."""
        return 'AppendingOptimizer()'


class RejectAll(BaseFilter):
    """Reject every candidate."""

    def _fit(self, X, y):
        return self

    def _predict(self, X):
        return np.zeros(len(X), dtype=bool)


def test_minority_class_brought_to_strategy():
    """Test that every class reaches the majority count and the original texts come first, unchanged."""
    sampler = TextOverSampler(PromptGenerator(LLM(word='bad')), WordCounts(), filters=[], random_state=0)
    texts, labels = sampler.fit_resample(TEXTS, LABELS)
    assert Counter(labels) == {0: len(POSITIVE), 1: len(POSITIVE)}
    assert texts[: len(TEXTS)] == TEXTS
    assert list(labels[: len(TEXTS)]) == LABELS


def test_custom_generator():
    """Test that a custom generator is cloned, fitted, and its texts filtered and appended."""
    generator = FixedGenerator(reviews=[f'awful {word}' for word in ['story', 'music', 'acting', 'plot', 'film']])
    sampler = TextOverSampler(generator, WordCounts(), filters=[], random_state=0)
    texts, _ = sampler.fit_resample(TEXTS, LABELS)
    assert texts[len(TEXTS) :] == generator.reviews
    assert list(sampler.generators_) == [0]
    assert sampler.generators_[0] is not generator
    assert sampler.generators_[0].n_reviews_ == len(NEGATIVE)
    assert sampler.generators_[0].random_state is not None


def test_conditional_generator_sees_every_class():
    """Test that a conditional generator is fitted once on every class and asked for each class with `y`."""
    sampler = TextOverSampler(ConditionalGenerator(), WordCounts(), filters=[], random_state=0)
    texts, labels = sampler.fit_resample(TEXTS, LABELS)
    generator = sampler.generators_[0]
    assert generator.n_reviews_ == len(TEXTS)
    assert generator.classes_ == [0, 1]
    assert all(text.endswith(' 0') for text in texts[len(TEXTS) :])
    assert Counter(labels) == {0: len(POSITIVE), 1: len(POSITIVE)}


def test_generator_without_sample():
    """Test that a generator without `sample` is rejected, naming the missing method."""
    sampler = TextOverSampler(LogisticRegression(), WordCounts())
    with pytest.raises(InvalidParameterError, match='sample'):
        sampler.fit_resample(TEXTS, LABELS)


def test_seed_texts_come_from_target_class():
    """Test that every prompt shows only texts of the class it asks for."""
    sampler = TextOverSampler(PromptGenerator(LLM(word='bad')), WordCounts(), filters=[], random_state=0)
    sampler.fit_resample(TEXTS, LABELS)
    prompts = sampler.generators_[0].llm.prompts
    assert prompts
    assert all('"0"' in prompt and not any(text in prompt for text in POSITIVE) for prompt in prompts)


def test_copies_rejected_by_novelty():
    """Test that a real text returned verbatim is rejected and recorded with the novelty filter as the reason."""
    sampler = TextOverSampler(FixedGenerator(reviews=['bad movie']), WordCounts(), filters=[NoveltyFilter()])
    with pytest.warns(UserWarning, match='not met'):
        sampler.fit_resample(TEXTS, LABELS)
    record = {'text': 'bad movie', 'class': 0, 'round': 0, 'accepted': False, 'reason': 'NoveltyFilter'}
    assert sampler.history_[0] == record


def test_off_label_rejected_by_fidelity():
    """Test that a text the proxy classifier assigns to another class is rejected by the fidelity filter."""
    sampler = TextOverSampler(FixedGenerator(reviews=['great good nice']), WordCounts(), filters=[FidelityFilter()])
    with pytest.warns(UserWarning, match='not met'):
        sampler.fit_resample(TEXTS, LABELS)
    assert {entry['reason'] for entry in sampler.history_} == {'FidelityFilter'}


def test_default_filters_keep_off_label():
    """Test that the default filters are the novelty filter alone, so a new off-label text is kept."""
    sampler = TextOverSampler(FixedGenerator(reviews=['great good nice']), WordCounts())
    with pytest.warns(UserWarning, match='not met'):
        sampler.fit_resample(TEXTS, LABELS)
    assert [type(filter_) for filter_ in sampler.filters_[0]] == [NoveltyFilter]
    assert sampler.history_[0]['accepted']


def test_empty_filters_accept_every_candidate():
    """Test that an empty filter list accepts even verbatim copies."""
    generator = FixedGenerator(reviews=['bad movie'] * N_MISSING)
    sampler = TextOverSampler(generator, WordCounts(), filters=[], random_state=0).fit(TEXTS, LABELS)
    texts, _ = sampler.fit_resample(TEXTS, LABELS)
    assert texts[len(TEXTS) :] == ['bad movie'] * N_MISSING


def test_rounds_run_out():
    """Test that the generator is called `max_rounds` times and a warning reports the obtained counts."""
    sampler = TextOverSampler(
        FixedGenerator(reviews=['bad movie']),
        WordCounts(),
        filters=[NoveltyFilter()],
        max_rounds=3,
    )
    with pytest.warns(UserWarning, match=r'3 rounds were run\. Samples obtained per class: \{0: 0 of 5\}'):
        sampler.fit_resample(TEXTS, LABELS)
    assert sampler.generators_[0].calls_ == 3  # noqa: PLR2004


def test_generator_returns_nothing():
    """Test that rounds in which the generator writes nothing add no text and end in the warning."""
    sampler = TextOverSampler(FixedGenerator(reviews=[]), WordCounts(), filters=[], max_rounds=2)
    with pytest.warns(UserWarning, match=r'2 rounds were run\. Samples obtained per class: \{0: 0 of 5\}'):
        _, labels_resampled = sampler.fit_resample(TEXTS, LABELS)
    assert sampler.history_ == []
    assert len(labels_resampled) == len(TEXTS)


def test_generator_returns_more_than_missing():
    """Test that the candidates beyond the missing count are neither kept nor recorded."""
    reviews = [f'awful {word}' for word in VOCABULARY]
    sampler = TextOverSampler(FixedGenerator(reviews=reviews), WordCounts(), filters=[])
    _, labels_resampled = sampler.fit_resample(TEXTS, LABELS)
    assert Counter(labels_resampled) == {0: len(POSITIVE), 1: len(POSITIVE)}
    assert [record['text'] for record in sampler.history_] == reviews[:N_MISSING]


def test_budget_spent():
    """Test that the sampler stops and warns when the generator spends its LLM call budget."""
    generator = PromptGenerator(LLM(word='bad', n_returned=1), max_calls=2)
    sampler = TextOverSampler(generator, WordCounts(), filters=[], random_state=0)
    with pytest.warns(UserWarning, match=r'the LLM call budget was spent\. Samples obtained per class: \{0: 2 of 5\}'):
        sampler.fit_resample(TEXTS, LABELS)
    assert len(sampler.generators_[0].llm.prompts) == sampler.generators_[0].n_calls_ == 2  # noqa: PLR2004


def test_budget_per_class():
    """Test that each class has its own LLM call budget, so a spent class does not stop the others."""
    generator = PromptGenerator(LLM(word='bad', n_returned=1), max_calls=1)
    sampler = TextOverSampler(generator, WordCounts(), filters=[], random_state=0)
    labels = LABELS + [2] * len(NEUTRAL)
    with pytest.warns(UserWarning, match=r'budget was spent\. Samples obtained per class: \{0: 1 of 5, 2: 1 of 6\}'):
        sampler.fit_resample(TEXTS + NEUTRAL, labels)
    assert [generator.n_calls_ for generator in sampler.generators_.values()] == [1, 1]


def test_reproducible_with_random_state():
    """Test that the same random state gives the same texts."""
    outputs = [
        TextOverSampler(PromptGenerator(LLM(word='bad')), WordCounts(), filters=[], random_state=1).fit_resample(
            TEXTS,
            LABELS,
        )[0]
        for _ in range(2)
    ]
    assert outputs[0] == outputs[1]


def test_validation_texts_never_reach_the_model():
    """Test that no prompt shows a held-out real text."""
    generator = PromptGenerator(LLM(word='bad'), n_seed_examples=10)
    sampler = TextOverSampler(generator, WordCounts(), filters=[], validation_size=VALIDATION_SIZE, random_state=0)
    sampler.fit_resample(TEXTS, LABELS)
    held_out = [TEXTS[index] for index in sampler.validation_indices_[0]]
    prompts = sampler.generators_[0].llm.prompts
    assert held_out
    assert prompts
    assert not any(f'- {text}' in prompt for text in held_out for prompt in prompts)
    assert sampler.generators_[0].texts_.size == len(NEGATIVE) - len(held_out)


@pytest.mark.parametrize(('reviews', 'diversity'), CANDIDATES)
def test_feedback_diversity(reviews, diversity):
    """Test that the diversity is one minus the mean cosine similarity, and zero for fewer than two texts."""
    sampler = TextOverSampler(
        RefiningGenerator(reviews=reviews),
        WordCounts(),
        filters=[],
        max_rounds=1,
        validation_size=VALIDATION_SIZE,
        random_state=0,
    )
    with pytest.warns(UserWarning, match='not met'):
        sampler.fit_resample(TEXTS, LABELS)
    [feedback] = sampler.feedback_[0]
    assert feedback['diversity'] == pytest.approx(diversity)


def test_feedback_reaches_the_generator():
    """Test that the feedback holds the class, the round, the recall, the missed texts, and the rejected texts."""
    sampler = TextOverSampler(
        RefiningGenerator(reviews=['bad movie', 'awful story']),
        WordCounts(),
        filters=[NoveltyFilter()],
        max_rounds=2,
        validation_size=VALIDATION_SIZE,
        random_state=0,
    )
    with pytest.warns(UserWarning, match='not met'):
        sampler.fit_resample(TEXTS, LABELS)
    first, second = sampler.generators_[0].feedback_
    held_out = [TEXTS[index] for index in sampler.validation_indices_[0]]
    assert sampler.feedback_[0] == [first, second]
    assert (first['class'], first['round'], second['round']) == (0, 0, 1)
    assert set(first['misclassified']) <= set(held_out)
    assert first['recall'] == pytest.approx(1 - len(first['misclassified']) / len(held_out))
    assert first['rejected'] == [('bad movie', 'NoveltyFilter')]
    assert (first['n_candidates'], first['n_accepted']) == (2, 1)


def test_round_size_of_a_custom_generator():
    """Test that a refining generator with `round_size` sets how many texts each round asks for."""
    sampler = TextOverSampler(
        SizedGenerator(),
        WordCounts(),
        filters=[],
        max_rounds=N_MISSING,
        validation_size=VALIDATION_SIZE,
        random_state=0,
    )
    sampler.fit_resample(TEXTS, LABELS)
    assert sampler.generators_[0].sizes_ == [1] * N_MISSING


def test_no_private_attribute_left():
    """Test that `fit_resample` leaves no working data on the sampler."""
    sampler = TextOverSampler(PromptGenerator(LLM()), WordCounts(), filters=[], random_state=0)
    sampler.fit_resample(TEXTS, LABELS)
    assert not [name for name in vars(sampler) if name.startswith('_')]


def test_classes_grouped_in_the_output():
    """Test that the new texts come class by class."""
    sampler = TextOverSampler(PromptGenerator(LLM(n_returned=1)), WordCounts(), filters=[], random_state=0)
    _, labels = sampler.fit_resample(TEXTS + NEUTRAL, LABELS + [2] * len(NEUTRAL))
    assert list(labels[len(TEXTS + NEUTRAL) :]) == [0] * N_MISSING + [2] * (len(POSITIVE) - len(NEUTRAL))


def test_generators_without_refine_get_no_feedback():
    """Test that a generator without `refine` runs with a validation split and gets no feedback."""
    generator = FixedGenerator(reviews=[f'awful {word}' for word in ['story', 'music', 'acting', 'plot', 'film']])
    sampler = TextOverSampler(generator, WordCounts(), filters=[], validation_size=VALIDATION_SIZE, random_state=0)
    _, labels = sampler.fit_resample(TEXTS, LABELS)
    assert Counter(labels) == {0: len(POSITIVE), 1: len(POSITIVE)}
    assert sampler.feedback_ == {}


def test_no_feedback_without_validation():
    """Test that a refining generator gets no feedback without a validation split."""
    sampler = TextOverSampler(RefiningGenerator(reviews=['bad movie']), WordCounts(), max_rounds=1, random_state=0)
    with pytest.warns(UserWarning, match='not met'):
        sampler.fit_resample(TEXTS, LABELS)
    assert sampler.generators_[0].feedback_ == []
    assert sampler.validation_indices_ == {}


def test_optimization_stops_after_its_steps():
    """Test that the optimizer runs `n_iterations` steps per class and the prompt stays fixed afterwards."""
    generator = PromptGenerator(LLM(word='bad'), prompt_optimizer=AppendingOptimizer(), n_iterations=N_ITERATIONS)
    sampler = TextOverSampler(
        generator,
        WordCounts(),
        filters=[RejectAll()],
        max_rounds=N_ROUNDS,
        validation_size=VALIDATION_SIZE,
        random_state=0,
    )
    with pytest.warns(UserWarning, match=f'{N_ROUNDS} rounds were run'):
        sampler.fit_resample(TEXTS, LABELS)
    fitted = sampler.generators_[0]
    assert fitted.prompt_optimizer_.n_steps == N_ITERATIONS
    assert len(fitted.history_) == N_ROUNDS
    assert len(sampler.feedback_[0]) == N_ROUNDS


def test_generation_goes_on_after_optimizer_budget():
    """Test that an optimizer with its calls spent leaves the best prompt to write the remaining texts."""
    optimizer = TextualGradientOptimizer(lambda prompt, n_samples: ['critique'], max_calls=1)
    generator = PromptGenerator(LLM(word='bad'), batch_size=1, prompt_optimizer=optimizer, n_iterations=N_ITERATIONS)
    sampler = TextOverSampler(generator, WordCounts(), filters=[], validation_size=VALIDATION_SIZE, random_state=0)
    _, labels = sampler.fit_resample(TEXTS, LABELS)
    fitted = sampler.generators_[0]
    assert Counter(labels)[0] == Counter(labels)[1]
    assert fitted.prompt_optimizer_.n_calls_ == 1
    assert {record['prompt'] for record in fitted.history_} == {fitted.prompt_}


def test_optimized_prompt_writes_the_next_round():
    """Test that the prompt returned by the optimizer writes the next round."""
    generator = PromptGenerator(LLM(word='bad'), prompt_optimizer=AppendingOptimizer(), n_iterations=1)
    sampler = TextOverSampler(
        generator,
        WordCounts(),
        filters=[RejectAll()],
        max_rounds=2,
        validation_size=VALIDATION_SIZE,
        random_state=0,
    )
    with pytest.warns(UserWarning, match='2 rounds were run'):
        sampler.fit_resample(TEXTS, LABELS)
    prompts = sampler.generators_[0].llm.prompts
    assert not prompts[0].endswith(INSTRUCTION)
    assert prompts[-1].endswith(INSTRUCTION)


def test_one_batch_per_round_while_optimizing():
    """Test that each round writes one batch while optimization steps remain, and the rest afterwards."""
    generator = PromptGenerator(LLM(word='bad'), batch_size=1, prompt_optimizer=AppendingOptimizer(), n_iterations=2)
    sampler = TextOverSampler(generator, WordCounts(), filters=[], validation_size=VALIDATION_SIZE, random_state=0)
    _, labels = sampler.fit_resample(TEXTS, LABELS)
    assert Counter(labels) == {0: len(POSITIVE), 1: len(POSITIVE)}
    rounds = Counter(entry['round'] for entry in sampler.history_)
    assert [rounds[round_] for round_ in range(N_ITERATIONS)] == [1] * N_ITERATIONS
    assert rounds[N_ITERATIONS] == N_MISSING - N_ITERATIONS


def test_wrong_embedder_output():
    """Test that an embedder that does not return one row per text raises a named error."""

    def embedder(texts):
        return np.ones(len(texts))

    sampler = TextOverSampler(FixedGenerator(), embedder, filters=[])
    with pytest.raises(InvalidOutputError, match=r'shape \(n_texts, n_features\)'):
        sampler.fit_resample(TEXTS, LABELS)


def test_wrong_generator_output():
    """Test that a generator returning anything but a list of strings raises a named error."""
    sampler = TextOverSampler(FixedGenerator(reviews=[1, 2]), WordCounts(), filters=[])
    with pytest.raises(InvalidOutputError, match='must return a list of strings'):
        sampler.fit_resample(TEXTS, LABELS)


def test_rejects_feature_matrix():
    """Test that a feature matrix is rejected with a message asking for texts."""
    sampler = TextOverSampler(FixedGenerator(), WordCounts())
    with pytest.raises(ValueError, match='one-dimensional sequence of strings'):
        sampler.fit_resample(np.zeros((len(LABELS), 2)), LABELS)


def test_pipeline_cross_validation():
    """Test the sampler inside an imbalanced-learn pipeline with a text vectorizer under cross-validation."""
    pipeline = Pipeline(
        [
            ('sampler', TextOverSampler(PromptGenerator(LLM(word='bad')), WordCounts(), filters=[], random_state=0)),
            ('vectorizer', CountVectorizer()),
            ('classifier', LogisticRegression()),
        ],
    )
    scores = cross_val_score(pipeline, np.array(TEXTS, dtype=object), np.array(LABELS), cv=2)
    assert scores.shape == (2,)


def test_cached_rerun(tmp_path):
    """Test that a second run with the same data, random state, and filled cache calls no LLM and returns the same."""
    samplers = [
        TextOverSampler(PromptGenerator(LLM(word), memory=str(tmp_path)), WordCounts(), filters=[], random_state=0)
        for word in ('bad', 'poor')
    ]
    outputs = [sampler.fit_resample(TEXTS, LABELS)[0] for sampler in samplers]
    assert outputs[0] == outputs[1]
    assert samplers[0].generators_[0].llm.prompts
    assert not samplers[1].generators_[0].llm.prompts
    assert samplers[1].generators_[0].n_calls_ == 0


@parametrize_with_checks(
    [TextOverSampler(PromptGenerator(LLM()), WordCounts(), random_state=0)],
    expected_failed_checks=lambda _: EXPECTED_FAILED_CHECKS,
)
def test_sklearn_checks(estimator, check):
    """Test that the estimator passes the checks of scikit-learn."""
    check(estimator)


@parametrize_with_imblearn_checks(
    [TextOverSampler(PromptGenerator(LLM()), WordCounts(), random_state=0)],
    expected_failed_checks=lambda _: EXPECTED_FAILED_CHECKS,
)
def test_imblearn_checks(estimator, check):
    """Test that the sampler passes the checks of imbalanced-learn."""
    check(estimator)
