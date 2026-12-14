"""Test the template check and the feedback of text generation, through the sampler and the prompt generator."""

import numpy as np
import pytest

from imblearn_extra.classification.text.generation import BaseFilter, NoveltyFilter, PromptGenerator, TextOverSampler

POSITIVE = ['good movie', 'great film', 'nice plot', 'good acting', 'great music', 'nice story', 'good plot']
NEGATIVE = ['bad movie', 'awful film', 'poor plot', 'bad acting']
TEXTS = POSITIVE + NEGATIVE
LABELS = [1] * len(POSITIVE) + [0] * len(NEGATIVE)
VALIDATION_SIZE = 0.3
VOCABULARY = ['good', 'great', 'nice', 'bad', 'awful', 'poor', 'movie', 'film', 'plot', 'acting', 'music', 'story']
NEW_WORDS = ['x', 'y']
DEFAULT_LIKE_TEMPLATE = 'Write {n_samples} texts of {label}, like {examples}'
TEMPLATES = [
    (DEFAULT_LIKE_TEMPLATE, True),
    ('Write texts of {label}, like {examples}', False),
    ('Write {n_samples} texts of {label}, like {examples} by {author}', False),
    ('Write {n_samples texts', False),
]
N_ITERATIONS = 2
OPTIMIZED_TEMPLATE = 'Rewritten {n_samples} texts of {label}, like {examples}'
CANDIDATES = [(['x', 'y'], 1.0), (['x', 'x x'], 0.0), (['x'], 0.0)]


class WordCounts:
    """Embed each text by the counts of the words of the vocabulary and of the new words."""

    def __call__(self, texts):
        """Return the embeddings."""
        return np.array([[text.split().count(word) for word in VOCABULARY + NEW_WORDS] for text in texts], dtype=float)

    def __repr__(self):
        """Return a repr without an address, so the test ids match across workers."""
        return 'WordCounts()'


class NumberedLLM:
    """Write numbered reviews, and record the prompts it is asked."""

    def __init__(self):
        self.prompts = []

    def __call__(self, prompt, n_samples):
        """Record the prompt and return new reviews."""
        self.prompts.append(prompt)
        return [f'bad review {len(self.prompts)}.{index}' for index in range(n_samples)]

    def __repr__(self):
        """Return a repr without an address, so the test ids match across workers."""
        return 'NumberedLLM()'


class OnceLLM:
    """Return the given texts on the first call and nothing afterwards."""

    def __init__(self, texts=()):
        self.texts = list(texts)
        self.n_calls = 0

    def __call__(self, prompt, n_samples):
        """Return the texts once."""
        self.n_calls += 1
        return list(self.texts) if self.n_calls == 1 else []

    def __repr__(self):
        """Return a repr without an address, so the test ids match across workers."""
        return f'OnceLLM(texts={self.texts!r})'


class FixedOptimizer:
    """Return the given template on every step, and record the feedback."""

    def __init__(self, template=DEFAULT_LIKE_TEMPLATE):
        self.template = template
        self.feedback = []

    def step(self, prompt, feedback):
        """Record the feedback and return the template."""
        self.feedback.append(feedback)
        return self.template

    def __repr__(self):
        """Return a repr without an address, so the test ids match across workers."""
        return f'FixedOptimizer(template={self.template!r})'


class RejectAll(BaseFilter):
    """Reject every candidate."""

    def _fit(self, X, y):
        return self

    def _predict(self, X):
        return np.zeros(len(X), dtype=bool)


def resample(generator, filters, max_rounds):
    """Run the sampler with a validation split on rounds that cannot meet the strategy, and return it."""
    sampler = TextOverSampler(
        generator,
        WordCounts(),
        filters=filters,
        max_rounds=max_rounds,
        validation_size=VALIDATION_SIZE,
        random_state=0,
    )
    with pytest.warns(UserWarning, match='not met'):
        sampler.fit_resample(TEXTS, LABELS)
    return sampler


@pytest.mark.parametrize(('template', 'valid'), TEMPLATES)
def test_check_template(template, valid):
    """Test that an optimized text template is used only with exactly its three fields, and recorded otherwise."""
    generator = PromptGenerator(NumberedLLM(), prompt_optimizer=FixedOptimizer(template), n_iterations=1)
    history = resample(generator, [RejectAll()], max_rounds=2).generators_[0].history_
    assert (history[1] == {'prompt': template, 'score': None}) is not valid
    assert any(entry['prompt'] == template and entry['score'] is not None for entry in history) is valid


@pytest.mark.parametrize(('texts', 'value'), CANDIDATES)
def test_diversity(texts, value):
    """Test that the diversity is one minus the mean cosine similarity, and zero for fewer than two texts."""
    [feedback] = resample(PromptGenerator(OnceLLM(texts)), [], max_rounds=1).feedback_[0]
    assert feedback['diversity'] == pytest.approx(value)


def test_round_feedback():
    """Test that the feedback holds the class, the round, the recall, the missed texts, and the rejected texts."""
    sampler = resample(PromptGenerator(OnceLLM(['bad movie', 'x'])), [NoveltyFilter()], max_rounds=2)
    first, second = sampler.feedback_[0]
    held_out = [TEXTS[index] for index in sampler.validation_indices_[0]]
    assert (first['class'], first['round'], second['round']) == (0, 0, 1)
    assert set(first['misclassified']) <= set(held_out)
    assert first['recall'] == pytest.approx(1 - len(first['misclassified']) / len(held_out))
    assert first['rejected'] == [('bad movie', 'NoveltyFilter')]
    assert (first['n_candidates'], first['n_accepted']) == (2, 1)
    assert (second['n_candidates'], second['n_accepted']) == (0, 0)


def test_steps_bounded_by_n_iterations():
    """Test that the optimizer steps once per round with feedback, at most `n_iterations` times."""
    generator = PromptGenerator(
        NumberedLLM(),
        prompt_optimizer=FixedOptimizer(OPTIMIZED_TEMPLATE),
        n_iterations=N_ITERATIONS,
    )
    fitted = resample(generator, [RejectAll()], max_rounds=4).generators_[0]
    assert len(fitted.prompt_optimizer.feedback) == N_ITERATIONS


def test_best_prompt_writes_later_rounds():
    """Test that every round after the steps is written by the best-scoring prompt so far."""
    generator = PromptGenerator(NumberedLLM(), prompt_optimizer=FixedOptimizer(OPTIMIZED_TEMPLATE), n_iterations=1)
    fitted = resample(generator, [RejectAll()], max_rounds=4).generators_[0]
    scored = [entry for entry in fitted.history_ if entry['score'] is not None]
    assert fitted.prompt_ == max(scored, key=lambda entry: entry['score'])['prompt']
    assert fitted.llm.prompts[-1].startswith(fitted.prompt_.split('{n_samples}')[0])


def test_scores_without_optimizer():
    """Test that a generator without an optimizer scores every round by its recall and keeps its template."""
    fitted = resample(PromptGenerator(NumberedLLM()), [RejectAll()], max_rounds=3).generators_[0]
    assert {entry['prompt'] for entry in fitted.history_} == {fitted.prompt_}
    assert all(0 <= entry['score'] <= 1 for entry in fitted.history_)
    assert fitted.prompt_ == fitted.history_[0]['prompt']
