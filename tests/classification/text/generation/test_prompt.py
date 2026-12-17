"""Test the prompt generator."""

import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils._param_validation import InvalidParameterError
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra import CallBudgetExhaustedError, InvalidTemplateError
from imblearn_extra.classification.text.generation import DEFAULT_TEMPLATE, PromptGenerator

POSITIVE = ['good movie', 'great film', 'nice plot']
NEGATIVE = ['bad movie', 'awful film']
POSITIVE_LABELS = [1] * len(POSITIVE)
NEGATIVE_LABELS = [0] * len(NEGATIVE)
TEMPLATE = 'Class {label}, {n_samples} texts like:\n{examples}'
OPTIMIZED_TEMPLATES = ['First {label}, {n_samples}:\n{examples}', 'Second {label}, {n_samples}:\n{examples}']
INVALID_TEMPLATES = [
    'Write texts of {label}, like {examples}',
    'Write {n_samples} texts of {label}, like {examples} by {author}',
    'Write {n_samples texts',
]
N_SAMPLES, BATCH_SIZE = 5, 2


class LLM:
    """Write numbered reviews and record the prompts it is asked."""

    def __init__(self, n_returned=None):
        self.n_returned = n_returned
        self.prompts = []

    def __call__(self, prompt, n_samples):
        """Record the prompt and return new reviews."""
        self.prompts.append(prompt)
        n_reviews = n_samples if self.n_returned is None else self.n_returned
        return [f'review {len(self.prompts)}.{index}' for index in range(n_reviews)]

    def __repr__(self):
        """Return a repr without an address, so the test ids match across workers."""
        return f'LLM(n_returned={self.n_returned})'


class SequenceOptimizer:
    """Return the given templates in turn and count the steps."""

    def __init__(self, templates=tuple(OPTIMIZED_TEMPLATES)):
        self.templates = templates
        self.prompts = []

    def step(self, prompt, feedback):
        """Record the prompt and return the next template."""
        self.prompts.append(prompt)
        return self.templates[(len(self.prompts) - 1) % len(self.templates)]

    def __repr__(self):
        """Return a repr without an address, so the test ids match across workers."""
        return 'SequenceOptimizer()'


def test_default_template():
    """Test that the default prompt names the class, the number of texts, and the seed examples."""
    llm = LLM()
    PromptGenerator(llm, n_seed_examples=2, random_state=0).fit(NEGATIVE, NEGATIVE_LABELS).sample(3)
    assert llm.prompts[0].startswith(DEFAULT_TEMPLATE.split('{n_samples}')[0] + '3')
    assert {'- bad movie', '- awful film'} <= set(llm.prompts[0].splitlines())


def test_custom_template():
    """Test that a custom template is filled with the class, the number of texts, and the examples."""
    llm = LLM()
    PromptGenerator(llm, template=TEMPLATE, n_seed_examples=1, random_state=0).fit(NEGATIVE, NEGATIVE_LABELS).sample(2)
    assert llm.prompts[0].startswith('Class 0, 2 texts like:\n- ')


def test_seed_examples_bounded_by_class_size():
    """Test that a class smaller than `n_seed_examples` shows all its texts."""
    llm = LLM()
    PromptGenerator(llm, n_seed_examples=10, random_state=0).fit(NEGATIVE, NEGATIVE_LABELS).sample()
    assert sum(line.startswith('- ') for line in llm.prompts[0].splitlines()) == len(NEGATIVE)


def test_several_classes_named():
    """Test that a generator fitted on texts of several classes names them all and draws examples from all."""
    llm = LLM()
    generator = PromptGenerator(llm, template=TEMPLATE, n_seed_examples=10, random_state=0)
    generator.fit(POSITIVE + NEGATIVE, POSITIVE_LABELS + NEGATIVE_LABELS).sample()
    assert llm.prompts[0].startswith('Class 0, 1, 1 texts like:\n- ')
    assert sum(line.startswith('- ') for line in llm.prompts[0].splitlines()) == len(POSITIVE + NEGATIVE)


def test_batches():
    """Test that texts are asked for in batches of at most `batch_size`."""
    llm = LLM()
    generator = PromptGenerator(llm, batch_size=2, random_state=0).fit(POSITIVE, POSITIVE_LABELS)
    assert len(generator.sample(5)) == 5  # noqa: PLR2004
    assert generator.n_calls_ == 3  # noqa: PLR2004


def test_stops_when_llm_returns_nothing():
    """Test that generation stops instead of looping when the LLM returns no text."""
    generator = PromptGenerator(LLM(n_returned=0), random_state=0).fit(POSITIVE, POSITIVE_LABELS)
    assert generator.sample(3) == []


def test_budget_returns_written_texts_first():
    """Test that texts written before the budget runs out are returned, and the next call raises."""
    generator = PromptGenerator(LLM(n_returned=1), max_calls=2, random_state=0).fit(POSITIVE, POSITIVE_LABELS)
    assert len(generator.sample(5)) == 2  # noqa: PLR2004
    with pytest.raises(CallBudgetExhaustedError):
        generator.sample(1)


def test_sample_before_fit():
    """Test that sampling before fitting raises."""
    with pytest.raises(NotFittedError):
        PromptGenerator(LLM()).sample()


def test_refine_before_fit():
    """Test that refining an unfitted generator raises."""
    with pytest.raises(NotFittedError):
        PromptGenerator(LLM()).refine({'recall': 0.5})


@pytest.mark.parametrize('template', INVALID_TEMPLATES)
def test_invalid_template(template):
    """Test that a template without exactly the three fields fails at fit, before any LLM call."""
    llm = LLM()
    with pytest.raises(InvalidTemplateError, match='exactly the fields'):
        PromptGenerator(llm, template=template).fit(NEGATIVE, NEGATIVE_LABELS)
    assert not llm.prompts


@pytest.mark.parametrize('template', INVALID_TEMPLATES)
def test_invalid_optimized_template_discarded(template):
    """Test that a template of the optimizer without exactly the three fields is recorded and not used."""
    generator = PromptGenerator(LLM(), prompt_optimizer=SequenceOptimizer([template]), n_iterations=1)
    generator.fit(NEGATIVE, NEGATIVE_LABELS).refine({'recall': 0.5}).refine({'recall': 0.5})
    assert [entry['prompt'] for entry in generator.history_] == [DEFAULT_TEMPLATE, template, DEFAULT_TEMPLATE]
    assert generator.history_[1]['score'] is None


def test_round_size():
    """Test that a round has one batch while optimization steps remain, and every missing text afterwards."""
    generator = PromptGenerator(LLM(), batch_size=BATCH_SIZE, prompt_optimizer=SequenceOptimizer(), n_iterations=1)
    generator.fit(NEGATIVE, NEGATIVE_LABELS)
    assert generator.round_size(N_SAMPLES) == BATCH_SIZE
    assert generator.refine({'recall': 0.5}).round_size(N_SAMPLES) == N_SAMPLES


def test_optimizer_without_step():
    """Test that an optimizer without `step` raises an error naming the method."""
    with pytest.raises(InvalidParameterError, match='step'):
        PromptGenerator(LLM(), prompt_optimizer=object()).fit(NEGATIVE, NEGATIVE_LABELS)


@parametrize_with_checks([PromptGenerator(LLM(), random_state=0)])
def test_sklearn_checks(estimator, check):
    """Test that the estimator passes the checks of scikit-learn."""
    check(estimator)
