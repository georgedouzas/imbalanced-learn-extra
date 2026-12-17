"""Test the calls to an LLM, the check of its prompt templates, and the mixin that keeps the best of its prompts."""

import pytest
from joblib import Memory
from sklearn.utils._param_validation import InvalidParameterError

from imblearn_extra import CallBudgetExhaustedError, InvalidOutputError, InvalidTemplateError
from imblearn_extra.classification.generative.llm import (
    TextualGradientOptimizer,
    ask_llm,
    check_strings,
    check_template,
    template_fields,
)
from imblearn_extra.classification.generative.text import PromptGenerator

TEXTS = ['bad movie', 'awful film']
LABELS = [0, 0]
TEMPLATE = 'Write {n_samples} texts of {label}, like {examples}'
BETTER = 'Write {n_samples} better texts of {label}, like {examples}'
UNUSED = 'Write {n_samples} unused texts of {label}, like {examples}'
MALFORMED = 'Write texts of {label}'
FEEDBACK = {'recall': 0.25, 'misclassified': [], 'rejected': [], 'n_candidates': 10, 'n_accepted': 8, 'diversity': 0.4}
PROMPT = 'Write two reviews of a bad movie.'
REVIEWS = ['a dull plot', 'a weak cast']
WRONG_VALUES = ['a dull plot', [1, 2], ('a dull plot', 'a weak cast'), None]
NO_CACHE = Memory(location=None, verbose=0)
TEMPLATE_FIELDS = [
    ('{examples}', ['examples']),
    ('Write {n_samples} texts of {label}:\n{examples}', ['n_samples', 'label', 'examples']),
    ('{label} and {label}', ['label']),
    ('a {broken', []),
    ('none', []),
]
FIELDS = {'label': 0, 'examples': 'a review'}
VALID_TEMPLATES = ['{label}: {examples}', '{examples} of {label} and {label}']
INVALID_TEMPLATES = ['{label}', '{label} {examples} {author}', '{label} {examples} {}', '{label} {examples', '']


class LLM:
    """Return fixed reviews and record the prompts it is asked."""

    def __init__(self, reviews=REVIEWS):
        self.reviews = reviews
        self.prompts = []

    def __call__(self, prompt, n_samples):
        """Record the prompt and return the reviews."""
        self.prompts.append(prompt)
        return self.reviews[:n_samples] if isinstance(self.reviews, list) else self.reviews


class SequenceOptimizer:
    """Return the given prompts in turn and record the prompts it rewrites."""

    def __init__(self, prompts):
        self.prompts = list(prompts)
        self.rewritten = []

    def step(self, prompt, feedback):
        """Record the prompt it rewrites and return the next prompt."""
        self.rewritten.append(prompt)
        return self.prompts.pop(0)


def refine(generator, recalls):
    """Fit the generator and send it one feedback per recall."""
    generator.fit(TEXTS, LABELS)
    for recall in recalls:
        generator.refine({**FEEDBACK, 'recall': recall})
    return generator


def test_check_strings_returns_list_of_strings():
    """Test that a list of strings is returned unchanged."""
    assert check_strings(LLM(), REVIEWS) is REVIEWS


@pytest.mark.parametrize('values', WRONG_VALUES)
def test_check_strings_rejects_other_values(values):
    """Test that anything but a list of strings raises a named error naming the producer."""
    with pytest.raises(InvalidOutputError, match=r'LLM object .* must return a list of strings'):
        check_strings(LLM(), values)


@pytest.mark.parametrize('reviews', WRONG_VALUES)
def test_ask_llm_wrong_return_type(reviews):
    """Test that an LLM returning anything but a list of strings raises a named error naming it."""
    with pytest.raises(InvalidOutputError, match='must return a list of strings'):
        ask_llm(LLM(reviews), PROMPT, 2, 0, NO_CACHE, 0, None)


def test_ask_llm_counts_call():
    """Test that an uncached call returns the responses and counts one call."""
    assert ask_llm(LLM(), PROMPT, 2, 0, NO_CACHE, 0, None) == (REVIEWS, 1)


def test_ask_llm_budget_exhausted():
    """Test that no call happens once the budget is spent."""
    llm = LLM()
    with pytest.raises(CallBudgetExhaustedError, match='budget of 2 LLM calls'):
        ask_llm(llm, PROMPT, 2, 0, NO_CACHE, 2, 2)
    assert not llm.prompts


def test_ask_llm_cached_rerun(tmp_path):
    """Test that a cached request reads back the same responses without calling the LLM or counting a call."""
    memory = Memory(location=tmp_path, verbose=0)
    first_llm, second_llm = LLM(), LLM(['an other review', 'and another'])
    first = ask_llm(first_llm, PROMPT, 2, 0, memory, 0, 1)
    second = ask_llm(second_llm, PROMPT, 2, 0, memory, 1, 1)
    assert first == (REVIEWS, 1)
    assert second == (REVIEWS, 1)
    assert not second_llm.prompts


def test_ask_llm_request_number_keys_the_cache(tmp_path):
    """Test that the same prompt in a later request is not read back from the first request."""
    memory = Memory(location=tmp_path, verbose=0)
    ask_llm(LLM(), PROMPT, 2, 0, memory, 0, None)
    llm = LLM(['an other review', 'and another'])
    assert ask_llm(llm, PROMPT, 2, 1, memory, 1, None) == (['an other review', 'and another'], 2)


@pytest.mark.parametrize(('template', 'fields'), TEMPLATE_FIELDS)
def test_template_fields(template, fields):
    """Test that the fields of a template are found once each in order, and none for a template that does not parse."""
    assert template_fields(template) == fields


@pytest.mark.parametrize('template', VALID_TEMPLATES)
def test_check_template_accepts_exact_fields(template):
    """Test that a template with exactly the fields passes, however often each appears."""
    check_template(template, FIELDS)


@pytest.mark.parametrize('template', INVALID_TEMPLATES)
def test_check_template_rejects_other_fields(template):
    """Test that a template that lacks a field, has another, or does not parse raises a named error."""
    with pytest.raises(InvalidTemplateError, match=r'exactly the fields `\{label\}`, `\{examples\}`'):
        check_template(template, FIELDS)


def test_mixin_rejects_optimizer_without_step():
    """Test that an optimizer without `step` is rejected when the prompts start."""
    with pytest.raises(InvalidParameterError, match='step'):
        PromptGenerator(LLM(), prompt_optimizer=object()).fit(TEXTS, LABELS)


def test_mixin_keeps_best_and_discards_malformed():
    """Test that the base keeps the best prompt, records a malformed one with no score, and stops after its steps."""
    optimizer = SequenceOptimizer([BETTER, MALFORMED, UNUSED])
    generator = PromptGenerator(LLM(), template=TEMPLATE, prompt_optimizer=optimizer, n_iterations=2)
    generator = refine(generator, [0.2, 0.6, 0.4, 0.1])
    assert [entry['prompt'] for entry in generator.history_] == [TEMPLATE, BETTER, MALFORMED, BETTER, BETTER]
    assert generator.history_[2]['score'] is None
    assert generator.prompt_ == BETTER
    assert generator.prompt_optimizer_.prompts == [UNUSED]
    assert generator.prompt_optimizer_.rewritten == [TEMPLATE, BETTER]
    assert optimizer.rewritten == []


def test_mixin_best_prompt_writes_later_rounds():
    """Test that the texts after the steps are written by the best-scoring prompt."""
    llm = LLM()
    optimizer = SequenceOptimizer([BETTER])
    refine(PromptGenerator(llm, template=TEMPLATE, prompt_optimizer=optimizer, n_iterations=1), [0.2, 0.6]).sample(1)
    assert llm.prompts[-1].startswith('Write 1 better texts of 0')


def test_mixin_without_optimizer():
    """Test that without an optimizer the base only scores the prompt."""
    generator = refine(PromptGenerator(LLM(), template=TEMPLATE, n_iterations=3), [0.5, 0.7])
    assert [entry['score'] for entry in generator.history_] == [0.5, 0.7]
    assert generator.prompt_ == TEMPLATE


def test_mixin_refit_starts_a_new_optimizer():
    """Test that two fits record the same number of critiques and leave the optimizer passed untouched."""
    optimizer = TextualGradientOptimizer(LLM())
    generator = PromptGenerator(LLM(), template=TEMPLATE, prompt_optimizer=optimizer, n_iterations=2)
    n_critiques = [len(refine(generator, [0.2, 0.6, 0.4]).prompt_optimizer_.critiques_) for _ in range(2)]
    assert n_critiques == [2, 2]
    assert not hasattr(optimizer, 'critiques_')
