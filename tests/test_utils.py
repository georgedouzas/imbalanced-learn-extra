"""Test the helpers shared across the package, including the call to a caller-supplied LLM within a budget."""

import numpy as np
import pytest
from imblearn.over_sampling import SMOTE
from joblib import Memory
from sklearn.neighbors import KNeighborsClassifier

from imblearn_extra import CallBudgetExhaustedError, InvalidOutputError
from imblearn_extra.utils import ask_llm, check_strings, seed_unseeded, template_fields

PROMPT = 'Write two reviews of a bad movie.'
REVIEWS = ['a dull plot', 'a weak cast']
WRONG_VALUES = ['a dull plot', [1, 2], ('a dull plot', 'a weak cast'), None]
NO_CACHE = Memory(location=None, verbose=0)
TEMPLATES = [
    ('{examples}', ['examples']),
    ('Write {n_samples} texts of {label}:\n{examples}', ['n_samples', 'label', 'examples']),
    ('{label} and {label}', ['label']),
    ('a {broken', []),
    ('none', []),
]


class LLM:
    """Return fixed reviews and record the prompts it is asked."""

    def __init__(self, reviews=REVIEWS):
        self.reviews = reviews
        self.prompts = []

    def __call__(self, prompt, n_samples):
        """Record the prompt and return the reviews."""
        self.prompts.append(prompt)
        return self.reviews[:n_samples] if isinstance(self.reviews, list) else self.reviews


def test_check_strings_returns_list_of_strings():
    """Test that a list of strings is returned unchanged."""
    assert check_strings(LLM(), REVIEWS) is REVIEWS


@pytest.mark.parametrize('values', WRONG_VALUES)
def test_check_strings_rejects_other_values(values):
    """Test that anything but a list of strings raises a named error naming the producer."""
    with pytest.raises(InvalidOutputError, match=r'LLM object .* must return a list of strings'):
        check_strings(LLM(), values)


def test_seed_unseeded_sets_missing_seed():
    """Test that an estimator without a seed gets one drawn from the random state."""
    estimator = seed_unseeded(SMOTE(), np.random.RandomState(0))
    assert isinstance(estimator.random_state, int)


def test_seed_unseeded_keeps_seed():
    """Test that an estimator with a seed, or without a `random_state` parameter, is left unchanged."""
    assert seed_unseeded(SMOTE(random_state=3), np.random.RandomState(0)).random_state == 3  # noqa: PLR2004
    assert 'random_state' not in seed_unseeded(KNeighborsClassifier(), np.random.RandomState(0)).get_params()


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


@pytest.mark.parametrize(('template', 'fields'), TEMPLATES)
def test_template_fields(template, fields):
    """Test that the fields of a template are found once each in order, and none for a template that does not parse."""
    assert template_fields(template) == fields
