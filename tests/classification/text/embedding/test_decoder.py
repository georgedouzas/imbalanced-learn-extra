"""Test the interpolation prompt decoder."""

import pytest
from joblib import Memory
from sklearn.base import clone

from imblearn_extra.classification.text.embedding import InterpolationPromptDecoder
from imblearn_extra.errors import CallBudgetExhaustedError, InvalidTemplateError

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
