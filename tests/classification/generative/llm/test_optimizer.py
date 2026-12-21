"""Test the textual gradient optimizer."""

import pytest
from sklearn.base import clone

from imblearn_extra.classification.generative.llm import TextualGradientOptimizer
from imblearn_extra.errors import CallBudgetExhaustedError

PROMPT = 'Write {n_samples} texts of {label}:\n{examples}'
CRITIQUE = 'Ask for texts that mention symptoms.'
NEW_PROMPT = 'Write {n_samples} texts of {label} that mention symptoms:\n{examples}'
FEEDBACK = {
    'recall': 0.25,
    'misclassified': [f'missed text {index}' for index in range(8)],
    'rejected': [('a copy', 'NoveltyFilter'), ('off topic', 'FidelityFilter')],
    'n_candidates': 10,
    'n_accepted': 8,
    'diversity': 0.4,
}
N_EXAMPLES = 3
CALLS_PER_STEP = 2


class RecordingLLM:
    """Return the given responses in turn and record the prompts."""

    def __init__(self, responses=(CRITIQUE, f'<PROMPT>\n{NEW_PROMPT}\n</PROMPT>')):
        self.responses = responses
        self.prompts = []

    def __call__(self, prompt, n_samples):
        """Record the prompt and return the next response."""
        self.prompts.append(prompt)
        response = self.responses[len(self.prompts) - 1]
        return [response] if response is not None else []


def test_critique_then_rewrite():
    """Test that the first call critiques the prompt from the feedback and the second rewrites it from the critique."""
    llm = RecordingLLM()
    optimizer = TextualGradientOptimizer(llm)
    assert optimizer.step(PROMPT, FEEDBACK) == NEW_PROMPT
    first, second = llm.prompts
    assert PROMPT in first
    assert 'missed text 0' in first
    assert 'a copy (NoveltyFilter)' in first
    assert PROMPT in second
    assert CRITIQUE in second
    assert '{n_samples}, {label}, {examples}' in second
    assert optimizer.critiques_ == [CRITIQUE]


def test_empty_critique_keeps_prompt():
    """Test that the prompt is returned unchanged when the LLM returns nothing."""
    llm = RecordingLLM(responses=(None,))
    assert TextualGradientOptimizer(llm).step(PROMPT, FEEDBACK) == PROMPT
    assert len(llm.prompts) == 1


def test_examples_bounded():
    """Test that the feedback writes at most `n_examples` misclassified and rejected examples."""
    llm = RecordingLLM()
    TextualGradientOptimizer(llm, n_examples=N_EXAMPLES).step(PROMPT, FEEDBACK)
    critique_prompt = llm.prompts[0]
    assert sum(line.startswith('- missed text') for line in critique_prompt.splitlines()) == N_EXAMPLES
    assert 'Recall of the class on held-out real examples: 0.25' in critique_prompt


def test_call_budget():
    """Test that a step beyond the largest number of calls fails without calling the LLM."""
    llm = RecordingLLM()
    optimizer = TextualGradientOptimizer(llm, max_calls=CALLS_PER_STEP)
    optimizer.step(PROMPT, FEEDBACK)
    with pytest.raises(CallBudgetExhaustedError, match='max_calls'):
        optimizer.step(PROMPT, FEEDBACK)
    assert optimizer.n_calls_ == len(llm.prompts) == CALLS_PER_STEP


def test_cached_responses(tmp_path):
    """Test that a second optimizer with the same cache rewrites the prompt without calling the LLM."""
    TextualGradientOptimizer(RecordingLLM(), memory=str(tmp_path)).step(PROMPT, FEEDBACK)
    llm = RecordingLLM()
    optimizer = TextualGradientOptimizer(llm, memory=str(tmp_path))
    assert optimizer.step(PROMPT, FEEDBACK) == NEW_PROMPT
    assert optimizer.n_calls_ == len(llm.prompts) == 0


def test_clone():
    """Test that the optimizer clones with its parameters."""
    optimizer = TextualGradientOptimizer(RecordingLLM(), n_examples=N_EXAMPLES)
    assert clone(optimizer).get_params()['n_examples'] == N_EXAMPLES


def test_placeholders_follow_the_prompt():
    """Test that the rewrite keeps the placeholders of the prompt it rewrites, whatever they are."""
    llm = RecordingLLM(responses=(CRITIQUE, 'Rows of a credit dataset.\n{examples}'))
    assert TextualGradientOptimizer(llm).step('{examples}', FEEDBACK) == 'Rows of a credit dataset.\n{examples}'
    assert 'placeholders {examples} exactly once' in llm.prompts[1]


def test_rejections_carry_their_reason():
    """Test that the rejected examples are written with the reason each was rejected, whatever the data type."""
    feedback = {**FEEDBACK, 'rejected': [('K1K,140,A1B', 'value out of range in column age')]}
    llm = RecordingLLM()
    TextualGradientOptimizer(llm).step(PROMPT, feedback)
    text = llm.prompts[0]
    assert 'Rejected candidates, with the reason each was rejected:' in text
    assert '- K1K,140,A1B (value out of range in column age)' in text
