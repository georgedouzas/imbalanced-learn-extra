"""Test the _prompt_optimization module."""

import pytest
from sklearn.base import clone

from imblearn_extra import MissingMethodError, TextualGradientOptimizer
from imblearn_extra._prompt_optimization import check_optimizer, format_feedback, template_fields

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
    text = format_feedback(FEEDBACK, n_examples=N_EXAMPLES)
    assert sum(line.startswith('- missed text') for line in text.splitlines()) == N_EXAMPLES
    assert 'Recall of the class on held-out real examples: 0.25' in text


def test_check_optimizer():
    """Test that an object without `step` is rejected and an optimizer passes."""
    with pytest.raises(MissingMethodError, match='`step`'):
        check_optimizer(object())
    check_optimizer(TextualGradientOptimizer(RecordingLLM()))


def test_clone():
    """Test that the optimizer clones with its parameters."""
    optimizer = TextualGradientOptimizer(RecordingLLM(), n_examples=N_EXAMPLES)
    assert clone(optimizer).get_params()['n_examples'] == N_EXAMPLES


def test_placeholders_follow_the_prompt():
    """Test that the rewrite keeps the placeholders of the prompt it rewrites, whatever they are."""
    llm = RecordingLLM(responses=(CRITIQUE, 'Rows of a credit dataset.\n{examples}'))
    assert TextualGradientOptimizer(llm).step('{examples}', FEEDBACK) == 'Rows of a credit dataset.\n{examples}'
    assert 'placeholders {examples} exactly once' in llm.prompts[1]


@pytest.mark.parametrize(
    ('template', 'fields'),
    [('{examples}', ['examples']), (PROMPT, ['n_samples', 'label', 'examples']), ('a {broken', []), ('none', [])],
)
def test_template_fields(template, fields):
    """Test that the fields of a template are found in order, and none for a template that does not parse."""
    assert template_fields(template) == fields
