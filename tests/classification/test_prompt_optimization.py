"""Test the prompt optimization module of the classification package."""

import pytest
from sklearn.base import clone

from imblearn_extra import MissingMethodError
from imblearn_extra.classification import TextualGradientOptimizer
from imblearn_extra.classification._prompt_optimization import PromptOptimizationMixin, check_optimizer, format_feedback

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


class SequenceOptimizer:
    """Return the given prompts in turn."""

    def __init__(self, prompts):
        self.prompts = list(prompts)

    def step(self, prompt, feedback):
        """Return the next prompt."""
        return self.prompts.pop(0)


class Refiner(PromptOptimizationMixin):
    """Score rounds of prompts whose template must hold `{examples}`."""

    def __init__(self, prompt_optimizer, n_iterations):
        self.prompt_optimizer = prompt_optimizer
        self.n_iterations = n_iterations

    def _check_template(self, template):
        """Return whether the template holds `{examples}`."""
        return '{examples}' in template

    def run(self, recalls):
        """Score one round per recall, each written by the current template."""
        self._start_prompts('{examples}')
        for recall in recalls:
            record = {'prompt': self._template, 'score': None}
            self.history_.append(record)
            self._score_round(record, {**FEEDBACK, 'recall': recall})
        return self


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


def test_rejections_carry_their_reason():
    """Test that the rejected examples are written with the reason each was rejected, whatever the data type."""
    feedback = {**FEEDBACK, 'rejected': [('K1K,140,A1B', 'value out of range in column age')]}
    text = format_feedback(feedback)
    assert 'Rejected candidates, with the reason each was rejected:' in text
    assert '- K1K,140,A1B (value out of range in column age)' in text


def test_mixin_keeps_best_and_discards_malformed():
    """Test that the base keeps the best prompt, records a malformed one with no score, and stops after its steps."""
    optimizer = SequenceOptimizer(['better {examples}', 'no field', 'unused {examples}'])
    refiner = Refiner(optimizer, n_iterations=2).run([0.2, 0.6, 0.4, 0.1])
    assert [entry['prompt'] for entry in refiner.history_] == [
        '{examples}',
        'better {examples}',
        'no field',
        'better {examples}',
        'better {examples}',
    ]
    assert refiner.history_[2]['score'] is None
    assert refiner.prompt_ == 'better {examples}'
    assert optimizer.prompts == ['unused {examples}']


def test_mixin_without_optimizer():
    """Test that without an optimizer the base only scores the prompt."""
    refiner = Refiner(None, n_iterations=3).run([0.5, 0.7])
    assert [entry['score'] for entry in refiner.history_] == [0.5, 0.7]
    assert refiner.prompt_ == '{examples}'
