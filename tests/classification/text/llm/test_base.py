"""Test the base that keeps the best prompt of an LLM generator and steps its optimizer."""

import pytest

from imblearn_extra import MissingMethodError
from imblearn_extra.classification.text.llm import PromptOptimizationMixin

FEEDBACK = {'recall': 0.25, 'misclassified': [], 'rejected': [], 'n_candidates': 10, 'n_accepted': 8, 'diversity': 0.4}


class SequenceOptimizer:
    """Return the given prompts in turn."""

    def __init__(self, prompts):
        self.prompts = list(prompts)
        self.rewritten = []

    def step(self, prompt, feedback):
        """Record the prompt it rewrites and return the next prompt."""
        self.rewritten.append(prompt)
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


def test_mixin_rejects_optimizer_without_step():
    """Test that an optimizer without `step` is rejected when the prompts start."""
    with pytest.raises(MissingMethodError, match='`step`'):
        Refiner(object(), n_iterations=1).run([0.5])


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
    assert optimizer.rewritten == ['{examples}', 'better {examples}']


def test_mixin_without_optimizer():
    """Test that without an optimizer the base only scores the prompt."""
    refiner = Refiner(None, n_iterations=3).run([0.5, 0.7])
    assert [entry['score'] for entry in refiner.history_] == [0.5, 0.7]
    assert refiner.prompt_ == '{examples}'
