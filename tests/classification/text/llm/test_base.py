"""Test the base that keeps the best prompt of an LLM generator and steps its optimizer, through `PromptGenerator`."""

import pytest

from imblearn_extra import MissingMethodError
from imblearn_extra.classification.text.generation import PromptGenerator

TEXTS = ['bad movie', 'awful film']
LABELS = [0, 0]
TEMPLATE = 'Write {n_samples} texts of {label}, like {examples}'
BETTER = 'Write {n_samples} better texts of {label}, like {examples}'
UNUSED = 'Write {n_samples} unused texts of {label}, like {examples}'
MALFORMED = 'Write texts of {label}'
FEEDBACK = {'recall': 0.25, 'misclassified': [], 'rejected': [], 'n_candidates': 10, 'n_accepted': 8, 'diversity': 0.4}


class LLM:
    """Return one review per call and record the prompts."""

    def __init__(self):
        self.prompts = []

    def __call__(self, prompt, n_samples):
        """Record the prompt and return one review."""
        self.prompts.append(prompt)
        return ['a review']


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


def test_mixin_rejects_optimizer_without_step():
    """Test that an optimizer without `step` is rejected when the prompts start."""
    with pytest.raises(MissingMethodError, match='`step`'):
        PromptGenerator(LLM(), prompt_optimizer=object()).fit(TEXTS, LABELS)


def test_mixin_keeps_best_and_discards_malformed():
    """Test that the base keeps the best prompt, records a malformed one with no score, and stops after its steps."""
    optimizer = SequenceOptimizer([BETTER, MALFORMED, UNUSED])
    generator = PromptGenerator(LLM(), template=TEMPLATE, prompt_optimizer=optimizer, n_iterations=2)
    generator = refine(generator, [0.2, 0.6, 0.4, 0.1])
    assert [entry['prompt'] for entry in generator.history_] == [TEMPLATE, BETTER, MALFORMED, BETTER, BETTER]
    assert generator.history_[2]['score'] is None
    assert generator.prompt_ == BETTER
    assert optimizer.prompts == [UNUSED]
    assert optimizer.rewritten == [TEMPLATE, BETTER]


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
