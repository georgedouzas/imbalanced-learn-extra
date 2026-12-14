"""Test the template check and the feedback of row generation, through the LLM tabular oversampler."""

import numpy as np
import pandas as pd
import pytest

from imblearn_extra.classification.tabular.llm import LLMTabularOverSampler
from imblearn_extra.classification.text.llm import TextualGradientOptimizer

RANDOM_STATE = 0
N_MAJORITY, N_MINORITY = 60, 30
VALIDATION_SIZE = 0.1
RNG = np.random.RandomState(RANDOM_STATE)
FRAME = pd.DataFrame(
    {
        'age': np.r_[RNG.randint(20, 41, N_MAJORITY), RNG.randint(60, 81, N_MINORITY)],
        'income': np.round(np.r_[RNG.uniform(0, 40, N_MAJORITY), RNG.uniform(60, 100, N_MINORITY)], 2),
        'member': pd.Categorical(RNG.choice(['yes', 'no'], N_MAJORITY + N_MINORITY)),
    },
)
OVERLAPPING_FRAME = FRAME.assign(age=30, income=15.0)
TARGET = pd.Series([0] * N_MAJORITY + [1] * N_MINORITY)
TEMPLATES = [
    ('Rows of a churn dataset.\n{examples}', True),
    ('{examples} {label}', False),
    ('no field', False),
    ('', False),
]


class FixedLLM:
    """Return the same response to every prompt."""

    def __init__(self, response=None):
        self.response = response

    def __call__(self, prompt, n_samples):
        """Return the response."""
        return [self.response] if self.response is not None else []


class RecordingLLM:
    """Return no critique and record the prompts."""

    def __init__(self):
        self.prompts = []

    def __call__(self, prompt, n_samples):
        """Record the prompt and return no response."""
        self.prompts.append(prompt)
        return []


class RecordingOptimizer:
    """Return a fixed prompt and record the feedback of every step."""

    def __init__(self, prompt='{examples}'):
        self.prompt = prompt
        self.feedbacks = []

    def step(self, prompt, feedback):
        """Record the feedback and return the prompt."""
        self.feedbacks.append(feedback)
        return self.prompt


def resample(X, optimizer, response=None, max_rounds=1):
    """Run the sampler with held-out rows and the optimizer, and return the sampler."""
    sampler = LLMTabularOverSampler(
        FixedLLM(response),
        max_rounds=max_rounds,
        validation_size=VALIDATION_SIZE,
        prompt_optimizer=optimizer,
        random_state=RANDOM_STATE,
    )
    with pytest.warns(UserWarning, match='still missing'):
        sampler.fit_resample(X, TARGET)
    return sampler


def held_out_lines(X, sampler):
    """Return the held-out rows as CSV of their values, the class first."""
    rows = np.column_stack([TARGET.to_numpy(dtype=object), X.astype(object).to_numpy()])
    return {','.join(str(value) for value in row) for row in rows[sampler.validation_indices_]}


@pytest.mark.parametrize(('template', 'valid'), TEMPLATES)
def test_check_template(template, valid):
    """Test that an optimizer prompt is used only with the single field `{examples}`, and recorded otherwise."""
    sampler = resample(FRAME, RecordingOptimizer(template), max_rounds=2)
    rounds = [entry['prompt'] for entry in sampler.history_ if 'n_generated' in entry]
    discarded = [entry for entry in sampler.history_ if 'n_generated' not in entry]
    assert rounds == (['{examples}', template] if valid else ['{examples}', '{examples}'])
    assert discarded == ([] if valid else [{'prompt': template, 'score': None}] * 2)


def test_proxy_hits_separable_classes():
    """Test that a proxy trained on rows whose classes are apart classifies every held-out row right."""
    optimizer = RecordingOptimizer()
    resample(FRAME, optimizer)
    assert optimizer.feedbacks[0]['recall'] == pytest.approx(1.0)
    assert optimizer.feedbacks[0]['misclassified'] == []


def test_proxy_hits_overlapping_classes():
    """Test that held-out rows the proxy misses are written as CSV of their values, and lower the recall."""
    optimizer = RecordingOptimizer()
    sampler = resample(OVERLAPPING_FRAME, optimizer)
    feedback = optimizer.feedbacks[0]
    misclassified = feedback['misclassified']
    assert misclassified
    assert set(misclassified) <= held_out_lines(OVERLAPPING_FRAME, sampler)
    assert feedback['recall'] == pytest.approx(1 - len(misclassified) / sampler.validation_indices_.size)


def test_round_feedback():
    """Test that the feedback counts the rows, their diversity, and the dropped lines with their reason."""
    tokens = resample(FRAME, RecordingOptimizer()).tokens_
    row = f'{tokens[0][1]},70,90.00,{tokens[3]["yes"]}'
    dropped = f'{tokens[0][1]},140,90.00,{tokens[3]["yes"]}'
    optimizer = RecordingOptimizer()
    resample(FRAME, optimizer, response='\n'.join([row, row, dropped]))
    feedback = optimizer.feedbacks[0]
    assert (feedback['n_candidates'], feedback['n_accepted']) == (3, 2)
    assert feedback['diversity'] == pytest.approx(0.5)
    assert feedback['rejected'] == [(dropped, 'value out of range in column age')]


def test_rejections_carry_their_reason():
    """Test that a row dropped as out of range reaches the optimizer prompt as CSV with its reason."""
    tokens = resample(FRAME, RecordingOptimizer()).tokens_
    dropped = f'{tokens[0][1]},140,90.00,{tokens[3]["yes"]}'
    critic = RecordingLLM()
    resample(FRAME, TextualGradientOptimizer(critic), response=dropped)
    assert f'- {dropped} (value out of range in column age)' in critic.prompts[0]
