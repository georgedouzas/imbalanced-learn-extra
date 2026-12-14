"""Test the template check and the feedback of row generation."""

import numpy as np
import pytest

from imblearn_extra.classification.tabular.llm._optimization import (
    check_template,
    encode,
    proxy_hits,
    round_feedback,
)
from imblearn_extra.classification.text.llm import TextualGradientOptimizer

KINDS = ['categorical', 'float', 'categorical']
TOKENS = [{0: 'K0K', 1: 'K1K'}, None, {'yes': 'A1B', 'no': 'C2D'}]
RNG = np.random.RandomState(0)
N_ROWS = 40
TRAIN = np.array(
    [
        [label, value + 5 * label, member]
        for label, value, member in zip(
            [0, 1] * (N_ROWS // 2),
            RNG.normal(size=N_ROWS),
            RNG.choice(['yes', 'no'], N_ROWS),
            strict=True,
        )
    ],
    dtype=object,
)
VALIDATION = np.array([[1, 5.2, 'yes'], [1, 0.1, 'no']], dtype=object)
DROPPED = [('K1K,140,A1B', 'value out of range in column age')]
ENTRY = {'n_generated': 3, 'n_kept': 2, 'dropped': DROPPED}


class RecordingLLM:
    """Return no critique and record the prompts."""

    def __init__(self):
        self.prompts = []

    def __call__(self, prompt, n_samples):
        """Record the prompt and return no response."""
        self.prompts.append(prompt)
        return []


@pytest.mark.parametrize(
    ('template', 'valid'),
    [('{examples}', True), ('Rows of a churn dataset.\n{examples}', True), ('{examples} {label}', False), ('', False)],
)
def test_check_template(template, valid):
    """Test that a tabular template is valid only with the single field `{examples}`."""
    assert check_template(template) is valid


def test_encode():
    """Test that categories become their index and numbers stay."""
    np.testing.assert_array_equal(encode(VALIDATION, KINDS, TOKENS), [[1.0, 5.2, 0.0], [1.0, 0.1, 1.0]])


def test_proxy_hits():
    """Test that the proxy classifies the held-out row inside its class right and the one inside the other wrong."""
    np.testing.assert_array_equal(proxy_hits(TRAIN, VALIDATION, KINDS, TOKENS), [True, False])


def test_rejections_carry_their_reason():
    """Test that a row dropped as out of range reaches the optimizer as CSV with its reason, and missed rows as CSV."""
    feedback = round_feedback(ENTRY, VALIDATION, np.array([True, False]), [[1, 5.0, 'yes'], [1, 5.0, 'yes']])
    assert feedback['recall'] == pytest.approx(0.5)
    assert feedback['misclassified'] == ['1,0.1,no']
    assert feedback['diversity'] == pytest.approx(0.5)
    llm = RecordingLLM()
    TextualGradientOptimizer(llm).step('{examples}', feedback)
    text = llm.prompts[0]
    assert '- K1K,140,A1B (value out of range in column age)' in text
    assert '- 1,0.1,no' in text
