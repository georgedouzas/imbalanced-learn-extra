"""Test the LLM tabular oversampler."""

import re
from collections import Counter

import numpy as np
import pandas as pd
import pytest
import sklearn
from imblearn.utils.estimator_checks import parametrize_with_checks as parametrize_with_imblearn_checks
from joblib import Memory
from sklearn.utils.estimator_checks import parametrize_with_checks
from sklearn.utils.fixes import parse_version

from imblearn_extra.classification.tabular.llm import LLMTabularOverSampler
from imblearn_extra.errors import MissingMethodError

RANDOM_STATE = 0
N_MAJORITY, N_MINORITY = 40, 10
RNG = np.random.RandomState(RANDOM_STATE)
FRAME = pd.DataFrame(
    {
        'age': RNG.randint(18, 90, N_MAJORITY + N_MINORITY),
        'income': np.round(RNG.uniform(0, 100, N_MAJORITY + N_MINORITY), 2),
        'member': pd.Categorical(RNG.choice(['yes', 'no'], N_MAJORITY + N_MINORITY)),
    },
)
TARGET = pd.Series([0] * N_MAJORITY + [1] * N_MINORITY, name='churn')
TOKEN = re.compile(r'^[A-Z0-9]{3}$')
ALT_TEMPLATE = 'Rows of a churn dataset.\n{examples}'
OPTIMIZER_ROUNDS = 2
N_SETS = 2
MAX_CALLS = 2
MAX_ROUNDS = 3
EXPECTED_FAILED_CHECKS = {
    'check_samplers_sparse': 'Rows are written as text, so sparse data is not accepted.',
    'check_samplers_pandas_sparse': 'Rows are written as text, so sparse data is not accepted.',
}
SKLEARN_EXPECTED_FAILED_CHECKS = {}
if parse_version(sklearn.__version__) < parse_version('1.7.1'):
    SKLEARN_EXPECTED_FAILED_CHECKS['check_positive_only_tag_during_fit'] = (
        'Before scikit-learn 1.7.1, the check casts the data of a categorical estimator to integers and then subtracts '
        'a float mean in place, which fails before the estimator is called.'
    )


class EchoLLM:
    """Return the rows of the prompt, and record the prompts."""

    def __init__(self):
        self.prompts = []

    def __call__(self, prompt, n_samples):
        """Record the prompt and echo its rows."""
        self.prompts.append(prompt)
        lines = prompt.splitlines()
        header = lines[-1]
        start = lines.index(header) + 1
        return ['\n'.join(line for line in lines[start:] if line != header)]

    def __repr__(self):
        """Return a repr without an address, so the test ids match across workers."""
        return 'EchoLLM()'


class FixedLLM:
    """Return the same response to every prompt."""

    def __init__(self, response):
        self.response = response

    def __call__(self, prompt, n_samples):
        """Return the response."""
        return [self.response] if self.response is not None else []


class SequenceOptimizer:
    """Return the given prompts in turn."""

    def __init__(self, prompts):
        self.prompts = list(prompts)
        self.calls = []

    def step(self, prompt, feedback):
        """Record the call and return the next prompt."""
        self.calls.append((prompt, feedback))
        return self.prompts[len(self.calls) - 1]


def _set_rows(prompt, header):
    """Return the rows of each set of a prompt."""
    blocks = prompt.split(header)
    return [[line for line in block.splitlines() if line] for block in blocks[1:-1]]


def test_prompt_structure():
    """Test that a prompt holds sets of class-balanced rows grouped by class, no row twice, ending with the header."""
    llm = EchoLLM()
    sampler = LLMTabularOverSampler(llm, n_sets=N_SETS, n_examples_per_class=3, max_rounds=1, random_state=RANDOM_STATE)
    with pytest.warns(UserWarning, match='still missing'):
        sampler.fit_resample(FRAME, TARGET)
    prompt = llm.prompts[0]
    header = 'class,age,income,member'
    assert prompt.endswith(header)
    assert prompt.count(header) == N_SETS + 1
    class_tokens = sampler.tokens_[0]
    rows = []
    for set_rows in _set_rows(prompt, header):
        labels = [row.split(',')[0] for row in set_rows]
        assert labels == [class_tokens[0]] * 3 + [class_tokens[1]] * 3
        rows.extend(set_rows)
    assert len(set(rows)) == len(rows)


def test_categorical_values_are_tokens():
    """Test that categorical values and classes are written as tokens and read back to the original values."""
    llm = EchoLLM()
    sampler = LLMTabularOverSampler(llm, random_state=RANDOM_STATE)
    X_res, y_res = sampler.fit_resample(FRAME, TARGET)
    first_row = llm.prompts[0].splitlines()[1].split(',')
    assert TOKEN.match(first_row[0])
    assert TOKEN.match(first_row[3])
    assert first_row[3] in sampler.tokens_[3].values()
    assert 'yes' not in llm.prompts[0]
    assert set(X_res['member']) <= {'yes', 'no'}
    assert Counter(y_res.tolist()) == {0: N_MAJORITY, 1: N_MAJORITY}


def test_malformed_rows_dropped():
    """Test that invalid rows are dropped and recorded in the history with the reason."""
    sampler = LLMTabularOverSampler(FixedLLM(None), max_rounds=1, random_state=RANDOM_STATE)
    with pytest.warns(UserWarning, match='still missing'):
        sampler.fit_resample(FRAME, TARGET)
    minority, majority = sampler.tokens_[0][1], sampler.tokens_[0][0]
    member = sampler.tokens_[3]['yes']
    response = '\n'.join(
        [
            f'{minority},40,12.5',
            f'{minority},forty,12.5,{member}',
            f'{minority},40,12.5,ZZZ',
            f'{majority},40,12.5,{member}',
            f'{minority},40,12.5,{member}',
        ],
    )
    sampler.set_params(llm=FixedLLM(response))
    with pytest.warns(UserWarning, match='still missing'):
        X_res, _ = sampler.fit_resample(FRAME, TARGET)
    reasons = [reason for _, reason in sampler.history_[0]['dropped']]
    assert reasons == [
        '3 values instead of 4',
        'non-numeric value in column age',
        'unseen category in column member',
        'class 0 needs no more rows',
    ]
    assert sampler.history_[0]['n_kept'] == 1
    assert X_res.iloc[-1].tolist() == [40, 12.5, 'yes']


def test_dtypes_preserved():
    """Test that the output is a DataFrame with the dtypes of the input, the original rows first."""
    X_res, y_res = LLMTabularOverSampler(EchoLLM(), random_state=RANDOM_STATE).fit_resample(FRAME, TARGET)
    assert isinstance(X_res, pd.DataFrame)
    assert (X_res.dtypes == FRAME.dtypes).all()
    pd.testing.assert_frame_equal(X_res.iloc[: len(FRAME)], FRAME)
    assert y_res.name == TARGET.name


def test_array_input():
    """Test that arrays get column names and give arrays."""
    llm = EchoLLM()
    X = FRAME[['age', 'income']].to_numpy(dtype=float)
    X_res, _ = LLMTabularOverSampler(llm, random_state=RANDOM_STATE).fit_resample(X, TARGET.to_numpy())
    assert llm.prompts[0].splitlines()[0] == 'class,x0,x1'
    assert isinstance(X_res, np.ndarray)


def test_unmet_target_warns():
    """Test that the rounds stop at `max_rounds` with a warning when the LLM writes nothing valid."""
    sampler = LLMTabularOverSampler(FixedLLM('nonsense'), max_rounds=MAX_ROUNDS, random_state=RANDOM_STATE)
    with pytest.warns(UserWarning, match='still missing'):
        X_res, _ = sampler.fit_resample(FRAME, TARGET)
    assert len(sampler.history_) == sampler.n_calls_ == MAX_ROUNDS
    pd.testing.assert_frame_equal(X_res, FRAME)


def test_call_budget():
    """Test that the rounds stop when the call budget is spent."""
    sampler = LLMTabularOverSampler(FixedLLM('nonsense'), max_calls=MAX_CALLS, random_state=RANDOM_STATE)
    with pytest.warns(UserWarning, match='still missing'):
        sampler.fit_resample(FRAME, TARGET)
    assert sampler.n_calls_ == len(sampler.history_) == MAX_CALLS


def test_cached_responses_cost_no_call(tmp_path):
    """Test that a run with the same data and random state reads the responses back from the cache."""
    memory = Memory(location=tmp_path, verbose=0)
    first = LLMTabularOverSampler(EchoLLM(), memory=memory, random_state=RANDOM_STATE)
    second = LLMTabularOverSampler(EchoLLM(), memory=memory, random_state=RANDOM_STATE)
    X_first, _ = first.fit_resample(FRAME, TARGET)
    X_second, _ = second.fit_resample(FRAME, TARGET)
    assert first.n_calls_ > 0
    assert second.n_calls_ == 0
    pd.testing.assert_frame_equal(X_first, X_second)


@pytest.mark.parametrize('template', ['no field', '{examples} {label}'])
def test_invalid_template(template):
    """Test that a template without the single field `{examples}` is rejected."""
    with pytest.raises(ValueError, match='single field'):
        LLMTabularOverSampler(EchoLLM(), template=template).fit_resample(FRAME, TARGET)


def test_template_text_reaches_the_prompt():
    """Test that the text of the template surrounds the sets."""
    llm = EchoLLM()
    LLMTabularOverSampler(llm, template=ALT_TEMPLATE, random_state=RANDOM_STATE).fit_resample(FRAME, TARGET)
    assert llm.prompts[0].startswith('Rows of a churn dataset.\nclass,')


def test_held_out_rows_never_reach_the_model():
    """Test that held-out rows are in no prompt and that every round is scored."""
    llm = EchoLLM()
    sampler = LLMTabularOverSampler(llm, validation_size=0.3, random_state=RANDOM_STATE)
    sampler.fit_resample(FRAME, TARGET)
    assert sampler.validation_indices_.size == round(0.3 * N_MINORITY)
    assert set(TARGET.iloc[sampler.validation_indices_]) == {1}
    held_out_ages = {
        f',{FRAME["age"].iloc[index]},{FRAME["income"].iloc[index]:.2f},' for index in sampler.validation_indices_
    }
    for prompt in llm.prompts:
        assert not any(age in prompt for age in held_out_ages)
    assert all(entry['score'] is not None for entry in sampler.history_)


def test_no_scores_without_validation():
    """Test that the prompts are not scored without a validation size, and the optimizer is not called."""
    optimizer = SequenceOptimizer([ALT_TEMPLATE])
    sampler = LLMTabularOverSampler(EchoLLM(), prompt_optimizer=optimizer, random_state=RANDOM_STATE)
    sampler.fit_resample(FRAME, TARGET)
    assert all(entry['score'] is None for entry in sampler.history_)
    assert not optimizer.calls


def test_optimizer_steps_and_best_prompt():
    """Test that the optimizer rewrites the best prompt for at most `n_iterations` rounds, discarding malformed ones."""
    optimizer = SequenceOptimizer(['no field', ALT_TEMPLATE, ALT_TEMPLATE])
    sampler = LLMTabularOverSampler(
        FixedLLM('nonsense'),
        validation_size=0.3,
        prompt_optimizer=optimizer,
        n_iterations=OPTIMIZER_ROUNDS,
        max_rounds=4,
        random_state=RANDOM_STATE,
    )
    with pytest.warns(UserWarning, match='still missing'):
        sampler.fit_resample(FRAME, TARGET)
    assert len(optimizer.calls) == OPTIMIZER_ROUNDS
    prompts = [entry['prompt'] for entry in sampler.history_]
    assert prompts[:4] == ['{examples}', 'no field', '{examples}', ALT_TEMPLATE]
    assert sampler.history_[1] == {'prompt': 'no field', 'score': None}
    feedback = optimizer.calls[0][1]
    assert set(feedback) == {'recall', 'misclassified', 'rejected', 'n_candidates', 'n_accepted', 'diversity'}
    assert feedback['rejected'][0][1] == '1 values instead of 4'
    best = max((entry for entry in sampler.history_ if entry['score'] is not None), key=lambda entry: entry['score'])
    assert sampler.prompt_ == best['prompt']


def test_optimizer_without_step():
    """Test that an optimizer without `step` is rejected."""
    with pytest.raises(MissingMethodError):
        LLMTabularOverSampler(EchoLLM(), prompt_optimizer=object()).fit_resample(FRAME, TARGET)


@parametrize_with_checks(
    [LLMTabularOverSampler(EchoLLM(), random_state=RANDOM_STATE)],
    expected_failed_checks=lambda _: SKLEARN_EXPECTED_FAILED_CHECKS,
)
def test_sklearn_checks(estimator, check):
    """Test that the sampler passes the checks of scikit-learn."""
    check(estimator)


@parametrize_with_imblearn_checks(
    [LLMTabularOverSampler(EchoLLM(), random_state=RANDOM_STATE)],
    expected_failed_checks=lambda _: EXPECTED_FAILED_CHECKS,
)
def test_imblearn_checks(estimator, check):
    """Test that the sampler passes the checks of imbalanced-learn."""
    check(estimator)
