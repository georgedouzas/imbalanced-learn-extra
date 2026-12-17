"""Test the LLM tabular oversampler."""

import re
from collections import Counter

import numpy as np
import pandas as pd
import pytest
import sklearn
from imblearn.utils.estimator_checks import parametrize_with_checks as parametrize_with_imblearn_checks
from joblib import Memory
from sklearn.utils._param_validation import InvalidParameterError
from sklearn.utils.estimator_checks import parametrize_with_checks
from sklearn.utils.fixes import parse_version

from imblearn_extra.classification.tabular.llm import LLMTabularOverSampler
from imblearn_extra.classification.text.llm import TextualGradientOptimizer
from imblearn_extra.errors import InvalidTemplateError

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
N_SEPARABLE_MAJORITY, N_SEPARABLE_MINORITY = 60, 30
VALIDATION_SIZE = 0.1
SEPARABLE_FRAME = pd.DataFrame(
    {
        'age': np.r_[RNG.randint(20, 41, N_SEPARABLE_MAJORITY), RNG.randint(60, 81, N_SEPARABLE_MINORITY)],
        'income': np.round(
            np.r_[RNG.uniform(0, 40, N_SEPARABLE_MAJORITY), RNG.uniform(60, 100, N_SEPARABLE_MINORITY)],
            2,
        ),
        'member': pd.Categorical(RNG.choice(['yes', 'no'], N_SEPARABLE_MAJORITY + N_SEPARABLE_MINORITY)),
    },
)
OVERLAPPING_FRAME = SEPARABLE_FRAME.assign(age=30, income=15.0)
SEPARABLE_TARGET = pd.Series([0] * N_SEPARABLE_MAJORITY + [1] * N_SEPARABLE_MINORITY)
ALT_TEMPLATE = 'Rows of a churn dataset.\n{examples}'
OPTIMIZER_ROUNDS = 2
OPTIMIZED_TEMPLATES = [(ALT_TEMPLATE, True), ('{examples} {label}', False), ('no field', False), ('', False)]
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
ROWS_HEADER = 'class,age,income,member'
ROWS_FRAME = pd.DataFrame(
    {
        'age': [20, 30, 40, 50, 60, 70, 80, 45],
        'income': [0.0, 12.5, 25.25, 50.0, 75.5, 100.0, 10.0, 20.0],
        'member': pd.Categorical(['yes', 'no'] * 4),
    },
)
ROWS_TARGET = pd.Series([0, 0, 0, 0, 0, 1, 1, 1])
N_CATEGORIES = 30
DECIMALS = [
    ([1.0, 2.0], {'1', '2'}),
    ([0.5, 1.25], {'0.50', '1.25'}),
    ([0.1, 0.2], {'0.1', '0.2'}),
    ([1 / 3, 2 / 3], {'0.333333', '0.666667'}),
]
INVALID_LINES = [
    ('{minority},40,12.50', '3 values instead of 4'),
    ('{minority},forty,12.50,{yes}', 'non-numeric value in column age'),
    ('{minority},40,nan,{yes}', 'non-numeric value in column income'),
    ('{minority},40,12.50,Z!Z', 'unseen category in column member'),
    ('#9#,40,12.50,{yes}', 'unseen category in column class'),
    ('{minority},95,12.50,{yes}', 'value out of range in column age'),
    ('{minority},40.5,12.50,{yes}', 'non-integer value in column age'),
]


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
    """Return the same response to every prompt, and record the prompts."""

    def __init__(self, response=None):
        self.response = response
        self.prompts = []

    def __call__(self, prompt, n_samples):
        """Record the prompt and return the response."""
        self.prompts.append(prompt)
        return [self.response] if self.response is not None else []


class SequenceOptimizer:
    """Return the given prompts in turn, over and over, and record the calls."""

    def __init__(self, prompts):
        self.prompts = list(prompts)
        self.calls = []

    def step(self, prompt, feedback):
        """Record the call and return the next prompt."""
        self.calls.append((prompt, feedback))
        return self.prompts[(len(self.calls) - 1) % len(self.prompts)]


def _set_rows(prompt, header):
    """Return the rows of each set of a prompt."""
    blocks = prompt.split(header)
    return [[line for line in block.splitlines() if line] for block in blocks[1:-1]]


def _resample(X, optimizer, response=None, max_rounds=1):
    """Run the sampler on the separable classes with held-out rows and the optimizer, and return it."""
    sampler = LLMTabularOverSampler(
        FixedLLM(response),
        max_rounds=max_rounds,
        validation_size=VALIDATION_SIZE,
        prompt_optimizer=optimizer,
        random_state=RANDOM_STATE,
    )
    with pytest.warns(UserWarning, match='not met'):
        sampler.fit_resample(X, SEPARABLE_TARGET)
    return sampler


def _held_out_lines(X, sampler):
    """Return the held-out rows as CSV of their values, the class first."""
    rows = np.column_stack([SEPARABLE_TARGET.to_numpy(dtype=object), X.astype(object).to_numpy()])
    return {','.join(str(value) for value in row) for row in rows[sampler.validation_indices_]}


def _prompt_rows(prompt):
    """Return the rows of a prompt, without its headers."""
    header = prompt.splitlines()[-1]
    return [line for line in prompt.splitlines() if line and line != header]


def _learn_tokens():
    """Return the tokens of the classes and of the member column that the sampler writes."""
    sampler = LLMTabularOverSampler(FixedLLM(), max_rounds=1, random_state=RANDOM_STATE)
    with pytest.warns(UserWarning, match='not met'):
        sampler.fit_resample(ROWS_FRAME, ROWS_TARGET)
    return {'majority': sampler.tokens_[0][0], 'minority': sampler.tokens_[0][1], **sampler.tokens_[3]}


def _respond(response):
    """Run one round in which the LLM writes the response, and return the sampler and the resampled data."""
    sampler = LLMTabularOverSampler(FixedLLM(response), max_rounds=1, random_state=RANDOM_STATE)
    with pytest.warns(UserWarning, match='not met'):
        X_res, _ = sampler.fit_resample(ROWS_FRAME, ROWS_TARGET)
    return sampler, X_res


def test_prompt_structure():
    """Test that a prompt holds sets of class-balanced rows grouped by class, no row twice, ending with the header."""
    llm = EchoLLM()
    sampler = LLMTabularOverSampler(llm, n_sets=N_SETS, n_examples_per_class=3, max_rounds=1, random_state=RANDOM_STATE)
    with pytest.warns(UserWarning, match='not met'):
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
    with pytest.warns(UserWarning, match='not met'):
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
    with pytest.warns(UserWarning, match='not met'):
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


@pytest.mark.parametrize(('values', 'written'), DECIMALS)
def test_numeric_decimals(values, written):
    """Test that numbers are written with the fewest decimals that write every value exactly, at most six."""
    X = np.array([values[0], values[1], values[0], values[1], values[0]]).reshape(-1, 1)
    llm = FixedLLM()
    sampler = LLMTabularOverSampler(llm, n_sets=1, n_examples_per_class=2, max_rounds=1, random_state=RANDOM_STATE)
    with pytest.warns(UserWarning, match='not met'):
        sampler.fit_resample(X, np.array([0, 0, 0, 1, 1]))
    assert {row.split(',')[1] for row in _prompt_rows(llm.prompts[0])} == written


def test_column_kinds_from_values():
    """Test that columns of numbers are numeric and columns with any other value are categorical."""
    X = np.array([[1, 0.5, 'a', True], [2.0, 1.5, 'b', False]], dtype=object)
    sampler = LLMTabularOverSampler(FixedLLM(), random_state=RANDOM_STATE)
    sampler.fit_resample(X, [0, 1])
    assert sampler.kinds_ == ['categorical', 'integer', 'float', 'categorical', 'categorical']


def test_column_kinds_from_dtypes():
    """Test that the dtypes of a DataFrame decide which columns are categorical."""
    frame = pd.DataFrame({'code': pd.Categorical([1, 2]), 'flag': [True, False], 'amount': [1.5, 2.0]})
    sampler = LLMTabularOverSampler(FixedLLM(), random_state=RANDOM_STATE)
    sampler.fit_resample(frame, [0, 1])
    assert sampler.kinds_ == ['categorical', 'categorical', 'categorical', 'float']


def test_make_tokens_distinct():
    """Test that every category of every column gets its own token of uppercase letters and digits."""
    categories = [f'c{index}' for index in range(N_CATEGORIES)]
    X = np.array([categories, categories[::-1]], dtype=object).T
    sampler = LLMTabularOverSampler(FixedLLM(), random_state=RANDOM_STATE)
    sampler.fit_resample(X, [0, 1] * (N_CATEGORIES // 2))
    tokens = [token for mapping in sampler.tokens_ for token in mapping.values()]
    assert len(tokens) == len(set(tokens)) == 2 + 2 * N_CATEGORIES
    assert all(TOKEN.match(token) for token in tokens)


def test_write_rows():
    """Test that rows are written with tokens for categories and the decimals of each numeric column."""
    tokens = _learn_tokens()
    llm = FixedLLM()
    sampler = LLMTabularOverSampler(llm, max_rounds=1, random_state=RANDOM_STATE)
    with pytest.warns(UserWarning, match='not met'):
        sampler.fit_resample(ROWS_FRAME, ROWS_TARGET)
    labels = [tokens['majority']] * 5 + [tokens['minority']] * 3
    expected = {
        f'{label},{age},{income:.2f},{tokens[member]}'
        for label, (age, income, member) in zip(labels, ROWS_FRAME.itertuples(index=False), strict=True)
    }
    assert llm.prompts[0].splitlines()[0] == ROWS_HEADER
    assert set(_prompt_rows(llm.prompts[0])) <= expected


def test_write_and_read():
    """Test that written rows read back to the same values."""
    X_res, _ = LLMTabularOverSampler(EchoLLM(), random_state=RANDOM_STATE).fit_resample(ROWS_FRAME, ROWS_TARGET)
    real = set(ROWS_FRAME.itertuples(index=False, name=None))
    assert set(X_res.iloc[len(ROWS_FRAME) :].itertuples(index=False, name=None)) <= real


@pytest.mark.parametrize(('line', 'reason'), INVALID_LINES)
def test_read_invalid_rows(line, reason):
    """Test that a row with a missing column, a bad number, or an unseen category is dropped with the reason."""
    line = line.format(**_learn_tokens())
    sampler, _ = _respond(line)
    assert sampler.history_[0]['dropped'] == [(line, reason)]


def test_read_integral_float_as_integer():
    """Test that an integer column accepts an integral value written with decimals and spaces."""
    tokens = _learn_tokens()
    sampler, X_res = _respond(f'{tokens["minority"]}, 64.0 , 1, {tokens["no"]}')
    assert sampler.history_[0]['dropped'] == []
    assert X_res.iloc[-1].tolist() == [64, 1.0, 'no']


def test_lines_skip_headers_and_blanks():
    """Test that the lines of a response leave out blank lines and repeated headers."""
    tokens = _learn_tokens()
    line = f'{tokens["minority"]},40,12.50,{tokens["yes"]}'
    sampler, _ = _respond(f'class, age, income, member\n\n{line}\n{ROWS_HEADER}\n')
    assert sampler.history_[0]['n_generated'] == sampler.history_[0]['n_kept'] == 1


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
    message = rf'{MAX_ROUNDS} rounds were run\. Samples obtained per class: \{{1: 0 of {N_MAJORITY - N_MINORITY}\}}'
    with pytest.warns(UserWarning, match=message):
        X_res, _ = sampler.fit_resample(FRAME, TARGET)
    assert len(sampler.history_) == sampler.n_calls_ == MAX_ROUNDS
    pd.testing.assert_frame_equal(X_res, FRAME)


def test_call_budget():
    """Test that the rounds stop when the call budget is spent."""
    sampler = LLMTabularOverSampler(FixedLLM('nonsense'), max_calls=MAX_CALLS, random_state=RANDOM_STATE)
    with pytest.warns(UserWarning, match='the LLM call budget was spent'):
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
    """Test that a template without the single field `{examples}` is rejected before any LLM call."""
    llm = EchoLLM()
    with pytest.raises(InvalidTemplateError, match=r'exactly the fields `\{examples\}`'):
        LLMTabularOverSampler(llm, template=template).fit_resample(FRAME, TARGET)
    assert not llm.prompts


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
    assert not sampler.prompt_optimizer_.calls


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
    with pytest.warns(UserWarning, match='not met'):
        sampler.fit_resample(FRAME, TARGET)
    calls = sampler.prompt_optimizer_.calls
    assert len(calls) == OPTIMIZER_ROUNDS
    assert not optimizer.calls
    prompts = [entry['prompt'] for entry in sampler.history_]
    assert prompts[:4] == ['{examples}', 'no field', '{examples}', ALT_TEMPLATE]
    assert sampler.history_[1] == {'prompt': 'no field', 'score': None}
    feedback = calls[0][1]
    assert set(feedback) == {'recall', 'misclassified', 'rejected', 'n_candidates', 'n_accepted', 'diversity'}
    assert feedback['rejected'][0][1] == '1 values instead of 4'
    best = max((entry for entry in sampler.history_ if entry['score'] is not None), key=lambda entry: entry['score'])
    assert sampler.prompt_ == best['prompt']


@pytest.mark.parametrize(('template', 'valid'), OPTIMIZED_TEMPLATES)
def test_optimized_template(template, valid):
    """Test that an optimizer prompt is used only with the single field `{examples}`, and recorded otherwise."""
    sampler = _resample(SEPARABLE_FRAME, SequenceOptimizer([template]), max_rounds=2)
    rounds = [entry['prompt'] for entry in sampler.history_ if 'n_generated' in entry]
    discarded = [entry for entry in sampler.history_ if 'n_generated' not in entry]
    assert rounds == (['{examples}', template] if valid else ['{examples}', '{examples}'])
    assert discarded == ([] if valid else [{'prompt': template, 'score': None}] * 2)


def test_recall_of_separable_classes():
    """Test that a proxy trained on rows whose classes are apart classifies every held-out row right."""
    sampler = _resample(SEPARABLE_FRAME, SequenceOptimizer(['{examples}']))
    feedback = sampler.prompt_optimizer_.calls[0][1]
    assert feedback['recall'] == pytest.approx(1.0)
    assert feedback['misclassified'] == []


def test_recall_of_overlapping_classes():
    """Test that held-out rows the proxy misses are written as CSV of their values, and lower the recall."""
    sampler = _resample(OVERLAPPING_FRAME, SequenceOptimizer(['{examples}']))
    feedback = sampler.prompt_optimizer_.calls[0][1]
    misclassified = feedback['misclassified']
    assert misclassified
    assert set(misclassified) <= _held_out_lines(OVERLAPPING_FRAME, sampler)
    assert feedback['recall'] == pytest.approx(1 - len(misclassified) / sampler.validation_indices_.size)


def test_round_feedback():
    """Test that the feedback counts the rows, their diversity, and the dropped lines with their reason."""
    tokens = _resample(SEPARABLE_FRAME, SequenceOptimizer(['{examples}'])).tokens_
    row = f'{tokens[0][1]},70,90.00,{tokens[3]["yes"]}'
    dropped = f'{tokens[0][1]},140,90.00,{tokens[3]["yes"]}'
    sampler = _resample(SEPARABLE_FRAME, SequenceOptimizer(['{examples}']), response='\n'.join([row, row, dropped]))
    feedback = sampler.prompt_optimizer_.calls[0][1]
    assert (feedback['n_candidates'], feedback['n_accepted']) == (3, 2)
    assert feedback['diversity'] == pytest.approx(0.5)
    assert feedback['rejected'] == [(dropped, 'value out of range in column age')]


def test_rejections_carry_their_reason():
    """Test that a row dropped as out of range reaches the optimizer prompt as CSV with its reason."""
    tokens = _resample(SEPARABLE_FRAME, SequenceOptimizer(['{examples}'])).tokens_
    dropped = f'{tokens[0][1]},140,90.00,{tokens[3]["yes"]}'
    sampler = _resample(SEPARABLE_FRAME, TextualGradientOptimizer(FixedLLM()), response=dropped)
    assert f'- {dropped} (value out of range in column age)' in sampler.prompt_optimizer_.llm.prompts[0]


def test_optimizer_without_step():
    """Test that an optimizer without `step` is rejected."""
    with pytest.raises(InvalidParameterError, match='step'):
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
