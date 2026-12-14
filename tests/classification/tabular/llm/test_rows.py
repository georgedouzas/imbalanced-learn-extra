"""Test the writing and reading of rows, through the prompts and the history of the LLM tabular oversampler."""

import re

import numpy as np
import pandas as pd
import pytest

from imblearn_extra.classification.tabular.llm import LLMTabularOverSampler

RANDOM_STATE = 0
TOKEN = re.compile(r'^[A-Z0-9]{3}$')
HEADER = 'class,age,income,member'
FRAME = pd.DataFrame(
    {
        'age': [20, 30, 40, 50, 60, 70, 80, 45],
        'income': [0.0, 12.5, 25.25, 50.0, 75.5, 100.0, 10.0, 20.0],
        'member': pd.Categorical(['yes', 'no'] * 4),
    },
)
TARGET = pd.Series([0, 0, 0, 0, 0, 1, 1, 1])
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


class FixedLLM:
    """Return the same response to every prompt, and record the prompts."""

    def __init__(self, response=None):
        self.response = response
        self.prompts = []

    def __call__(self, prompt, n_samples):
        """Record the prompt and return the response."""
        self.prompts.append(prompt)
        return [self.response] if self.response is not None else []


class EchoLLM:
    """Return the rows of the prompt."""

    def __call__(self, prompt, n_samples):
        """Echo the rows of the prompt."""
        lines = prompt.splitlines()
        return ['\n'.join(line for line in lines if line != lines[-1])]


def prompt_rows(prompt):
    """Return the rows of a prompt, without its headers."""
    header = prompt.splitlines()[-1]
    return [line for line in prompt.splitlines() if line and line != header]


def learn_tokens():
    """Return the tokens of the classes and of the member column that the sampler writes."""
    sampler = LLMTabularOverSampler(FixedLLM(), max_rounds=1, random_state=RANDOM_STATE)
    with pytest.warns(UserWarning, match='still missing'):
        sampler.fit_resample(FRAME, TARGET)
    return {'majority': sampler.tokens_[0][0], 'minority': sampler.tokens_[0][1], **sampler.tokens_[3]}


def resample(response):
    """Run one round in which the LLM writes the response, and return the sampler and the resampled data."""
    sampler = LLMTabularOverSampler(FixedLLM(response), max_rounds=1, random_state=RANDOM_STATE)
    with pytest.warns(UserWarning, match='still missing'):
        X_res, _ = sampler.fit_resample(FRAME, TARGET)
    return sampler, X_res


@pytest.mark.parametrize(('values', 'written'), DECIMALS)
def test_numeric_decimals(values, written):
    """Test that numbers are written with the fewest decimals that write every value exactly, at most six."""
    X = np.array([values[0], values[1], values[0], values[1], values[0]]).reshape(-1, 1)
    llm = FixedLLM()
    sampler = LLMTabularOverSampler(llm, n_sets=1, n_examples_per_class=2, max_rounds=1, random_state=RANDOM_STATE)
    with pytest.warns(UserWarning, match='still missing'):
        sampler.fit_resample(X, np.array([0, 0, 0, 1, 1]))
    assert {row.split(',')[1] for row in prompt_rows(llm.prompts[0])} == written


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
    tokens = learn_tokens()
    llm = FixedLLM()
    sampler = LLMTabularOverSampler(llm, max_rounds=1, random_state=RANDOM_STATE)
    with pytest.warns(UserWarning, match='still missing'):
        sampler.fit_resample(FRAME, TARGET)
    labels = [tokens['majority']] * 5 + [tokens['minority']] * 3
    expected = {
        f'{label},{age},{income:.2f},{tokens[member]}'
        for label, (age, income, member) in zip(labels, FRAME.itertuples(index=False), strict=True)
    }
    assert llm.prompts[0].splitlines()[0] == HEADER
    assert set(prompt_rows(llm.prompts[0])) <= expected


def test_write_and_read():
    """Test that written rows read back to the same values."""
    X_res, _ = LLMTabularOverSampler(EchoLLM(), random_state=RANDOM_STATE).fit_resample(FRAME, TARGET)
    real = set(FRAME.itertuples(index=False, name=None))
    assert set(X_res.iloc[len(FRAME) :].itertuples(index=False, name=None)) <= real


@pytest.mark.parametrize(('line', 'reason'), INVALID_LINES)
def test_read_invalid_rows(line, reason):
    """Test that a row with a missing column, a bad number, or an unseen category is dropped with the reason."""
    line = line.format(**learn_tokens())
    sampler, _ = resample(line)
    assert sampler.history_[0]['dropped'] == [(line, reason)]


def test_read_integral_float_as_integer():
    """Test that an integer column accepts an integral value written with decimals and spaces."""
    tokens = learn_tokens()
    sampler, X_res = resample(f'{tokens["minority"]}, 64.0 , 1, {tokens["no"]}')
    assert sampler.history_[0]['dropped'] == []
    assert X_res.iloc[-1].tolist() == [64, 1.0, 'no']


def test_lines_skip_headers_and_blanks():
    """Test that the lines of a response leave out blank lines and repeated headers."""
    tokens = learn_tokens()
    line = f'{tokens["minority"]},40,12.50,{tokens["yes"]}'
    sampler, _ = resample(f'class, age, income, member\n\n{line}\n{HEADER}\n')
    assert sampler.history_[0]['n_generated'] == sampler.history_[0]['n_kept'] == 1
