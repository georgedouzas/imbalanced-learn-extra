"""Test the writing and reading of rows."""

import numpy as np
import pandas as pd
import pytest

from imblearn_extra.classification.tabular.llm._rows import (
    TOKEN_CHARACTERS,
    TOKEN_LENGTH,
    RowCodec,
    column_kinds,
    make_tokens,
    numeric_decimals,
)

RANDOM_STATE = 0
TOKENS = {'yes': 'A1B', 'no': 'C2D'}
CODEC = RowCodec(
    columns=['class', 'age', 'income', 'member'],
    kinds=['categorical', 'integer', 'float', 'categorical'],
    tokens=[{0: 'K0K', 1: 'K1K'}, None, None, TOKENS],
    decimals=[None, 0, 2, None],
    bounds=[None, (18.0, 90.0), (0.0, 100.0), None],
)


@pytest.mark.parametrize(
    ('values', 'decimals'),
    [([1.0, 2.0], 0), ([0.5, 1.25], 2), ([np.nan, 0.1], 1), ([1 / 3], 6)],
)
def test_numeric_decimals(values, decimals):
    """Test that the decimals are the fewest that write every finite value exactly, at most six."""
    assert numeric_decimals(np.array(values)) == decimals


def test_column_kinds_from_values():
    """Test that columns of numbers are numeric and columns with any other value are categorical."""
    X = np.array([[1, 0.5, 'a', True], [2.0, 1.5, 'b', False]], dtype=object)
    assert column_kinds(X) == ['integer', 'float', 'categorical', 'categorical']


def test_column_kinds_from_dtypes():
    """Test that the dtypes of a DataFrame decide which columns are categorical."""
    frame = pd.DataFrame({'code': pd.Categorical([1, 2]), 'flag': [True, False], 'amount': [1.5, 2.0]})
    X = frame.to_numpy(dtype=object)
    assert column_kinds(X, frame.dtypes) == ['categorical', 'categorical', 'float']


def test_tokens_are_distinct():
    """Test that every category of every column gets its own token of uppercase letters and digits."""
    categories = [list(range(30)), list(range(30))]
    tokens = make_tokens(categories, np.random.RandomState(RANDOM_STATE))
    all_tokens = [token for mapping in tokens for token in mapping.values()]
    assert len(set(all_tokens)) == len(all_tokens)
    assert all(len(token) == TOKEN_LENGTH and set(token) <= set(TOKEN_CHARACTERS) for token in all_tokens)


def test_write_and_read():
    """Test that a written row reads back to the same values."""
    row = np.array([1, 40, 12.5, 'yes'], dtype=object)
    line = CODEC.write(row)
    assert line == 'K1K,40,12.50,A1B'
    assert CODEC.read(line) == ([1, 40, 12.5, 'yes'], None)


@pytest.mark.parametrize(
    ('line', 'reason'),
    [
        ('K1K,40,12.50', '3 values instead of 4'),
        ('K1K,forty,12.50,A1B', 'non-numeric value in column age'),
        ('K1K,40,nan,A1B', 'non-numeric value in column income'),
        ('K1K,40,12.50,ZZZ', 'unseen category in column member'),
        ('K9K,40,12.50,A1B', 'unseen category in column class'),
        ('K1K,95,12.50,A1B', 'value out of range in column age'),
        ('K1K,40.5,12.50,A1B', 'non-integer value in column age'),
    ],
)
def test_invalid_rows(line, reason):
    """Test that a row with a missing column, a bad number, or an unseen category is invalid, with the reason."""
    assert CODEC.read(line) == (None, reason)


def test_integral_float_is_integer():
    """Test that an integer column accepts an integral value written with decimals."""
    assert CODEC.read('K0K, 64.0 , 1, C2D') == ([0, 64, 1.0, 'no'], None)


def test_lines_skip_headers_and_blanks():
    """Test that the lines of a response leave out blank lines and repeated headers."""
    response = 'class, age, income, member\n\nK1K,40,12.50,A1B\nclass,age,income,member\n'
    assert CODEC.lines(response) == ['K1K,40,12.50,A1B']
