"""Write rows of mixed-type data as CSV for an LLM, and read generated rows back, as in EPIC."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import csv
import io
import string
from collections.abc import Iterable, Sequence
from numbers import Real
from typing import Any

import numpy as np

from ...._types import Array, FloatArray, ObjectArray

TOKEN_CHARACTERS = list(string.ascii_uppercase + string.digits)
TOKEN_LENGTH = 3
MAX_DECIMALS = 6
CATEGORICAL_DTYPE_KINDS = ('O', 'b', 'U', 'S')
CATEGORICAL_DTYPE_NAMES = ('category', 'string', 'str', 'boolean')


def _is_number(value: object) -> bool:
    """Return whether a value is a real number and not a boolean."""
    return isinstance(value, Real) and not isinstance(value, bool | np.bool_)


def _categorical_dtype(dtype: object) -> bool:
    """Return whether a DataFrame dtype holds categories."""
    return getattr(dtype, 'kind', 'O') in CATEGORICAL_DTYPE_KINDS or str(dtype) in CATEGORICAL_DTYPE_NAMES


def csv_line(fields: list[str]) -> str:
    """Write fields as one CSV line.

    Args:
        fields:
            The fields.

    Returns:
        The CSV line, without a line terminator.

    Examples:
        >>> from imblearn_extra.classification.tabular.llm._rows import csv_line
        >>> csv_line(['1', 'a, b'])
        '1,"a, b"'
    """
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator='').writerow(fields)
    return buffer.getvalue()


def numeric_decimals(values: FloatArray) -> int:
    """Return the fewest decimals, at most six, that write every finite value of a numeric column exactly.

    Args:
        values:
            The values of the column.

    Returns:
        The number of decimals.

    Examples:
        >>> import numpy as np
        >>> from imblearn_extra.classification.tabular.llm._rows import numeric_decimals
        >>> numeric_decimals(np.array([0.5, 1.25, np.nan]))
        2
    """
    values = values[np.isfinite(values)]
    for decimals in range(MAX_DECIMALS):
        if np.allclose(np.round(values, decimals), values, rtol=1e-12, atol=1e-12):
            return decimals
    return MAX_DECIMALS


def column_kinds(X: Array, dtypes: Iterable[Any] | None = None) -> list[str]:
    """Return the kind of each column, `categorical`, `integer`, or `float`.

    A column is categorical when its DataFrame dtype holds categories, objects, strings, or booleans, or, without
    dtypes, when one of its values is not a number. A numeric column is integer when all its finite values are
    integral.

    Args:
        X:
            The data.

        dtypes:
            The dtypes of the DataFrame the data came from, or `None`.

    Returns:
        The kind of each column.

    Examples:
        >>> import numpy as np
        >>> from imblearn_extra.classification.tabular.llm._rows import column_kinds
        >>> column_kinds(np.array([[1, 0.5, 'a'], [2, 1.5, 'b']], dtype=object))
        ['integer', 'float', 'categorical']
    """
    dtype_list = list(dtypes) if dtypes is not None else [None] * X.shape[1]
    kinds = []
    for column, dtype in zip(X.T, dtype_list, strict=True):
        if (dtype is not None and _categorical_dtype(dtype)) or not all(_is_number(value) for value in column):
            kinds.append('categorical')
            continue
        values = column.astype(float)
        finite = values[np.isfinite(values)]
        kinds.append('integer' if np.array_equal(finite, np.round(finite)) else 'float')
    return kinds


def make_tokens(categories: Sequence[Sequence[Any]], random_state: np.random.RandomState) -> list[dict[Any, str]]:
    """Map every category of every categorical column to a distinct random token of uppercase letters and digits.

    Args:
        categories:
            The categories of each categorical column.

        random_state:
            The random number generator.

    Returns:
        A dict from category to token for each column. Tokens differ across columns too.

    Examples:
        >>> import numpy as np
        >>> from imblearn_extra.classification.tabular.llm._rows import make_tokens
        >>> tokens = make_tokens([['t', 'f']], np.random.RandomState(0))
        >>> sorted(tokens[0]), len(set(tokens[0].values()))
        (['f', 't'], 2)
    """
    used: set[str] = set()
    tokens = []
    for column in categories:
        mapping = {}
        for category in column:
            token = ''.join(random_state.choice(TOKEN_CHARACTERS, size=TOKEN_LENGTH))
            while token in used:
                token = ''.join(random_state.choice(TOKEN_CHARACTERS, size=TOKEN_LENGTH))
            used.add(token)
            mapping[category] = token
        tokens.append(mapping)
    return tokens


class RowCodec:
    """Write rows as CSV lines and read generated lines back into validated rows.

    Args:
        columns:
            The column names, the class first.

        kinds:
            The kind of each column, the class first and categorical.

        tokens:
            The token of each category, for each column, `None` for numeric columns.

        decimals:
            The decimals of each numeric column, `None` for categorical columns.

        bounds:
            The lowest and highest accepted value of each numeric column, `None` for categorical columns.
    """

    def __init__(
        self,
        columns: list[str],
        kinds: list[str],
        tokens: list[dict[Any, str] | None],
        decimals: list[int | None],
        bounds: list[tuple[float, float] | None],
    ) -> None:
        self.columns = columns
        self.kinds = kinds
        self.tokens = tokens
        self.decimals = decimals
        self.bounds = bounds
        self.values = [
            None if mapping is None else {token: value for value, token in mapping.items()} for mapping in tokens
        ]
        self.header = csv_line(columns)

    def _write_value(self, index: int, value: object) -> str:
        """Write the value of a column as its token or with the decimals of the column."""
        tokens = self.tokens[index]
        if tokens is not None:
            return tokens[value]
        number = float(value)  # type: ignore[arg-type]
        if not np.isfinite(number):
            return ''
        return f'{number:.{self.decimals[index]}f}'

    def write(self, row: ObjectArray) -> str:
        """Write a row, the class first, as one CSV line.

        Args:
            row:
                The values of the row, the class first.

        Returns:
            The CSV line.
        """
        return csv_line([self._write_value(index, value) for index, value in enumerate(row)])

    def _read_number(self, index: int, field: str) -> tuple[object, str | None]:
        """Read the value of a numeric column, or return the reason it is invalid."""
        name = self.columns[index]
        try:
            number = float(field)
        except ValueError:
            number = np.nan
        low, high = self.bounds[index]  # type: ignore[misc]
        if not np.isfinite(number):
            return None, f'non-numeric value in column {name}'
        if not low <= number <= high:
            return None, f'value out of range in column {name}'
        if self.kinds[index] == 'integer':
            return (int(number), None) if number.is_integer() else (None, f'non-integer value in column {name}')
        return number, None

    def _read_value(self, index: int, field: str) -> tuple[object, str | None]:
        """Read the value of a column, or return the reason it is invalid."""
        values = self.values[index]
        if values is None:
            return self._read_number(index, field)
        if field not in values:
            return None, f'unseen category in column {self.columns[index]}'
        return values[field], None

    def read(self, line: str) -> tuple[list[object] | None, str | None]:
        """Read a generated CSV line into a row, the class first.

        Args:
            line:
                The generated line.

        Returns:
            The row and `None`, or `None` and the reason the line is invalid.
        """
        fields = [field.strip() for field in next(csv.reader([line]), [])]
        if len(fields) != len(self.columns):
            return None, f'{len(fields)} values instead of {len(self.columns)}'
        row = []
        for index, field in enumerate(fields):
            value, reason = self._read_value(index, field)
            if reason is not None:
                return None, reason
            row.append(value)
        return row, None

    def lines(self, response: str) -> list[str]:
        """Return the generated lines of a response, without blank lines and headers.

        Args:
            response:
                The response of the LLM.

        Returns:
            The lines that may hold rows.
        """
        stripped = (line.strip() for line in response.splitlines())
        return [line for line in stripped if line and line.replace(' ', '') != self.header.replace(' ', '')]
