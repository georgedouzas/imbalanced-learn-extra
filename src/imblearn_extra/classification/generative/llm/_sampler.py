"""Oversample mixed-type tabular data by prompting a caller-supplied LLM with class-balanced rows, as in EPIC."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import csv
import io
import string
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from numbers import Integral, Real
from typing import Any, ClassVar, Self

import numpy as np
from imblearn.over_sampling.base import BaseOverSampler
from imblearn.utils import check_target_type
from joblib import Memory
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils import Tags, check_random_state
from sklearn.utils._param_validation import Interval
from sklearn.utils.validation import validate_data

from ...._types import (
    Array,
    BoolArray,
    FeatureArray,
    FeatureLike,
    FloatArray,
    IntArray,
    LLMCallable,
    ObjectArray,
    PromptOptimizerProtocol,
    RandomStateLike,
    TargetLike,
)
from .._base import BaseIterativeOverSampler
from ._base import PromptOptimizationMixin

DEFAULT_TEMPLATE = '{examples}'
TEMPLATE_FIELDS = {'examples': 'a row'}
PROXY_MAX_ITER = 50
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


def _csv_line(fields: list[str]) -> str:
    """Write fields as one CSV line.

    Args:
        fields:
            The fields.

    Returns:
        The CSV line, without a line terminator.
    """
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator='').writerow(fields)
    return buffer.getvalue()


def _numeric_decimals(values: FloatArray) -> int:
    """Return the fewest decimals, at most six, that write every finite value of a numeric column exactly.

    Args:
        values:
            The values of the column.

    Returns:
        The number of decimals.
    """
    values = values[np.isfinite(values)]
    for decimals in range(MAX_DECIMALS):
        if np.allclose(np.round(values, decimals), values, rtol=1e-12, atol=1e-12):
            return decimals
    return MAX_DECIMALS


def _column_kinds(X: Array, dtypes: Iterable[Any] | None = None) -> list[str]:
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


def _make_tokens(categories: Sequence[Sequence[Any]], random_state: np.random.RandomState) -> list[dict[Any, str]]:
    """Map every category of every categorical column to a distinct random token of uppercase letters and digits.

    Args:
        categories:
            The categories of each categorical column.

        random_state:
            The random number generator.

    Returns:
        A dict from category to token for each column. Tokens differ across columns too.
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


def _encode(rows: Array, kinds: list[str], tokens: list[dict[Any, str] | None]) -> Array:
    """Return rows as floats, with each category replaced by its index, for the proxy classifier."""
    columns = []
    for column, kind, mapping in zip(rows.T, kinds, tokens, strict=True):
        if kind == 'categorical' and mapping is not None:
            index = {value: code for code, value in enumerate(mapping)}
            columns.append(np.array([index[value] for value in column], dtype=float))
        else:
            columns.append(column.astype(float))
    return np.column_stack(columns)


def _proxy_hits(train: Array, validation: Array, kinds: list[str], tokens: list[dict[Any, str] | None]) -> BoolArray:
    """Return whether a class-balanced gradient boosting model trained on rows classifies each held-out row right."""
    codes = _encode(train, kinds, tokens)
    proxy = HistGradientBoostingClassifier(
        max_iter=PROXY_MAX_ITER,
        class_weight='balanced',
        categorical_features=np.array(kinds[1:]) == 'categorical',
        random_state=0,
    )
    proxy.fit(codes[:, 1:], codes[:, 0])
    validation_codes = _encode(validation, kinds, tokens)
    return np.asarray(proxy.predict(validation_codes[:, 1:]) == validation_codes[:, 0])


def _round_feedback(
    entry: Mapping[str, Any],
    validation: Array,
    hits: BoolArray,
    new_rows: list[list[object]],
) -> dict[str, Any]:
    """Return the feedback of a round, whose diversity is the share of distinct rows among those kept."""
    return {
        'recall': float(hits.mean()),
        'misclassified': [_csv_line([str(value) for value in row]) for row in validation[~hits]],
        'rejected': list(entry['dropped']),
        'n_candidates': entry['n_generated'],
        'n_accepted': entry['n_kept'],
        'diversity': len({tuple(row) for row in new_rows}) / max(1, len(new_rows)),
    }


class _RowCodec:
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
        self.header = _csv_line(columns)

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
        return _csv_line([self._write_value(index, value) for index, value in enumerate(row)])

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


class LLMTabularOverSampler(PromptOptimizationMixin, BaseIterativeOverSampler):
    r"""Oversample mixed-type tabular data by prompting an LLM with class-balanced rows written as CSV.

    The sampler implements EPIC. Each prompt holds `n_sets` sets of real rows. A set is the CSV header, with the class
    as the first column, followed by `n_examples_per_class` rows of every class, grouped by class, and no row appears
    twice in a prompt. The prompt ends with the header alone, so the model continues the pattern with new rows of every
    class. The values of each categorical column, the class included, are written as distinct random tokens of three
    uppercase letters and digits, and numeric values with the decimals of their column.

    A round is one LLM call. Every generated row is parsed and validated. A row is kept when it has every column, each
    numeric value lies within the observed range of its column widened on each side by `range_tolerance` times the
    range, each integer value is integral, each token is the token of a category of its column, and its class is still
    short of its target. The rounds stop when the targets are met, after `max_rounds`, or when the call budget is spent,
    with a warning when a target is not met. The LLM is reached only through the `llm` callable, so the caller chooses
    the model and holds the credentials, and the rows of the prompts are sent to its provider.

    With a `validation_size`, a share of the real rows of each oversampled class is held out from every prompt. After
    each round, a class-balanced `HistGradientBoostingClassifier` is trained on the other real rows and the rows kept
    so far, and its recall on the held-out rows scores the prompt that wrote the round. With a `prompt_optimizer`
    too, the optimizer rewrites the best-scoring prompt so far for at most `n_iterations` rounds, and afterwards the
    best-scoring prompt writes every round.

    Read more in the [user guide](../../../../overview/user_guide.md#llm-tabular-oversampling).

    Args:
        llm:
            A callable taking a prompt and a number of responses and returning a list of strings. The sampler asks for
            one response per round, and reads every line of every response.

        template:
            The prompt template, with the single field `{examples}`, which holds the sets of rows and the final
            header. A description of the data may precede it. If `None`, the prompt is the sets alone, as in EPIC.

        sampling_strategy:
            The number of rows to generate for each class, as in imbalanced-learn.

        n_sets:
            The number of sets of rows in each prompt.

        n_examples_per_class:
            The number of rows of each class in each set.

        range_tolerance:
            How far beyond the observed range of a numeric column a generated value may lie, as a share of the range.

        max_rounds:
            The largest number of rounds.

        max_calls:
            The largest number of LLM calls. If `None`, there is no limit. Responses read from the cache cost no call.

        memory:
            Used to cache the LLM responses, as in scikit-learn's `Pipeline`. By default, no caching is performed. If
            a string is given, it is the path to the caching directory.

        validation_size:
            The share of the real rows of each oversampled class held out to score the prompts. If `None`, no rows are
            held out and the prompts are not scored.

        prompt_optimizer:
            An object with `step(prompt, feedback)` returning a new prompt, such as
            [`TextualGradientOptimizer`][imblearn_extra.classification.generative.llm.TextualGradientOptimizer]. It is
            used only with a `validation_size`. If `None`, the prompt is fixed. A returned prompt without the single
            field `{examples}` is discarded.

        n_iterations:
            The largest number of optimization steps.

        random_state:
            Control the tokens, the rows of the prompts, and the held-out rows.

            - If int, `random_state` is the seed used by the random number generator.
            - If `RandomState` instance, random_state is the random number generator.
            - If `None`, the random number generator is the `RandomState` instance used by `np.random`.

    Attributes:
        sampling_strategy_ (dict[int, int]):
            Number of rows to generate for each class.

        columns_ (list[str]):
            The column names of the prompts, the class first.

        kinds_ (list[str]):
            The kind of each column, `categorical`, `integer`, or `float`, the class first.

        tokens_ (list[dict | None]):
            The token of each category of each categorical column, the class first, `None` for numeric columns.

        validation_indices_ (numpy.ndarray):
            The indices of the held-out rows.

        prompt_optimizer_ (object):
            The clone of the `prompt_optimizer` that rewrites the prompt, or `None` without one.

        prompt_ (str):
            The best-scoring prompt template, the template itself without scores.

        history_ (list[dict]):
            One dict per round, with the `prompt` template that wrote it, the `n_generated` lines, the `n_kept` rows,
            the `dropped` lines with the reason each was dropped, and the `score` of the prompt, `None` without a
            `validation_size`. A prompt of the optimizer without the single field `{examples}` is recorded as a dict
            with the `prompt` alone and a `score` of `None`, and discarded.

        n_calls_ (int):
            The number of LLM calls made.

        n_features_in_ (int):
            Number of features in the input dataset.

        feature_names_in_ (numpy.ndarray):
            Names of features seen during `fit`. Defined only when `X` has feature names that are all strings.

    Examples:
        >>> import numpy as np
        >>> from imblearn_extra.classification.generative.llm import LLMTabularOverSampler
        >>> X = np.array([[1.5, 'a'], [2.5, 'b'], [3.5, 'a'], [4.5, 'b'], [5.5, 'a'], [0.5, 'b']], dtype=object)
        >>> y = np.array([0, 0, 0, 0, 1, 1])
        >>> def llm(prompt, n_samples):
        ...     sets = prompt.split('class,x0,x1')
        ...     return ['\n'.join(line for line in sets[1].splitlines() if line)]
        >>> sampler = LLMTabularOverSampler(llm, n_sets=1, n_examples_per_class=1, random_state=0)
        >>> X_res, y_res = sampler.fit_resample(X, y)
        >>> np.bincount(y_res).tolist()
        [4, 4]
    """

    _template_fields: ClassVar[Mapping[str, object]] = TEMPLATE_FIELDS
    _unmet_hint: ClassVar[str] = 'Increase `max_rounds` or `max_calls`, or widen `range_tolerance`.'
    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseOverSampler._parameter_constraints,
        **PromptOptimizationMixin._parameter_constraints,
        'n_sets': [Interval(Integral, 1, None, closed='left')],
        'n_examples_per_class': [Interval(Integral, 1, None, closed='left')],
        'range_tolerance': [Interval(Real, 0, None, closed='left')],
        'max_rounds': [Interval(Integral, 1, None, closed='left')],
        'validation_size': [Interval(Real, 0, 1, closed='neither'), None],
    }

    def __init__(
        self: Self,
        llm: LLMCallable,
        template: str | None = None,
        sampling_strategy: dict[int, int] | str | float = 'auto',
        n_sets: int = 4,
        n_examples_per_class: int = 3,
        range_tolerance: float = 0.1,
        max_rounds: int = 50,
        max_calls: int | None = None,
        memory: str | Memory | None = None,
        validation_size: float | None = None,
        prompt_optimizer: PromptOptimizerProtocol | None = None,
        n_iterations: int = 3,
        random_state: RandomStateLike = None,
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.llm = llm
        self.template = template
        self.n_sets = n_sets
        self.n_examples_per_class = n_examples_per_class
        self.range_tolerance = range_tolerance
        self.max_rounds = max_rounds
        self.max_calls = max_calls
        self.memory = memory
        self.validation_size = validation_size
        self.prompt_optimizer = prompt_optimizer
        self.n_iterations = n_iterations
        self.random_state = random_state

    def __sklearn_tags__(self: Self) -> Tags:
        """Declare that the sampler accepts categorical columns written as strings."""
        tags = super().__sklearn_tags__()
        tags.input_tags.string = True
        tags.input_tags.categorical = True
        tags.input_tags.sparse = False
        return tags

    def _check_X_y(self: Self, X: FeatureLike, y: TargetLike) -> tuple[Array, Array, bool]:  # noqa: N802
        """Validate the data, keeping its values and the dtypes of a DataFrame."""
        self._dtypes = getattr(X, 'dtypes', None)
        y, binarize_y = check_target_type(y, indicate_one_vs_all=True)
        X, y = validate_data(self, X=X, y=y, reset=True, dtype=None, ensure_all_finite=True)
        return np.asarray(X), np.asarray(y), binarize_y

    def _codec(self: Self, X: Array, y: Array, random_state: np.random.RandomState) -> _RowCodec:
        """Build the codec of the rows, with the class as the first column."""
        names = getattr(self, 'feature_names_in_', None)
        features = [str(name) for name in names] if names is not None else [f'x{i}' for i in range(X.shape[1])]
        target = 'class'
        while target in features:
            target = f'_{target}'
        self.columns_ = [target, *features]
        self.kinds_ = ['categorical', *_column_kinds(X, self._dtypes)]
        data = np.column_stack([y.astype(object), X.astype(object)])
        categories = [np.unique(data[:, index].astype(str), return_index=True)[1] for index in range(data.shape[1])]
        categorical = [index for index, kind in enumerate(self.kinds_) if kind == 'categorical']
        mappings = _make_tokens([data[np.sort(categories[index]), index] for index in categorical], random_state)
        self.tokens_: list[dict[Any, str] | None] = [None] * len(self.columns_)
        decimals: list[int | None] = [None] * len(self.columns_)
        bounds: list[tuple[float, float] | None] = [None] * len(self.columns_)
        for index, mapping in zip(categorical, mappings, strict=True):
            self.tokens_[index] = mapping
        for index, kind in enumerate(self.kinds_):
            if kind == 'categorical':
                continue
            values = data[:, index].astype(float)
            low, high = np.nanmin(values), np.nanmax(values)
            margin = self.range_tolerance * (high - low)
            bounds[index] = (low - margin, high + margin)
            decimals[index] = 0 if kind == 'integer' else _numeric_decimals(values)
        return _RowCodec(self.columns_, self.kinds_, self.tokens_, decimals, bounds)

    def _prompt(
        self: Self,
        codec: _RowCodec,
        rows: Array,
        y: Array,
        random_state: np.random.RandomState,
    ) -> str:
        """Build an EPIC prompt of sets of class-balanced rows, with no row twice, ending with the header."""
        classes = np.unique(y)
        pools = {label: list(random_state.permutation(np.flatnonzero(y == label))) for label in classes}
        lines = []
        for _ in range(self.n_sets):
            lines.append(codec.header)
            for label in classes:
                pool = pools[label]
                chosen, pools[label] = pool[: self.n_examples_per_class], pool[self.n_examples_per_class :]
                lines.extend(codec.write(rows[index]) for index in chosen)
        lines.append(codec.header)
        return self._template.format(examples='\n'.join(lines))

    def _keep(
        self: Self,
        codec: _RowCodec,
        responses: list[str],
        missing: dict[Any, int],
    ) -> tuple[list[list[object]], dict[str, Any]]:
        """Parse the responses and keep the valid rows of the classes still short of their target."""
        short = Counter(missing)
        kept: list[list[object]] = []
        dropped: list[tuple[str, str]] = []
        lines = [line for response in responses for line in codec.lines(response)]
        for line in lines:
            row, reason = codec.read(line)
            if row is not None and not short[row[0]]:
                reason = f'class {row[0]} needs no more rows'
            if row is None or reason is not None:
                dropped.append((line, str(reason)))
                continue
            short[row[0]] -= 1
            kept.append(row)
        return kept, {'n_generated': len(lines), 'n_kept': len(kept), 'dropped': dropped}

    def _fit_resample(self: Self, X: Array, y: Array) -> tuple[Array, Array]:
        """Generate rows of every class to oversample, round by round."""
        random_state = check_random_state(self.random_state)
        self._start_prompts(DEFAULT_TEMPLATE)
        codec = self._codec(X, y, random_state)
        held_out = np.zeros(y.size, dtype=bool)
        for indices in self._hold_out(y, self.validation_size, random_state).values():
            held_out[indices] = True
        self.validation_indices_: IntArray = np.flatnonzero(held_out)
        X_new, y_new = self._refill(
            X,
            y,
            self.sampling_strategy_,
            self.max_rounds,
            random_state,
            {
                'codec': codec,
                'rows': np.column_stack([y.astype(object), X.astype(object)]),
                'held_out': held_out,
                'kept': [],
            },
        )
        return np.vstack([X, *X_new]), np.hstack([y, *y_new])

    def _sample_round(
        self: Self,
        X: FeatureArray,
        y: Array,
        missing: dict[Any, int],
        round_: int,
        random_state: np.random.RandomState,
        round_params: dict[str, Any],
    ) -> tuple[FeatureArray, Array]:
        """Ask the LLM for rows once, keep the valid ones, and score the prompt on the held-out rows."""
        codec, rows, held_out, kept = (round_params[name] for name in ('codec', 'rows', 'held_out', 'kept'))
        prompt = self._prompt(codec, rows[~held_out], y[~held_out], random_state)
        new_rows, counts = self._keep(codec, self._ask(prompt, 1), missing)
        kept.extend(new_rows)
        entry = {'prompt': self._template, **counts, 'score': None}
        self.history_.append(entry)
        if held_out.any():
            train = np.vstack([rows[~held_out], *([np.array(kept, dtype=object)] if kept else [])])
            hits = _proxy_hits(train, rows[held_out], self.kinds_, self.tokens_)
            self._score_round(entry, _round_feedback(entry, rows[held_out], hits, new_rows))
        generated = np.array(new_rows, dtype=object).reshape(len(new_rows), rows.shape[1])
        return generated[:, 1:].astype(X.dtype), generated[:, 0].astype(y.dtype)
