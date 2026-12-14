"""Oversample mixed-type tabular data by prompting a caller-supplied LLM with class-balanced rows, as in EPIC."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import warnings
from collections.abc import Mapping
from numbers import Integral, Real
from typing import Any, ClassVar, Self

import numpy as np
from imblearn.over_sampling.base import BaseOverSampler
from imblearn.utils import check_target_type
from joblib import Memory
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils import Tags, check_random_state
from sklearn.utils._param_validation import HasMethods, Interval
from sklearn.utils.validation import check_memory, validate_data

from ...._prompt_optimization import check_optimizer, template_fields
from ...._types import LLM, Array, BoolArray, FeatureLike, IntArray, PromptOptimizer, RandomStateLike, TargetLike
from ....errors import CallBudgetExhaustedError
from ....utils import ask_llm
from ._rows import RowCodec, column_kinds, make_tokens, numeric_decimals

DEFAULT_TEMPLATE = '{examples}'
PROXY_MAX_ITER = 50


def _formats(template: str) -> bool:
    """Return whether the template has the single field `{examples}`."""
    return template_fields(template) == ['examples']


def _codes(X: Array, kinds: list[str], tokens: list[dict[Any, str] | None]) -> Array:
    """Return the data as floats, with each category replaced by its index, for the proxy classifier."""
    columns = []
    for column, kind, mapping in zip(X.T, kinds, tokens, strict=True):
        if kind == 'categorical' and mapping is not None:
            index = {value: code for code, value in enumerate(mapping)}
            columns.append(np.array([index[value] for value in column], dtype=float))
        else:
            columns.append(column.astype(float))
    return np.column_stack(columns)


class LLMTabularOverSampler(BaseOverSampler):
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
            [`TextualGradientOptimizer`][imblearn_extra.TextualGradientOptimizer]. It is used only with a
            `validation_size`. If `None`, the prompt is fixed. A returned prompt without the single field
            `{examples}` is discarded.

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

        prompt_ (str):
            The best-scoring prompt template, the template itself without scores.

        history_ (list[dict]):
            One dict per round, with the `prompt` template that wrote it, the `n_generated` lines, the `n_kept` rows,
            the `dropped` lines with the reason each was dropped, and the `score` of the prompt, `None` without a
            `validation_size`.

        n_calls_ (int):
            The number of LLM calls made.

        n_features_in_ (int):
            Number of features in the input dataset.

        feature_names_in_ (numpy.ndarray):
            Names of features seen during `fit`. Defined only when `X` has feature names that are all strings.

    Examples:
        >>> import numpy as np
        >>> from imblearn_extra.classification.tabular.llm import LLMTabularOverSampler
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

    _parameter_constraints: ClassVar[dict[str, list[object] | str]] = {
        **BaseOverSampler._parameter_constraints,
        'llm': [callable],
        'template': [str, None],
        'n_sets': [Interval(Integral, 1, None, closed='left')],
        'n_examples_per_class': [Interval(Integral, 1, None, closed='left')],
        'range_tolerance': [Interval(Real, 0, None, closed='left')],
        'max_rounds': [Interval(Integral, 1, None, closed='left')],
        'max_calls': [Interval(Integral, 1, None, closed='left'), None],
        'memory': [None, str, HasMethods(['cache'])],
        'validation_size': [Interval(Real, 0, 1, closed='neither'), None],
        'prompt_optimizer': 'no_validation',
        'n_iterations': [Interval(Integral, 0, None, closed='left')],
    }

    def __init__(
        self: Self,
        llm: LLM,
        template: str | None = None,
        sampling_strategy: dict[int, int] | str | float = 'auto',
        n_sets: int = 4,
        n_examples_per_class: int = 3,
        range_tolerance: float = 0.1,
        max_rounds: int = 50,
        max_calls: int | None = None,
        memory: str | Memory | None = None,
        validation_size: float | None = None,
        prompt_optimizer: PromptOptimizer | None = None,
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

    def _codec(self: Self, X: Array, y: Array, random_state: np.random.RandomState) -> RowCodec:
        """Build the codec of the rows, with the class as the first column."""
        names = getattr(self, 'feature_names_in_', None)
        features = [str(name) for name in names] if names is not None else [f'x{i}' for i in range(X.shape[1])]
        target = 'class'
        while target in features:
            target = f'_{target}'
        self.columns_ = [target, *features]
        self.kinds_ = ['categorical', *column_kinds(X, self._dtypes)]
        data = np.column_stack([y.astype(object), X.astype(object)])
        categories = [np.unique(data[:, index].astype(str), return_index=True)[1] for index in range(data.shape[1])]
        categorical = [index for index, kind in enumerate(self.kinds_) if kind == 'categorical']
        mappings = make_tokens([data[np.sort(categories[index]), index] for index in categorical], random_state)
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
            decimals[index] = 0 if kind == 'integer' else numeric_decimals(values)
        return RowCodec(self.columns_, self.kinds_, self.tokens_, decimals, bounds)

    def _split(self: Self, y: Array, random_state: np.random.RandomState) -> BoolArray:
        """Hold out real rows of each oversampled class, and return which rows are held out."""
        held_out = np.zeros(y.size, dtype=bool)
        if self.validation_size is not None:
            for label, n_samples in self.sampling_strategy_.items():
                indices = np.flatnonzero(y == label)
                n_held_out = min(max(1, round(self.validation_size * indices.size)), indices.size - 1)
                if n_samples and n_held_out > 0:
                    held_out[random_state.choice(indices, size=n_held_out, replace=False)] = True
        self.validation_indices_: IntArray = np.flatnonzero(held_out)
        return held_out

    def _prompt(self: Self, rows: Array, y: Array, random_state: np.random.RandomState) -> str:
        """Build an EPIC prompt of sets of class-balanced rows, with no row twice, ending with the header."""
        pools = {label: list(random_state.permutation(np.flatnonzero(y == label))) for label in self._classes}
        lines = []
        for _ in range(self.n_sets):
            lines.append(self._row_codec.header)
            for label in self._classes:
                pool = pools[label]
                chosen, pools[label] = pool[: self.n_examples_per_class], pool[self.n_examples_per_class :]
                lines.extend(self._row_codec.write(rows[index]) for index in chosen)
        lines.append(self._row_codec.header)
        return self._template.format(examples='\n'.join(lines))

    def _keep(self: Self, responses: list[str], missing: dict[Any, int]) -> tuple[list[list[object]], dict[str, Any]]:
        """Parse the responses and keep the valid rows of the classes still short of their target."""
        kept: list[list[object]] = []
        dropped: list[tuple[str, str]] = []
        lines = [line for response in responses for line in self._row_codec.lines(response)]
        for line in lines:
            row, reason = self._row_codec.read(line)
            if row is not None and not missing.get(row[0], 0):
                reason = f'class {row[0]} needs no more rows'
            if row is None or reason is not None:
                dropped.append((line, str(reason)))
                continue
            missing[row[0]] -= 1
            kept.append(row)
        return kept, {'n_generated': len(lines), 'n_kept': len(kept), 'dropped': dropped}

    def _score(self: Self, rows: Array, held_out: BoolArray, kept: list[list[object]]) -> tuple[float, list[str]]:
        """Return the recall of a proxy classifier on the held-out rows, and the rows it misclassified."""
        train = rows[~held_out]
        if kept:
            train = np.vstack([train, np.array(kept, dtype=object)])
        codes = _codes(train, self.kinds_, self.tokens_)
        categorical = np.array(self.kinds_[1:]) == 'categorical'
        proxy = HistGradientBoostingClassifier(
            max_iter=PROXY_MAX_ITER,
            class_weight='balanced',
            categorical_features=categorical,
            random_state=0,
        )
        proxy.fit(codes[:, 1:], codes[:, 0])
        validation = rows[held_out]
        validation_codes = _codes(validation, self.kinds_, self.tokens_)
        correct = proxy.predict(validation_codes[:, 1:]) == validation_codes[:, 0]
        misclassified = [', '.join(str(value) for value in row) for row in validation[~correct]]
        return float(correct.mean()), misclassified

    def _refine(self: Self, entry: dict[str, Any], feedback: Mapping[str, Any]) -> None:
        """Score the prompt of the round, keep the best one, and ask the optimizer for the next."""
        entry['score'] = feedback['recall']
        self.prompt_ = max(self.history_, key=lambda past: past['score'])['prompt']
        self._template = self.prompt_
        if self.prompt_optimizer is None or self._n_steps >= self.n_iterations:
            return
        self._n_steps += 1
        candidate = self.prompt_optimizer.step(self.prompt_, feedback)
        if isinstance(candidate, str) and _formats(candidate):
            self._template = candidate

    def _fit_resample(self: Self, X: Array, y: Array) -> tuple[Array, Array]:
        """Generate rows of every class to oversample, round by round."""
        random_state = check_random_state(self.random_state)
        if self.prompt_optimizer is not None:
            check_optimizer(self.prompt_optimizer)
        self.prompt_ = DEFAULT_TEMPLATE if self.template is None else self.template
        if not _formats(self.prompt_):
            error_msg = f'The template must have the single field `{{examples}}`. Got {self.prompt_!r} instead.'
            raise ValueError(error_msg)
        self._template = self.prompt_
        self._row_codec = self._codec(X, y, random_state)
        self._classes = np.unique(y)
        rows = np.column_stack([y.astype(object), X.astype(object)])
        held_out = self._split(y, random_state)
        missing = {label: n_samples for label, n_samples in self.sampling_strategy_.items() if n_samples}
        self.history_: list[dict[str, Any]] = []
        self.n_calls_ = 0
        self._n_steps = 0
        kept: list[list[object]] = []
        memory = check_memory(self.memory)
        for round_ in range(self.max_rounds):
            if not any(missing.values()):
                break
            prompt = self._prompt(rows[~held_out], y[~held_out], random_state)
            try:
                responses, self.n_calls_ = ask_llm(self.llm, prompt, 1, round_, memory, self.n_calls_, self.max_calls)
            except CallBudgetExhaustedError:
                break
            new_rows, entry = self._keep(responses, missing)
            kept.extend(new_rows)
            entry = {'prompt': self._template, **entry, 'score': None}
            self.history_.append(entry)
            if held_out.any():
                recall, misclassified = self._score(rows, held_out, kept)
                feedback = {
                    'recall': recall,
                    'misclassified': misclassified,
                    'rejected': entry['dropped'],
                    'n_candidates': entry['n_generated'],
                    'n_accepted': entry['n_kept'],
                    'diversity': len({tuple(row) for row in new_rows}) / max(1, len(new_rows)),
                }
                self._refine(entry, feedback)
        if any(missing.values()):
            short = {label: count for label, count in missing.items() if count}
            msg = (
                f'The rows still missing for each class are {short} after {len(self.history_)} rounds. Increase '
                '`max_rounds` or `max_calls`, or widen `range_tolerance`.'
            )
            warnings.warn(msg, UserWarning, stacklevel=2)
        if not kept:
            return X, y
        generated = np.array(kept, dtype=object)
        X_new = generated[:, 1:].astype(X.dtype)
        y_new = generated[:, 0].astype(y.dtype)
        return np.vstack([X, X_new]), np.hstack([y, y_new])
