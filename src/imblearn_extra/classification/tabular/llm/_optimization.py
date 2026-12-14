"""Check tabular prompt templates and build the feedback of a round of row generation for the prompt optimizer."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from ...._types import Array, BoolArray
from ...text.llm import template_fields
from ._rows import csv_line

PROXY_MAX_ITER = 50


def check_template(template: str) -> bool:
    r"""Return whether a tabular prompt template has the single field `{examples}`.

    Args:
        template:
            The prompt template.

    Returns:
        Whether `{examples}` is its only field.

    Examples:
        >>> from imblearn_extra.classification.tabular.llm._optimization import check_template
        >>> check_template('Rows of a churn dataset.\n{examples}'), check_template('{examples} {label}')
        (True, False)
    """
    return template_fields(template) == ['examples']


def encode(rows: Array, kinds: list[str], tokens: list[dict[Any, str] | None]) -> Array:
    """Return rows as floats, with each category replaced by its index, for the proxy classifier.

    Args:
        rows:
            The rows, the class first.

        kinds:
            The kind of each column, the class first.

        tokens:
            The token of each category of each categorical column, `None` for numeric columns.

    Returns:
        The encoded rows.

    Examples:
        >>> import numpy as np
        >>> from imblearn_extra.classification.tabular.llm._optimization import encode
        >>> rows = np.array([[0, 1.5, 'a'], [1, 2.5, 'b']], dtype=object)
        >>> encode(rows, ['categorical', 'float', 'categorical'], [{0: 'T0', 1: 'T1'}, None, {'a': 'A', 'b': 'B'}])
        array([[0. , 1.5, 0. ],
               [1. , 2.5, 1. ]])
    """
    columns = []
    for column, kind, mapping in zip(rows.T, kinds, tokens, strict=True):
        if kind == 'categorical' and mapping is not None:
            index = {value: code for code, value in enumerate(mapping)}
            columns.append(np.array([index[value] for value in column], dtype=float))
        else:
            columns.append(column.astype(float))
    return np.column_stack(columns)


def proxy_hits(train: Array, validation: Array, kinds: list[str], tokens: list[dict[Any, str] | None]) -> BoolArray:
    """Return whether a class-balanced gradient boosting model trained on rows classifies each held-out row right.

    Args:
        train:
            The real rows that are not held out and the rows kept so far, the class first.

        validation:
            The held-out rows, the class first.

        kinds:
            The kind of each column, the class first.

        tokens:
            The token of each category of each categorical column, `None` for numeric columns.

    Returns:
        Whether each held-out row is classified right.
    """
    codes = encode(train, kinds, tokens)
    proxy = HistGradientBoostingClassifier(
        max_iter=PROXY_MAX_ITER,
        class_weight='balanced',
        categorical_features=np.array(kinds[1:]) == 'categorical',
        random_state=0,
    )
    proxy.fit(codes[:, 1:], codes[:, 0])
    validation_codes = encode(validation, kinds, tokens)
    return np.asarray(proxy.predict(validation_codes[:, 1:]) == validation_codes[:, 0])


def round_feedback(
    entry: Mapping[str, Any],
    validation: Array,
    hits: BoolArray,
    new_rows: list[list[object]],
) -> dict[str, Any]:
    """Return the feedback of a round of row generation.

    Args:
        entry:
            The history entry of the round, with `n_generated`, `n_kept`, and the `dropped` lines with their reason.

        validation:
            The held-out rows, the class first.

        hits:
            Whether the proxy classifier classifies each held-out row right.

        new_rows:
            The rows kept in the round.

    Returns:
        The feedback, as `TextualGradientOptimizer.step` takes it. Misclassified rows are written as CSV of their
        values, and rejected rows as the lines the model wrote, with the reason each was dropped. The diversity is the
        share of distinct rows among those kept.

    Examples:
        >>> import numpy as np
        >>> from imblearn_extra.classification.tabular.llm._optimization import round_feedback
        >>> entry = {'n_generated': 2, 'n_kept': 1, 'dropped': [('K1K,140,A1B', 'value out of range in column age')]}
        >>> validation = np.array([[1, 40, 'yes']], dtype=object)
        >>> feedback = round_feedback(entry, validation, np.array([False]), [[1, 41, 'no']])
        >>> feedback['misclassified'], feedback['rejected']
        (['1,40,yes'], [('K1K,140,A1B', 'value out of range in column age')])
    """
    return {
        'recall': float(hits.mean()),
        'misclassified': [csv_line([str(value) for value in row]) for row in validation[~hits]],
        'rejected': list(entry['dropped']),
        'n_candidates': entry['n_generated'],
        'n_accepted': entry['n_kept'],
        'diversity': len({tuple(row) for row in new_rows}) / max(1, len(new_rows)),
    }
