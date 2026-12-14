"""Check text prompt templates and build the feedback of a round of text generation for the prompt optimizer."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import numpy as np

from ...._types import BoolArray, FloatArray

TEMPLATE_FIELDS = {'label': 'class', 'examples': '- example', 'n_samples': 1}
MIN_NORM = 1e-12


def check_template(template: str) -> bool:
    """Return whether a text prompt template formats with exactly the fields of a prompt and uses each of them.

    Args:
        template:
            The prompt template.

    Returns:
        Whether the template has the fields `{label}`, `{examples}`, and `{n_samples}`, and no other.

    Examples:
        >>> from imblearn_extra.classification.text.generation._optimization import check_template
        >>> check_template('Write {n_samples} texts of {label}, like {examples}')
        True
        >>> check_template('Write texts of {label}')
        False
    """
    try:
        template.format(**TEMPLATE_FIELDS)
    except (KeyError, IndexError, ValueError):
        return False
    return all(f'{{{field}}}' in template for field in TEMPLATE_FIELDS)


def diversity(embeddings: FloatArray) -> float:
    """Return one minus the mean cosine similarity of every pair of embeddings, or zero for fewer than two.

    Args:
        embeddings:
            The embeddings of the accepted texts.

    Returns:
        The diversity of the texts.

    Examples:
        >>> import numpy as np
        >>> from imblearn_extra.classification.text.generation._optimization import diversity
        >>> diversity(np.array([[1.0, 0.0], [0.0, 1.0]]))
        1.0
    """
    if len(embeddings) < 2:  # noqa: PLR2004
        return 0.0
    normalized = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True).clip(MIN_NORM)
    similarities = normalized @ normalized.T
    return float(1 - similarities[np.triu_indices(len(embeddings), k=1)].mean())


def round_feedback(
    label: Hashable,
    round_: int,
    records: Sequence[Mapping[str, Any]],
    held_out_texts: Sequence[str],
    predicted: BoolArray,
    accepted_embeddings: FloatArray,
) -> dict[str, Any]:
    """Return the feedback of a round of text generation for a class.

    Args:
        label:
            The class.

        round_:
            The round.

        records:
            The candidates of the round for the class, each with its `text`, whether it was `accepted`, and the
            `reason` it was rejected, the name of the filter.

        held_out_texts:
            The held-out real texts of the class.

        predicted:
            Whether the proxy classifier assigns each held-out text to the class.

        accepted_embeddings:
            The embeddings of the accepted candidates.

    Returns:
        The feedback, as `TextualGradientOptimizer.step` takes it, with the class and the round.

    Examples:
        >>> import numpy as np
        >>> from imblearn_extra.classification.text.generation._optimization import round_feedback
        >>> records = [{'text': 'a copy', 'accepted': False, 'reason': 'NoveltyFilter'}]
        >>> feedback = round_feedback(1, 0, records, ['a missed text'], np.array([False]), np.empty((0, 2)))
        >>> feedback['recall'], feedback['misclassified'], feedback['rejected']
        (0.0, ['a missed text'], [('a copy', 'NoveltyFilter')])
    """
    return {
        'class': label,
        'round': round_,
        'recall': float(predicted.mean()),
        'misclassified': [str(text) for text, hit in zip(held_out_texts, predicted, strict=True) if not hit],
        'rejected': [(record['text'], record['reason']) for record in records if not record['accepted']],
        'n_candidates': len(records),
        'n_accepted': sum(1 for record in records if record['accepted']),
        'diversity': diversity(accepted_embeddings),
    }
