"""Optimize the prompt of an LLM generator against feedback from held-out real data."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from numbers import Integral
from string import Formatter
from typing import Any, ClassVar, Self

from sklearn.base import BaseEstimator
from sklearn.utils._param_validation import Interval

from ._types import LLM
from .errors import MissingMethodError
from .utils import check_strings

GRADIENT_PROMPT = """You are improving a prompt that asks a language model to write new examples of a class, which are \
added to the training data of a classifier.

<PROMPT>
{prompt}
</PROMPT>

The feedback of the last round of generation:

<FEEDBACK>
{feedback}
</FEEDBACK>

Explain concisely what the prompt should change so that the examples it produces help the classifier recognize the \
held-out real examples it missed, and are accepted by the filters. Do not write the new prompt."""

UPDATE_PROMPT = """Rewrite the prompt below following the critique.

<PROMPT>
{prompt}
</PROMPT>

<CRITIQUE>
{critique}
</CRITIQUE>

Keep each of the placeholders {placeholders} exactly once, use no other curly braces, keep the format the prompt \
asks the answers in, and return only the new prompt, without the tags."""


def template_fields(template: str) -> list[str]:
    """Return the named fields of a prompt template, in order of first appearance.

    Args:
        template:
            The prompt template.

    Returns:
        The names of its fields, or an empty list when the template does not parse.

    Examples:
        >>> from imblearn_extra._prompt_optimization import template_fields
        >>> template_fields('Write {n_samples} texts of {label}, like {examples} and {label}.')
        ['n_samples', 'label', 'examples']
    """
    try:
        fields = [field for _, field, _, _ in Formatter().parse(template) if field]
    except ValueError:
        return []
    return list(dict.fromkeys(fields))


def check_optimizer(optimizer: object) -> None:
    """Raise when the prompt optimizer has no `step` method.

    Args:
        optimizer:
            The prompt optimizer.

    Raises:
        MissingMethodError: If the optimizer has no `step` method.

    Examples:
        >>> from imblearn_extra._prompt_optimization import check_optimizer
        >>> check_optimizer(object())
        Traceback (most recent call last):
        ...
        imblearn_extra.errors.MissingMethodError: The prompt optimizer <object ...> has no `step` method...
    """
    if not callable(getattr(optimizer, 'step', None)):
        error_msg = (
            f'The prompt optimizer {optimizer!r} has no `step` method, which takes a prompt and the feedback and '
            'returns a new prompt.'
        )
        raise MissingMethodError(error_msg)


def format_feedback(feedback: Mapping[str, Any], n_examples: int = 5) -> str:
    """Write the feedback of a round of generation as text for a language model.

    Args:
        feedback:
            The feedback, with the `recall` of the class on the held-out real data, the `misclassified` held-out
            examples, the `rejected` candidates with the filter that rejected each, `n_candidates`, `n_accepted`, and
            the `diversity` of the accepted candidates.

        n_examples:
            The largest number of misclassified and of rejected examples written.

    Returns:
        The feedback as text.

    Examples:
        >>> from imblearn_extra._prompt_optimization import format_feedback
        >>> feedback = {'recall': 0.5, 'misclassified': ['a text'], 'rejected': [('a copy', 'NoveltyFilter')],
        ...             'n_candidates': 4, 'n_accepted': 3, 'diversity': 0.25}
        >>> print(format_feedback(feedback))
        Recall of the class on held-out real examples: 0.50
        Accepted 3 of 4 candidates, with a diversity of 0.25.
        Held-out real examples the classifier missed:
        - a text
        Rejected candidates, with the filter that rejected them:
        - a copy (NoveltyFilter)
    """
    lines = [
        f'Recall of the class on held-out real examples: {feedback["recall"]:.2f}',
        (
            f'Accepted {feedback["n_accepted"]} of {feedback["n_candidates"]} candidates, with a diversity of '
            f'{feedback["diversity"]:.2f}.'
        ),
    ]
    if feedback['misclassified']:
        lines.append('Held-out real examples the classifier missed:')
        lines.extend(f'- {example}' for example in feedback['misclassified'][:n_examples])
    if feedback['rejected']:
        lines.append('Rejected candidates, with the filter that rejected them:')
        lines.extend(f'- {example} ({reason})' for example, reason in feedback['rejected'][:n_examples])
    return '\n'.join(lines)


class TextualGradientOptimizer(BaseEstimator):
    """Textual gradient optimizer, which rewrites a prompt from a critique of its feedback.

    It implements the textual gradient descent of TextGrad (Yuksekgonul et al., Nature 2025) on a caller-supplied
    `llm`, without TextGrad. A step makes two calls. The first asks for a critique of the prompt from the feedback of
    a round, the textual gradient. The second asks for the prompt rewritten following the critique, keeping the fields
    it finds in the prompt and the format of the answers, which is the step. The sampler discards a returned prompt
    whose fields differ.

    The `llm` must return each response whole, as one string, since the responses are a critique and a prompt rather
    than one text per line.

    Args:
        llm:
            A callable taking a prompt and a number of responses and returning a list of strings.

        n_examples:
            The largest number of misclassified and of rejected examples written in the feedback.

    Attributes:
        critiques_ (list[str]):
            The critique of every step.

    Examples:
        >>> from imblearn_extra import TextualGradientOptimizer
        >>> def llm(prompt, n_samples):
        ...     if 'Do not write the new prompt' in prompt:
        ...         return ['Ask for specific texts.']
        ...     return ['Write {n_samples} specific texts of {label}, like {examples}']
        >>> optimizer = TextualGradientOptimizer(llm)
        >>> feedback = {'recall': 0.5, 'misclassified': [], 'rejected': [], 'n_candidates': 2, 'n_accepted': 2,
        ...             'diversity': 0.5}
        >>> optimizer.step('Write {n_samples} texts of {label}, like {examples}', feedback)
        'Write {n_samples} specific texts of {label}, like {examples}'
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        'llm': [callable],
        'n_examples': [Interval(Integral, 0, None, closed='left')],
    }

    def __init__(self: Self, llm: LLM, n_examples: int = 5) -> None:
        self.llm = llm
        self.n_examples = n_examples

    def _ask(self: Self, prompt: str) -> str:
        """Return the first response of the LLM, or an empty string."""
        responses = check_strings(self.llm, self.llm(prompt, 1))
        return responses[0].strip() if responses else ''

    def step(self: Self, prompt: str, feedback: Mapping[str, Any]) -> str:
        """Return the prompt rewritten following a critique of its feedback.

        Args:
            prompt:
                The prompt template.

            feedback:
                The feedback of the last round, as `format_feedback` takes it.

        Returns:
            The new prompt, or the prompt unchanged when the LLM returns nothing.
        """
        self._validate_params()
        if not hasattr(self, 'critiques_'):
            self.critiques_: list[str] = []
        critique = self._ask(GRADIENT_PROMPT.format(prompt=prompt, feedback=format_feedback(feedback, self.n_examples)))
        self.critiques_.append(critique)
        if not critique:
            return prompt
        placeholders = ', '.join(f'{{{field}}}' for field in template_fields(prompt))
        new_prompt = self._ask(UPDATE_PROMPT.format(prompt=prompt, critique=critique, placeholders=placeholders))
        for tag in ('<PROMPT>', '</PROMPT>'):
            new_prompt = new_prompt.replace(tag, '')
        return new_prompt.strip() or prompt
