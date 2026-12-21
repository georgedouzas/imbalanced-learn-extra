"""Rewrite the prompt of an LLM generator of a class from a critique of its feedback."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from numbers import Integral
from typing import Any, ClassVar, Self

from joblib import Memory
from sklearn.base import BaseEstimator
from sklearn.utils._param_validation import Interval

from ...._types import LLMCallable
from ._base import LLMMixin, template_fields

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


def _format_feedback(feedback: Mapping[str, Any], n_examples: int = 5) -> str:
    """Write the feedback of a round of generation as text for a language model."""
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
        lines.append('Rejected candidates, with the reason each was rejected:')
        lines.extend(f'- {example} ({reason})' for example, reason in feedback['rejected'][:n_examples])
    return '\n'.join(lines)


class TextualGradientOptimizer(LLMMixin, BaseEstimator):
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

        max_calls:
            The largest number of LLM calls, two per step. If `None`, there is no limit. When it is spent, `step`
            raises `CallBudgetExhaustedError`, and the generator or sampler that steps the optimizer keeps its best
            prompt so far. They step a clone of the optimizer, so the limit applies to each of their fits.

        memory:
            Used to cache the LLM responses, as in scikit-learn's `Pipeline`. By default, no caching is performed. If
            a string is given, it is the path to the caching directory. Responses read from the cache cost no call.

    Attributes:
        critiques_ (list[str]):
            The critique of every step.

        n_calls_ (int):
            The number of LLM calls made so far.

    Examples:
        >>> from imblearn_extra.classification.generative.llm import TextualGradientOptimizer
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
        **LLMMixin._parameter_constraints,
        'n_examples': [Interval(Integral, 0, None, closed='left')],
    }

    def __init__(
        self: Self,
        llm: LLMCallable,
        n_examples: int = 5,
        max_calls: int | None = None,
        memory: str | Memory | None = None,
    ) -> None:
        self.llm = llm
        self.n_examples = n_examples
        self.max_calls = max_calls
        self.memory = memory

    def _answer(self: Self, prompt: str) -> str:
        """Return the first response of the LLM, or an empty string."""
        responses = self._ask(prompt, 1)
        return responses[0].strip() if responses else ''

    def step(self: Self, prompt: str, feedback: Mapping[str, Any]) -> str:
        """Return the prompt rewritten following a critique of its feedback.

        Args:
            prompt:
                The prompt template.

            feedback:
                The feedback of the last round, with the `recall` of the class on the held-out real data, the
                `misclassified` held-out examples and the `rejected` candidates with the reason each was rejected, all
                rendered as strings by their data type, `n_candidates`, `n_accepted`, and the `diversity` of the
                accepted candidates.

        Returns:
            The new prompt, or the prompt unchanged when the LLM returns nothing.
        """
        self._validate_params()
        if not hasattr(self, 'critiques_'):
            self.critiques_: list[str] = []
            self._start_calls()
        critique = self._answer(
            GRADIENT_PROMPT.format(prompt=prompt, feedback=_format_feedback(feedback, self.n_examples)),
        )
        self.critiques_.append(critique)
        if not critique:
            return prompt
        placeholders = ', '.join(f'{{{field}}}' for field in template_fields(prompt))
        new_prompt = self._answer(UPDATE_PROMPT.format(prompt=prompt, critique=critique, placeholders=placeholders))
        for tag in ('<PROMPT>', '</PROMPT>'):
            new_prompt = new_prompt.replace(tag, '')
        return new_prompt.strip() or prompt
