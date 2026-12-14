"""Optimize the prompt of an LLM generator of a class against feedback from held-out real data, for any data type."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from numbers import Integral
from typing import Any, ClassVar, Self

from sklearn.base import BaseEstimator
from sklearn.utils._param_validation import Interval

from .._types import LLM, PromptOptimizer
from ..errors import MissingMethodError
from ..utils import check_strings, template_fields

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


def check_optimizer(optimizer: object) -> None:
    """Raise when the prompt optimizer has no `step` method.

    Args:
        optimizer:
            The prompt optimizer.

    Raises:
        MissingMethodError: If the optimizer has no `step` method.

    Examples:
        >>> from imblearn_extra.classification._prompt_optimization import check_optimizer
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
            examples and the `rejected` candidates with the reason each was rejected, all rendered as strings by
            their data type, `n_candidates`, `n_accepted`, and the `diversity` of the accepted candidates.

        n_examples:
            The largest number of misclassified and of rejected examples written.

    Returns:
        The feedback as text.

    Examples:
        >>> from imblearn_extra.classification._prompt_optimization import format_feedback
        >>> feedback = {'recall': 0.5, 'misclassified': ['a text'], 'rejected': [('a copy', 'NoveltyFilter')],
        ...             'n_candidates': 4, 'n_accepted': 3, 'diversity': 0.25}
        >>> print(format_feedback(feedback))
        Recall of the class on held-out real examples: 0.50
        Accepted 3 of 4 candidates, with a diversity of 0.25.
        Held-out real examples the classifier missed:
        - a text
        Rejected candidates, with the reason each was rejected:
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
        lines.append('Rejected candidates, with the reason each was rejected:')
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
        >>> from imblearn_extra.classification import TextualGradientOptimizer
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


class PromptOptimizationMixin:
    """Keep the best-scoring prompt template of an LLM generator and step its prompt optimizer from it.

    The generators of every data type share this flow. A subclass has the parameters `prompt_optimizer` and
    `n_iterations`, keeps one record per scored prompt in `history_`, and implements `_check_template`, which tells
    whether a template has the fields of its data type. After each round with feedback, the record of the prompt that
    wrote the round is scored by the recall of the class on held-out real data, the best-scoring prompt so far becomes
    `prompt_`, and, while steps remain, the optimizer rewrites it into the template of the next round. A rewritten
    template that fails the check is recorded with a score of `None` and discarded.
    """

    prompt_optimizer: PromptOptimizer | None
    n_iterations: int
    prompt_: str
    history_: list[dict[str, Any]]
    _template: str
    _n_steps: int

    def _check_template(self: Self, template: str) -> bool:
        """Return whether a template has the fields of the data type."""
        raise NotImplementedError

    def _start_prompts(self: Self, template: str) -> None:
        """Check the optimizer, and start from the template with an empty history."""
        if self.prompt_optimizer is not None:
            check_optimizer(self.prompt_optimizer)
        self.prompt_ = template
        self._template = template
        self.history_ = []
        self._n_steps = 0

    def _steps_remain(self: Self) -> bool:
        """Return whether the optimizer has steps left."""
        return self.prompt_optimizer is not None and self._n_steps < self.n_iterations

    def _score_round(self: Self, record: dict[str, Any], feedback: Mapping[str, Any]) -> None:
        """Score the record of the prompt that wrote the round, keep the best prompt, and step the optimizer."""
        record['score'] = feedback['recall']
        scored = [entry for entry in self.history_ if entry['score'] is not None]
        self.prompt_ = max(scored, key=lambda entry: entry['score'])['prompt']
        self._template = self.prompt_
        if self.prompt_optimizer is None or not self._steps_remain():
            return
        self._n_steps += 1
        candidate = self.prompt_optimizer.step(self.prompt_, feedback)
        if isinstance(candidate, str) and self._check_template(candidate):
            self._template = candidate
        else:
            self.history_.append({'prompt': candidate, 'score': None})
