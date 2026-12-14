"""Decode a synthetic embedding to text by asking an LLM to blend the texts of its parents."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Sequence
from numbers import Integral
from typing import ClassVar, Self

from joblib import Memory
from sklearn.base import BaseEstimator
from sklearn.utils._param_validation import HasMethods, Interval
from sklearn.utils.validation import check_memory

from ...._prompt_optimization import template_fields
from ...._types import LLM
from ....utils import ask_llm

DEFAULT_TEMPLATE = (
    'Write one new text that blends the texts below, taking from each in proportion to its weight, so that it reads '
    'like a real text of the same kind and copies none of them. Return only the new text.\n\n{parents}'
)


class InterpolationPromptDecoder(BaseEstimator):
    """Decode a synthetic embedding by asking an LLM for a text that blends the texts of its parents.

    `InterpolationGenerator` passes the texts of the real parents of a synthetic point and their interpolation weights.
    The prompt lists each parent with its weight and asks for one text combining them in those proportions. The LLM is
    reached only through the `llm` callable, within the call budget and the cache of the shared runtime.

    Args:
        llm:
            A callable taking a prompt and a number of responses and returning a list of strings. The first response is
            the decoded text.

        template:
            The prompt template, with the single field `{parents}`, which holds one line per parent with its weight. If
            `None`, a default template asking for a blend of the parents.

        max_calls:
            The largest number of LLM calls. If `None`, there is no limit. Responses read from the cache cost no call.

        memory:
            Used to cache the LLM responses, as in scikit-learn's `Pipeline`. By default, no caching is performed. If
            a string is given, it is the path to the caching directory.

    Attributes:
        n_calls_ (int):
            The number of LLM calls made so far.

    Examples:
        >>> from imblearn_extra.classification.text.embedding import InterpolationPromptDecoder
        >>> def llm(prompt, n_samples):
        ...     return ['a fairly good movie']
        >>> decoder = InterpolationPromptDecoder(llm)
        >>> decoder.decode(['a good movie', 'a dull movie'], [0.7, 0.3])
        'a fairly good movie'
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        'llm': [callable],
        'template': [str, None],
        'max_calls': [Interval(Integral, 1, None, closed='left'), None],
        'memory': [None, str, HasMethods(['cache'])],
    }

    def __init__(
        self: Self,
        llm: LLM,
        template: str | None = None,
        max_calls: int | None = None,
        memory: str | Memory | None = None,
    ) -> None:
        self.llm = llm
        self.template = template
        self.max_calls = max_calls
        self.memory = memory

    def prompt(self: Self, parents: Sequence[str], weights: Sequence[float]) -> str:
        """Return the prompt for the parents and their weights.

        Args:
            parents:
                The texts of the parents.

            weights:
                The interpolation weight of each parent.

        Returns:
            The prompt.

        Raises:
            ValueError: If the template does not have the single field `{parents}`.
        """
        template = DEFAULT_TEMPLATE if self.template is None else self.template
        if template_fields(template) != ['parents']:
            error_msg = f'The template must have the single field `{{parents}}`. Got {template!r} instead.'
            raise ValueError(error_msg)
        lines = '\n'.join(f'- (weight {weight:.2f}) {text}' for text, weight in zip(parents, weights, strict=True))
        return template.format(parents=lines)

    def decode(self: Self, parents: Sequence[str], weights: Sequence[float]) -> str:
        """Return a text blending the parents in the proportions of their weights.

        Args:
            parents:
                The texts of the parents.

            weights:
                The interpolation weight of each parent.

        Returns:
            The decoded text, or an empty string when the LLM returns nothing.
        """
        self._validate_params()
        if not hasattr(self, 'n_calls_'):
            self.n_calls_ = 0
            self._n_requests = 0
        responses, self.n_calls_ = ask_llm(
            self.llm,
            self.prompt(parents, weights),
            1,
            self._n_requests,
            check_memory(self.memory),
            self.n_calls_,
            self.max_calls,
        )
        self._n_requests += 1
        return responses[0].strip() if responses else ''
