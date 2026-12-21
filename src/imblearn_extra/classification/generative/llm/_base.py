"""Call a caller-supplied LLM within a budget, check its prompt templates, and keep the best of its prompts."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from numbers import Integral
from string import Formatter
from typing import Any, ClassVar, Self

from joblib import Memory
from sklearn.base import clone
from sklearn.utils._param_validation import HasMethods, Interval
from sklearn.utils.validation import check_memory

from ...._types import LLMCallable, PromptOptimizerProtocol
from ....errors import CallBudgetExhaustedError, InvalidOutputError, InvalidTemplateError


def _call(llm: LLMCallable, prompt: str, n_samples: int, request: int) -> list[str]:
    """Call the LLM and check its responses. The request number is part of the cache key only."""
    return check_strings(llm, llm(prompt, n_samples))


def check_strings(producer: object, values: object) -> list[str]:
    """Return the values a caller-supplied object produced, or raise when they are not a list of strings.

    Args:
        producer:
            The object that produced the values, named in the error.

        values:
            The values to check.

    Returns:
        The values.

    Raises:
        InvalidOutputError: If the values are not a list of strings.

    Examples:
        >>> from imblearn_extra.classification.generative.llm import check_strings
        >>> check_strings('llm', ['good movie', 'bad film'])
        ['good movie', 'bad film']
    """
    if isinstance(values, list) and all(isinstance(value, str) for value in values):
        return values
    error_msg = f'{producer!r} must return a list of strings. Got an object of type {type(values).__name__} instead.'
    raise InvalidOutputError(error_msg)


def ask_llm(
    llm: LLMCallable,
    prompt: str,
    n_samples: int,
    request: int,
    memory: Memory,
    n_calls: int,
    max_calls: int | None,
) -> tuple[list[str], int]:
    """Return the responses to a prompt, from the cache when it holds them, and the number of LLM calls so far.

    The cache key is the prompt, the number of samples, and the request number, so a run that makes the same requests
    in the same order reads back the same responses without calling the LLM. A cached response costs no call.

    Args:
        llm:
            A callable taking a prompt and a number of samples and returning a list of strings.

        prompt:
            The prompt.

        n_samples:
            The number of samples asked for.

        request:
            The number of the request within the run.

        memory:
            The joblib memory that caches the responses.

        n_calls:
            The number of LLM calls made so far.

        max_calls:
            The largest number of LLM calls. If `None`, there is no limit.

    Returns:
        The responses and the number of LLM calls made so far, including this one.

    Raises:
        CallBudgetExhaustedError: If the response is not cached and the budget is spent.

    Examples:
        >>> from joblib import Memory
        >>> from imblearn_extra.classification.generative.llm import ask_llm
        >>> def llm(prompt, n_samples):
        ...     return ['a dull plot', 'a weak cast'][:n_samples]
        >>> ask_llm(llm, 'Write two reviews of a bad movie.', 2, 0, Memory(location=None, verbose=0), 0, None)
        (['a dull plot', 'a weak cast'], 1)
    """
    call = memory.cache(_call, ignore=['llm'])
    if call.check_call_in_cache(llm, prompt, n_samples, request):
        return call(llm, prompt, n_samples, request), n_calls
    if max_calls is not None and n_calls >= max_calls:
        error_msg = f'The budget of {max_calls} LLM calls is spent. Increase `max_calls` to generate more.'
        raise CallBudgetExhaustedError(error_msg)
    return call(llm, prompt, n_samples, request), n_calls + 1


def template_fields(template: str) -> list[str]:
    """Return the named fields of a prompt template, in order of first appearance.

    Args:
        template:
            The prompt template.

    Returns:
        The names of its fields, or an empty list when the template does not parse.

    Examples:
        >>> from imblearn_extra.classification.generative.llm import template_fields
        >>> template_fields('Write {n_samples} texts of {label}, like {examples} and {label}.')
        ['n_samples', 'label', 'examples']
    """
    try:
        fields = [field for _, field, _, _ in Formatter().parse(template) if field]
    except ValueError:
        return []
    return list(dict.fromkeys(fields))


def check_template(template: str, fields: Mapping[str, object]) -> None:
    """Raise when the fields of a prompt template are not exactly the given ones.

    Args:
        template:
            The prompt template.

        fields:
            The fields the template must have, each with an example of its value.

    Raises:
        InvalidTemplateError: If the template lacks a field, has another, or cannot be formatted.

    Examples:
        >>> from imblearn_extra.classification.generative.llm import check_template
        >>> check_template('Rows of a churn dataset: {examples}', {'examples': 'a row'})
    """
    try:
        template.format(**fields)
        valid = set(template_fields(template)) == set(fields)
    except (AttributeError, IndexError, KeyError, ValueError):
        valid = False
    if not valid:
        names = ', '.join(f'`{{{field}}}`' for field in fields)
        error_msg = f'The template must have exactly the fields {names}. Got {template!r} instead.'
        raise InvalidTemplateError(error_msg)


class LLMMixin:
    """Call the LLM of an estimator within its budget of calls and through its cache.

    A subclass has the parameters `llm`, `max_calls`, and `memory`, and calls `_start_calls` before the first request.
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        'llm': [callable],
        'max_calls': [Interval(Integral, 1, None, closed='left'), None],
        'memory': [None, str, HasMethods(['cache'])],
    }
    llm: LLMCallable
    max_calls: int | None
    memory: str | Memory | None
    n_calls_: int
    _n_requests: int

    def _start_calls(self: Self) -> None:
        """Reset the number of calls and of requests."""
        self.n_calls_ = 0
        self._n_requests = 0

    def _ask(self: Self, prompt: str, n_samples: int) -> list[str]:
        """Return the responses to a prompt, from the LLM or the cache."""
        memory = check_memory(self.memory)
        request = self._n_requests
        responses, n_calls = ask_llm(self.llm, prompt, n_samples, request, memory, self.n_calls_, self.max_calls)
        self.n_calls_ = n_calls
        self._n_requests += 1
        return responses


class PromptOptimizationMixin(LLMMixin):
    """Keep the best-scoring prompt template of an LLM generator and step its prompt optimizer from it.

    A subclass has the parameters `template`, `prompt_optimizer`, and `n_iterations`, keeps one record per scored
    prompt in `history_`, and declares the fields of its template with an example of each. After each round with
    feedback, the record of the prompt that wrote the round is scored by the recall of the class on held-out real
    data, the best-scoring prompt so far becomes `prompt_`, and, while steps remain, a clone of the optimizer rewrites
    it into the template of the next round. A rewritten template without exactly the declared fields is recorded with
    a score of `None` and discarded.
    """

    _template_fields: ClassVar[Mapping[str, object]]
    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **LLMMixin._parameter_constraints,
        'template': [str, None],
        'prompt_optimizer': [HasMethods(['step']), None],
        'n_iterations': [Interval(Integral, 0, None, closed='left')],
    }
    template: str | None
    prompt_optimizer: PromptOptimizerProtocol | None
    prompt_optimizer_: PromptOptimizerProtocol | None
    n_iterations: int
    prompt_: str
    history_: list[dict[str, Any]]
    _template: str
    _n_steps: int

    def _start_prompts(self: Self, default_template: str) -> None:
        """Check the template, clone the optimizer, and start from the template with no history and no calls."""
        template = default_template if self.template is None else self.template
        check_template(template, self._template_fields)
        self.prompt_optimizer_ = None if self.prompt_optimizer is None else clone(self.prompt_optimizer, safe=False)
        self.prompt_ = template
        self._template = template
        self.history_ = []
        self._n_steps = 0
        self._start_calls()

    def _steps_remain(self: Self) -> bool:
        """Return whether the optimizer has steps left."""
        return self.prompt_optimizer_ is not None and self._n_steps < self.n_iterations

    def _score_round(self: Self, record: dict[str, Any], feedback: Mapping[str, Any]) -> None:
        """Score the record of the prompt that wrote the round, keep the best prompt, and step the optimizer."""
        record['score'] = feedback['recall']
        scored = [entry for entry in self.history_ if entry['score'] is not None]
        self.prompt_ = max(scored, key=lambda entry: entry['score'])['prompt']
        self._template = self.prompt_
        if self.prompt_optimizer_ is None or not self._steps_remain():
            return
        self._n_steps += 1
        try:
            candidate = self.prompt_optimizer_.step(self.prompt_, feedback)
        except CallBudgetExhaustedError:
            self._n_steps = self.n_iterations
            return
        try:
            check_template(candidate, self._template_fields)
        except InvalidTemplateError:
            self.history_.append({'prompt': candidate, 'score': None})
        else:
            self._template = candidate
