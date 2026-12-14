"""Sample texts by prompting a caller-supplied LLM with real examples of a class."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from numbers import Integral
from typing import Any, ClassVar, Self

import numpy as np
import numpy.typing as npt
from joblib import Memory
from sklearn.base import BaseEstimator, _fit_context
from sklearn.utils import Tags, check_random_state
from sklearn.utils._param_validation import HasMethods, Interval
from sklearn.utils.validation import check_is_fitted, check_memory

from ...._prompt_optimization import check_optimizer
from ...._types import LLM, PromptOptimizer, RandomStateLike, TargetLike
from ....utils import ask_llm
from ._texts import check_texts

TEMPLATE_FIELDS = {'label': 'class', 'examples': '- example', 'n_samples': 1}
DEFAULT_TEMPLATE = (
    'Write {n_samples} new texts of the class "{label}". Each text must read like the examples below without copying '
    'any of them, and the texts must differ from each other.\n\nExamples:\n{examples}'
)


def _formats(template: str) -> bool:
    """Return whether the template formats with exactly the fields of a prompt and uses each of them."""
    try:
        template.format(**TEMPLATE_FIELDS)
    except (KeyError, IndexError, ValueError):
        return False
    return all(f'{{{field}}}' in template for field in TEMPLATE_FIELDS)


class PromptGenerator(BaseEstimator):
    """Sample new texts of a class by prompting an LLM with real texts of the class.

    The generator is fitted on the real texts of one class, as `TextOverSampler` does for each class it oversamples.
    Each prompt names the class, shows `n_seed_examples` of the real texts, drawn at random, and asks for at most
    `batch_size` new texts. The LLM is reached only through the `llm` callable, so the caller chooses the model and
    holds the credentials.

    With a `prompt_optimizer` and a `validation_size` of `TextOverSampler`, the prompt is optimized for the class
    against the feedback of each round, which holds the recall of the class on held-out real texts. The optimizer
    rewrites the best-scoring prompt so far for at most `n_iterations` rounds, each new prompt writes the next round,
    and afterwards the best-scoring prompt writes every round. While steps remain, the sampler asks for one batch per
    round, so that each prompt is scored on a round of its own before the remaining texts are written.

    Args:
        llm:
            A callable taking a prompt and a number of samples and returning a list of strings.

        template:
            The prompt template, with the fields `{label}`, `{examples}`, and `{n_samples}`. The label is the class of
            the fitted texts, or their classes separated by commas. If `None`, a default template asking for varied
            texts of the class.

        n_seed_examples:
            The number of real texts shown in each prompt.

        batch_size:
            The largest number of texts asked for in one prompt.

        max_calls:
            The largest number of LLM calls of the fitted generator. `TextOverSampler` fits one generator per class,
            so the cap applies to each class. If `None`, there is no limit.

        memory:
            Used to cache the LLM responses, as in scikit-learn's `Pipeline`. By default, no caching is performed. If
            a string is given, it is the path to the caching directory. A later run with the same data and
            `random_state` then reads the responses back without calling the LLM.

        prompt_optimizer:
            An object with `step(prompt, feedback)` returning a new prompt, such as
            [`TextualGradientOptimizer`][imblearn_extra.TextualGradientOptimizer]. If `None`, the prompt is fixed. A
            returned prompt that lacks a field of the template, or has another, is discarded.

        n_iterations:
            The largest number of optimization steps.

        random_state:
            Control the choice of the seed examples.

            - If int, `random_state` is the seed used by the random number generator.
            - If `RandomState` instance, random_state is the random number generator.
            - If `None`, `TextOverSampler` seeds it from its own `random_state`.

    Attributes:
        texts_ (numpy.ndarray):
            The real texts.

        classes_ (numpy.ndarray):
            The classes of the real texts.

        random_state_ (np.random.RandomState):
            The random number generator of the seed examples.

        n_calls_ (int):
            The number of LLM calls made so far. Responses read from the cache cost no call.

        prompt_ (str):
            The best-scoring prompt template so far, the template itself before any feedback.

        history_ (list[dict]):
            One dict per round with feedback, holding the `prompt` that wrote the round and its `score`, the recall of
            the class on the held-out real texts. A discarded prompt of the optimizer has a `score` of `None`.

    Examples:
        >>> from imblearn_extra.classification.text.generation import PromptGenerator
        >>> def llm(prompt, n_samples):
        ...     return [f'a new text {index}' for index in range(n_samples)]
        >>> generator = PromptGenerator(llm=llm, random_state=0)
        >>> generator.fit(['a', 'b'], [1, 1]).sample(2)
        ['a new text 0', 'a new text 1']
    """

    _parameter_constraints: ClassVar[dict[str, list[object] | str]] = {
        'llm': [callable],
        'template': [str, None],
        'n_seed_examples': [Interval(Integral, 1, None, closed='left')],
        'batch_size': [Interval(Integral, 1, None, closed='left')],
        'max_calls': [Interval(Integral, 1, None, closed='left'), None],
        'memory': [None, str, HasMethods(['cache'])],
        'prompt_optimizer': 'no_validation',
        'n_iterations': [Interval(Integral, 0, None, closed='left')],
        'random_state': ['random_state'],
    }

    def __init__(
        self: Self,
        llm: LLM,
        template: str | None = None,
        n_seed_examples: int = 5,
        batch_size: int = 10,
        max_calls: int | None = None,
        memory: str | Memory | None = None,
        prompt_optimizer: PromptOptimizer | None = None,
        n_iterations: int = 3,
        random_state: RandomStateLike = None,
    ) -> None:
        self.llm = llm
        self.template = template
        self.n_seed_examples = n_seed_examples
        self.batch_size = batch_size
        self.max_calls = max_calls
        self.memory = memory
        self.prompt_optimizer = prompt_optimizer
        self.n_iterations = n_iterations
        self.random_state = random_state

    def _prompt(self: Self, n_samples: int) -> str:
        """Build a prompt asking for texts of the fitted classes, with seed examples drawn at random."""
        size = min(self.n_seed_examples, len(self.texts_))
        examples = self.texts_[self.random_state_.choice(len(self.texts_), size=size, replace=False)]
        return self._template.format(
            label=', '.join(str(label) for label in self.classes_),
            examples='\n'.join(f'- {example}' for example in examples),
            n_samples=n_samples,
        )

    def __sklearn_tags__(self: Self) -> Tags:
        """Declare that the generator is fitted on a one-dimensional sequence of texts instead of a feature matrix."""
        tags = super().__sklearn_tags__()
        tags.input_tags.two_d_array = False
        tags.input_tags.string = True
        return tags

    def _ask(self: Self, prompt: str, n_samples: int) -> list[str]:
        """Ask the LLM, or the cache, for responses to the prompt."""
        responses, n_calls = ask_llm(
            self.llm,
            prompt,
            n_samples,
            self._n_requests,
            check_memory(self.memory),
            self.n_calls_,
            self.max_calls,
        )
        self.n_calls_: int = n_calls
        self._n_requests += 1
        return responses

    def _budget_spent(self: Self) -> bool:
        """Whether the LLM call budget is spent."""
        return self.max_calls is not None and self.n_calls_ >= self.max_calls

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self: Self, X: npt.ArrayLike, y: TargetLike) -> Self:
        """Store the real texts and their classes.

        Args:
            X:
                The real texts of a class, as a one-dimensional sequence of strings.

            y:
                The class label of each real text.

        Returns:
            The fitted generator.
        """
        self.texts_ = check_texts(X)
        self.classes_ = np.unique(np.asarray(y))
        self.random_state_ = check_random_state(self.random_state)
        if self.prompt_optimizer is not None:
            check_optimizer(self.prompt_optimizer)
        self.n_calls_ = 0
        self._n_requests: int = 0
        self.prompt_ = DEFAULT_TEMPLATE if self.template is None else self.template
        self._template = self.prompt_
        self.history_: list[dict[str, Any]] = []
        self._n_steps = 0
        return self

    def _round_size(self: Self, n_samples: int) -> int:
        """Return how many texts to write in a round with feedback, one batch while optimization steps remain."""
        if self.prompt_optimizer is not None and self._n_steps < self.n_iterations:
            return min(n_samples, self.batch_size)
        return n_samples

    def _refine(self: Self, feedback: Mapping[str, Any]) -> None:
        """Score the prompt that wrote the round, keep the best one, and ask the optimizer for the next."""
        self.history_.append({'prompt': self._template, 'score': feedback['recall']})
        scored = [entry for entry in self.history_ if entry['score'] is not None]
        self.prompt_ = max(scored, key=lambda entry: entry['score'])['prompt']
        self._template = self.prompt_
        if self.prompt_optimizer is None or self._n_steps >= self.n_iterations:
            return
        self._n_steps += 1
        candidate = self.prompt_optimizer.step(self.prompt_, feedback)
        if isinstance(candidate, str) and _formats(candidate):
            self._template = candidate
        else:
            self.history_.append({'prompt': candidate, 'score': None})

    def sample(self: Self, n_samples: int = 1) -> list[str]:
        """Ask the LLM for new texts of the fitted class, in batches of at most `batch_size`.

        Args:
            n_samples:
                The number of texts to ask for.

        Returns:
            The texts the LLM wrote, at most `n_samples`. When the call budget runs out after some texts were written,
            those texts are returned, and the next call raises `CallBudgetExhaustedError`.
        """
        check_is_fitted(self, 'texts_')
        texts: list[str] = []
        while len(texts) < n_samples and not (texts and self._budget_spent()):
            batch_size = min(self.batch_size, n_samples - len(texts))
            batch = self._ask(self._prompt(batch_size), batch_size)
            if not batch:
                break
            texts.extend(batch)
        return texts[:n_samples]
