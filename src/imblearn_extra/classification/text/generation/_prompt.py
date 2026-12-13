"""Sample texts by prompting a caller-supplied LLM with real examples of a class."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from numbers import Integral
from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt
from joblib import Memory
from sklearn.base import BaseEstimator, _fit_context
from sklearn.utils import Tags, check_random_state
from sklearn.utils._param_validation import HasMethods, Interval
from sklearn.utils.validation import check_is_fitted, check_memory

from ...._types import LLM, RandomStateLike, TargetLike
from ....utils import ask_llm
from ._texts import check_texts

DEFAULT_TEMPLATE = (
    'Write {n_samples} new texts of the class "{label}". Each text must read like the examples below without copying '
    'any of them, and the texts must differ from each other.\n\nExamples:\n{examples}'
)


class PromptGenerator(BaseEstimator):
    """Sample new texts of a class by prompting an LLM with real texts of the class.

    The generator is fitted on the real texts of one class, as `TextOverSampler` does for each class it oversamples.
    Each prompt names the class, shows `n_seed_examples` of the real texts, drawn at random, and asks for at most
    `batch_size` new texts. The LLM is reached only through the `llm` callable, so the caller chooses the model and
    holds the credentials.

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

    Examples:
        >>> from imblearn_extra.classification.text.generation import PromptGenerator
        >>> def llm(prompt, n_samples):
        ...     return [f'a new text {index}' for index in range(n_samples)]
        >>> generator = PromptGenerator(llm=llm, random_state=0)
        >>> generator.fit(['a', 'b'], [1, 1]).sample(2)
        ['a new text 0', 'a new text 1']
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        'llm': [callable],
        'template': [str, None],
        'n_seed_examples': [Interval(Integral, 1, None, closed='left')],
        'batch_size': [Interval(Integral, 1, None, closed='left')],
        'max_calls': [Interval(Integral, 1, None, closed='left'), None],
        'memory': [None, str, HasMethods(['cache'])],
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
        random_state: RandomStateLike = None,
    ) -> None:
        self.llm = llm
        self.template = template
        self.n_seed_examples = n_seed_examples
        self.batch_size = batch_size
        self.max_calls = max_calls
        self.memory = memory
        self.random_state = random_state

    def _prompt(self: Self, n_samples: int) -> str:
        """Build a prompt asking for texts of the fitted classes, with seed examples drawn at random."""
        size = min(self.n_seed_examples, len(self.texts_))
        examples = self.texts_[self.random_state_.choice(len(self.texts_), size=size, replace=False)]
        template = DEFAULT_TEMPLATE if self.template is None else self.template
        return template.format(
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
        self.n_calls_ = 0
        self._n_requests: int = 0
        return self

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
