"""Oversample in rounds until every class reaches its sampling strategy."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import warnings
from abc import ABCMeta, abstractmethod
from collections import Counter
from typing import Any, ClassVar

import numpy as np
from imblearn.over_sampling.base import BaseOverSampler

from ..._types import Array, FeatureArray, IntArray
from ...errors import CallBudgetExhaustedError


class BaseIterativeOverSampler(BaseOverSampler, metaclass=ABCMeta):
    """Ask for samples round after round, until no class misses any.

    A subclass implements `_sample_round`, which returns the samples a round accepts, and declares in `_unmet_hint` what
    to change when the rounds stop before the sampling strategy is met.
    """

    _unmet_hint: ClassVar[str]

    @abstractmethod
    def _sample_round(
        self,
        X: FeatureArray,
        y: Array,
        missing: dict[Any, int],
        round_: int,
        random_state: np.random.RandomState,
        round_params: dict[str, Any],
    ) -> tuple[FeatureArray, Array]:
        """Return the samples a round accepts and their classes.

        Args:
            X:
                The original samples.

            y:
                The classes of the original samples.

            missing:
                The number of samples each class still misses, without the classes that miss none.

            round_:
                The number of the round, from zero.

            random_state:
                The random number generator.

            round_params:
                The working data of the subclass, as it passed them to `_refill`.

        Returns:
            The accepted samples, at most as many per class as it misses, and their classes.

        Raises:
            CallBudgetExhaustedError: If no class can get more samples.
        """

    def _refill(
        self,
        X: FeatureArray,
        y: Array,
        missing: dict[Any, int],
        max_rounds: int,
        random_state: np.random.RandomState,
        round_params: dict[str, Any] | None = None,
    ) -> tuple[list[FeatureArray], list[Array]]:
        """Run the rounds, warn when a class is still short, and return the samples and classes of each round."""
        asked = {label: n_samples for label, n_samples in missing.items() if n_samples > 0}
        reached: Counter = Counter()
        X_new, y_new = [], []
        reason = f'{max_rounds} rounds were run'
        for round_ in range(max_rounds):
            missing = {label: n - reached[label] for label, n in asked.items() if n > reached[label]}
            if not missing:
                break
            try:
                X_round, y_round = self._sample_round(X, y, missing, round_, random_state, round_params or {})
            except CallBudgetExhaustedError:
                reason = 'the LLM call budget was spent'
                break
            X_new.append(X_round)
            y_new.append(y_round)
            reached.update(y_round.tolist())
        if any(n_samples > reached[label] for label, n_samples in asked.items()):
            counts = ', '.join(f'{label}: {reached[label]} of {n_samples}' for label, n_samples in asked.items())
            msg = (
                f'The sampling strategy was not met because {reason}. Samples obtained per class: {{{counts}}}. '
                f'{self._unmet_hint}'
            )
            warnings.warn(msg, UserWarning, stacklevel=3)
        return X_new, y_new

    def _hold_out(
        self,
        y: Array,
        validation_size: float | None,
        random_state: np.random.RandomState,
    ) -> dict[Any, IntArray]:
        """Return the indices held out of each class to oversample, at least one and never the whole class."""
        held_out: dict[Any, IntArray] = {}
        if validation_size is None:
            return held_out
        for label, n_samples in self.sampling_strategy_.items():
            indices = np.flatnonzero(y == label)
            n_held_out = min(indices.size - 1, max(1, round(validation_size * indices.size)))
            if n_samples > 0 and n_held_out > 0:
                held_out[label] = np.sort(random_state.permutation(indices)[:n_held_out])
        return held_out
