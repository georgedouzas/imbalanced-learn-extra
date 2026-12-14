"""Keep the best prompt of an LLM generator of a class and step its prompt optimizer from it."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from typing import Any, Self

from ...._types import PromptOptimizer
from ....errors import MissingMethodError


def _check_optimizer(optimizer: object) -> None:
    """Raise when the prompt optimizer has no `step` method."""
    if not callable(getattr(optimizer, 'step', None)):
        error_msg = (
            f'The prompt optimizer {optimizer!r} has no `step` method, which takes a prompt and the feedback and '
            'returns a new prompt.'
        )
        raise MissingMethodError(error_msg)


class PromptOptimizationMixin:
    """Keep the best-scoring prompt template of an LLM generator and step its prompt optimizer from it.

    A subclass has the parameters `prompt_optimizer` and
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
            _check_optimizer(self.prompt_optimizer)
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
