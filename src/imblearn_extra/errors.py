"""Define the named exceptions of the package."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


class InvalidOutputError(TypeError):
    """A caller-supplied callable or object returned a value of the wrong type or shape."""


class CallBudgetExhaustedError(RuntimeError):
    """The number of LLM calls reached the budget set by `max_calls`."""
