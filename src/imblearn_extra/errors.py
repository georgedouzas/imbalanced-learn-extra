"""Define the named exceptions of the package."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


class InvalidOutputError(TypeError):
    """A caller-supplied callable or object returned a value of the wrong type or shape."""


class CallBudgetExhaustedError(RuntimeError):
    """The number of LLM calls reached the budget set by `max_calls`."""


class UnsupportedEstimatorError(TypeError):
    """An estimator lacks the methods a component needs, such as staged or incremental probability predictions."""


class NonAppendingSamplerError(ValueError):
    """A wrapped sampler changed or removed original samples, instead of appending synthetic ones after them."""


class MissingMethodError(TypeError):
    """A caller-supplied object lacks a method that the component calls, named in the message."""
