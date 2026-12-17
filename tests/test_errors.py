"""Test the named exceptions of the package."""

import pytest

import imblearn_extra
from imblearn_extra.errors import CallBudgetExhaustedError, InvalidOutputError, InvalidTemplateError

ERRORS = [(InvalidOutputError, TypeError), (CallBudgetExhaustedError, RuntimeError), (InvalidTemplateError, ValueError)]


@pytest.mark.parametrize(('error', 'builtin'), ERRORS)
def test_error_extends_builtin(error, builtin):
    """Test that each error is caught by the built-in exception it extends."""
    with pytest.raises(builtin):
        raise error


@pytest.mark.parametrize('error', [error for error, _ in ERRORS])
def test_error_exported(error):
    """Test that each error is importable from the package."""
    assert getattr(imblearn_extra, error.__name__) is error
