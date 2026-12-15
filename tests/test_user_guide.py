"""Test that the examples of the user guide run and match their output."""

import doctest
import re
from pathlib import Path

USER_GUIDE = Path(__file__).parents[1] / 'docs' / 'overview' / 'user_guide.md'
OPTION_FLAGS = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE
NUMPY_SCALAR = re.compile(r'np\.(?:int|float|bool|str)_?\d*\(([^()]*)\)')


class ScalarOutputChecker(doctest.OutputChecker):
    """Compare outputs with NumPy scalars written as plain values, as NumPy 1 prints them."""

    def check_output(self, want, got, optionflags):
        """Return whether the outputs match once NumPy scalars are written as plain values."""
        return super().check_output(NUMPY_SCALAR.sub(r'\1', want), NUMPY_SCALAR.sub(r'\1', got), optionflags)


def test_user_guide_examples():
    """Test that every example of the user guide runs in order and prints its shown output.

    Each code fence becomes an empty line, which ends the expected output of the example before it and keeps the line
    numbers of the guide in the failure report.
    """
    text = re.sub(r'^```.*$', '', USER_GUIDE.read_text(), flags=re.MULTILINE)
    test = doctest.DocTestParser().get_doctest(text, {}, USER_GUIDE.name, str(USER_GUIDE), 0)
    runner = doctest.DocTestRunner(checker=ScalarOutputChecker(), optionflags=OPTION_FLAGS)
    failures: list[str] = []
    runner.run(test, out=failures.append)
    assert test.examples
    assert runner.failures == 0, ''.join(failures)
