## Context

The user guide holds 100 doctest examples in Markdown code fences. The test suite runs the doctests of `src` but not
of the guide. Python's doctest parser reads a closing fence right after an output line as part of the expected output,
so a plain `pytest --doctest-glob='*.md'` reports every fenced example with output as failing.

## Goals / Non-Goals

**Goals:**

- Every example of the guide runs and matches its output.
- The test suite fails when an example breaks.

**Non-Goals:**

- Bitwise equality between `ClusterOverSampler(oversampler, clusterer=None)` and the oversampler.

## Decisions

- **Correct the claim, keep the seeding.** Making `clusterer=None` reproduce the oversampler bit for bit would need a
  separate code path that runs the oversampler once on all classes with its own seed, against the requirement that
  each cluster job uses its own seed. The guarantee worth stating is the one that holds: the same counts and class
  order from the same oversampler.
- **A test module that parses the guide with the standard `doctest` module.** It inserts a blank line before each
  closing fence, so the fence ends the expected output, and runs all examples in one namespace, in order, as a reader
  would. It lives in `tests/test_user_guide.py`, next to `test_init.py`, since the guide mirrors no module of `src`. A
  plugin such as `pytest-markdown-docs` would add a test dependency for one file.
- **Same options as the module doctests:** `ELLIPSIS` and `NORMALIZE_WHITESPACE`.

## Risks / Trade-offs

- [Running the guide adds a few seconds to the suite] → It runs once, about two seconds today.
- [Printed reprs depend on scikit-learn and NumPy versions] → The minimum versions already print the forms the guide
  shows; a test failure on a new version is the signal this change wants.
