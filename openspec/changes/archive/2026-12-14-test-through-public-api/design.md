## Context

Eight test files test private helpers directly. The helpers are used by public estimators, so their behavior is
observable through those estimators: the resampled data, the fitted attributes, the warnings, and the prompts and
feedback passed to caller-supplied LLMs and optimizers.

## Goals / Non-Goals

**Goals:**

- Remove every import of a private module from the tests.
- Keep the coverage of every source module.

**Non-Goals:**

- Change any source behavior or public surface.

## Decisions

- **Test through the estimator, not by re-exporting the helper.** A helper made public only for its test grows the
  surface with names no user calls. The alternative, re-exporting the helpers, keeps the tests as they are and is
  rejected for that reason.
- **Use fakes to observe the internals.** A recording LLM or optimizer sees the prompts the row codec writes and the
  feedback each round builds, and a fixed classifier fixes the checkpoints the curation scores come from.
- **A test file follows the module it covers.** The rewritten tests keep their file names, which mirror the source
  modules.

## Risks / Trade-offs

- [A test through an estimator checks less precisely than a test of the helper, such as a gradient check of the
  generative network] → Each rewritten test asserts an outcome that a wrong helper would change, such as a falling
  training loss or a sample inside the simplex of its parents.
