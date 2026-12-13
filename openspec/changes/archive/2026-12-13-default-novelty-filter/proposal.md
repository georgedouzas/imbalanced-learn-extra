## Why

`TextOverSampler` keeps a candidate by default only when the fidelity, novelty, and support filters all accept it. The
benchmark of `add-text-oversampling` measured the opposite of what the defaults promise: with Claude Haiku as the LLM
and 15 minority texts per split, the default filters lowered the balanced accuracy from 0.887 to 0.836 on SMS Spam and
from 0.600 to 0.500 on 20 Newsgroups, where they rejected almost every candidate.

Two of the filters judge a candidate against the real minority texts alone. The fidelity filter's proxy classifier is
fitted on them, so it accepts only candidates it already recognizes as the class, and the support filter accepts only
candidates inside the spread of the real texts. Both reject the candidates that add the most, and the fewer the real
minority texts, the stronger the effect. The novelty filter does not have this bias: it only rejects near duplicates,
which add nothing a copy of a real text would not.

## What Changes

- `filters=None` uses `NoveltyFilter` alone, instead of `FidelityFilter`, `NoveltyFilter`, and `SupportFilter`.
- `FidelityFilter` and `SupportFilter` stay public and opt in, for LLMs that often ignore the requested class or drift
  off topic.
- The user guide, the docstrings, and the text oversampling example describe the new default and when to add the other
  filters.

## Capabilities

### New Capabilities

### Modified Capabilities

- `text-oversampling`: the default filters are the novelty filter alone.

## Impact

- `src/imblearn_extra/text/generation/_sampler.py`, its docstrings, and the package docstrings.
- `docs/overview/user_guide.md` and `docs/examples/plot_text_oversampling.py`.
- `tests/text/generation/test_sampler.py`.
- Behavior change for users relying on the default filters; pass the three filters to keep the old behavior.
