# Design

## Context

See the proposal for the reasons. The users of each shared class decide the groups.

| Shared class | Users |
| --- | --- |
| `BaseIterativeOverSampler` | `models`, `curation`, `llm`, `text` |
| `LLMMixin`, `PromptOptimizationMixin` | `llm`, `text` |
| `BaseTextOverSampler`, `BaseTextGenerator`, `BaseFilter` | `text` |
| `BaseSimplicialSMOTE` | `smote` |
| `BaseClusterOverSampler`, `BaseClusterSMOTE`, `BaseDistributor` | `clover` |

## Goals / Non-Goals

**Goals:** every `_base` module is used by everything beside it, and no family imports against the grouping.

**Non-Goals:** changes to behavior, parameters, or outputs, and aliases for the old paths.

## Decisions

**Group by how samples are generated.** `smote` and `clover` compute the samples they need in one pass. The families of
`generative` can fall short and ask again. Removing only the `tabular` level was the alternative, but it leaves
`BaseIterativeOverSampler` above two families that do not use it.

**`LLMMixin` stays in `llm`.** Only `llm` and `text` use it, so it does not belong to the base of the group. `text`
imports it from the public surface of `llm`, and `llm` imports nothing from `text`.

**`text` is one flat package.** Its two families already share their bases. Each method keeps one module, the
interpolation decoder joins the generator it serves, and `BaseFilter` joins the other text bases.

```text
classification/
  smote/          _base, _geometric_smote, _simplicial_smote
  clover/         _base, _cluster, _distribution, _smote, _som
  generative/     _base
    models/       _base, _generators, _sampler
    curation/     _sampler
    llm/          _base, _optimizer, _sampler
    text/         _base, _embedding, _filters, _interpolation, _prompt, _sampler
```

**No deprecation shims.** The project removed old paths directly in 0.4.0 and 0.5.0, and the user guide maps each path.

## Risks / Trade-offs

- [`EmbeddingOverSampler` works in one pass but sits in `generative.text`] → it shares `BaseTextOverSampler` with
  `TextOverSampler`, and the package as a whole uses the iterative base.
- [Code written for 0.6.0 stops importing] → the migration table lists every path, and the error names the old module.
- [A move changes an output by accident] → the recorded outputs of 113 cases must stay identical.
