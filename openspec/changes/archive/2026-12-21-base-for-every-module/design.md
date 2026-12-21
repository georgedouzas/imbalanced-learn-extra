# Design

## Context

The `_base` modules today and the modules beside them that inherit from none of their classes:

| `_base` module | Classes | Modules beside it that inherit from none |
| --- | --- | --- |
| `smote/_base.py` | `BaseSimplicialSMOTE` | `_geometric_smote.py` |
| `clover/_base.py` | `BaseClusterOverSampler`, `BaseDistributor`, `BaseClusterSMOTE` | `_som.py` |
| `generative/models/_base.py` | `BaseGenerator` | `_sampler.py` |
| `generative/llm/_base.py` | `LLMMixin`, `PromptOptimizationMixin` | `_optimizer.py` |
| `generative/_base.py`, `generative/text/_base.py`, `regression/_base.py` | | none |

## Goals / Non-Goals

**Goals:** every module beside or below a `_base` module inherits from it, with as few base classes as the shared
logic allows.

**Non-Goals:** changes to public import paths or to outputs, and new behavior beyond the call budget and cache of the
optimizer.

## Decisions

**A subpackage counts as one unit.** Below a group, such as `generative`, a subpackage meets the rule when one of its
modules inherits from the group base. Requiring it of every module below would make a group base impossible, since
filters and generative models never inherit from an oversampler. The assumption holds for this change and is stated in
the constitution.

**One SMOTE base for the class loop.** `BaseSMOTE` holds the `random_state` and sparse input declarations and a
`_fit_resample` that asks the abstract `_generate_class` for the samples of each class to oversample and stacks them
after the data. `GeometricSMOTE` implements `_generate_class` with its geometric samples and records their parents, and
wraps the loop with its categorical encoding. `BaseSimplicialSMOTE` keeps the simplex selection of its three variants
and implements `_generate_class` with it. A single base for all four was the alternative, but the simplex machinery
would then sit in a class `GeometricSMOTE` inherits without using.

**Split `clover` by method.** `SOM` is a clusterer and inherits from no oversampling base, so it moves to the module of
the samplers built on it. `_kmeans_smote.py` and `_somo.py` stay under 800 lines each, which a merge of `_som.py` into
`_smote.py` would not.

**`BaseGenerator` joins the group base.** Only `generative/models/_generators.py` inherits from it, so a `_base` module
in `models` would leave `_sampler.py` beside it unserved. In `generative/_base.py` every subpackage still inherits from
`BaseIterativeOverSampler`, and `models` also inherits from `BaseGenerator`.

**The optimizer uses `LLMMixin`.** It calls an LLM like the other LLM components, so it takes the same budget and
cache. `template` moves from `LLMMixin` to `PromptOptimizationMixin` and `InterpolationPromptDecoder`, since the
optimizer has two fixed prompts and no template. When the optimizer spends its calls, the optimization stops and the
generation goes on, since a spent optimizer would otherwise end the generation with budget left.

## Risks / Trade-offs

- [A moved loop changes the order of random draws] → the outputs of every sampler are recorded before the change and
  must stay identical.
- [`BaseGenerator` in the group base is used by one subpackage] → it serves the modules below the group, which the
  rule allows, and keeps every base class in a `_base` module.
