# Proposal

## Why

A `_base` module is meant to hold what the modules beside it share, but four modules beside a `_base` module inherit
from none of its classes. `GeometricSMOTE` repeats the class loop that `BaseSimplicialSMOTE` holds, `SOM` sits beside
the clustering bases without using them, `GenerativeOverSampler` sits beside a base that only the generators use, and
`TextualGradientOptimizer` calls its LLM without the call budget and cache of `LLMMixin`.

## What Changes

- Every module beside a `_base` module, or in a subpackage below it, defines a class that inherits from a class of that
  `_base` module. A `_base` module holds one base class where one is enough.
- `smote/_base.py` gains `BaseSMOTE`, the loop over the classes to oversample that stacks their samples, and both
  `GeometricSMOTE` and `BaseSimplicialSMOTE` inherit from it.
- `clover/_smote.py` and `clover/_som.py` become `clover/_kmeans_smote.py`, with `KMeansSMOTE`, and `clover/_somo.py`,
  with `SOM`, `SOMO`, and `GeometricSOMO`.
- `BaseGenerator` moves from `generative/models/_base.py` to `generative/_base.py`, and `generative/models/_base.py` is
  removed.
- `TextualGradientOptimizer` inherits from `LLMMixin`, so it gains the parameters `max_calls` and `memory` and the
  attribute `n_calls_`. `LLMMixin` no longer declares `template`, which each of its users declares.
- The constitution states the rule, and a layout test checks it.

No public import path changes, and every output stays the same for fixed seeds.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `package-layout`: a `_base` module serves every module beside or below it.
- `prompt-optimization`: `TextualGradientOptimizer` caps and caches its LLM calls.

## Impact

- The modules of `smote`, `clover`, `generative`, and `generative/llm`, and their tests.
- `TextualGradientOptimizer` takes two new optional parameters, both `None` by default, which keeps its behavior.
- The constitution and the layout test.
