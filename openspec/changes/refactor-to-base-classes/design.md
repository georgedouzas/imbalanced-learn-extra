# Design

## Context

See proposal.md for the motivation. The constraints that shape the approach are these:

- The constitution asks for one fact in one place, for helpers in the lowest package that holds all their users, for
  base classes without an underscore, and for base modules that import no sibling.
- Components are scikit-learn estimators, without dataclasses or context objects.
- Tests import public names only, so moving private code changes no test beyond its file.
- imbalanced-learn is the model: `_smote/base.py` holds `BaseSMOTE` and the three samplers closest to it.

## Goals / Non-Goals

**Goals:**

- One implementation of each flow that several classes share, with subclasses that supply only what differs.
- Identical outputs for a fixed seed before and after the change.

**Non-Goals:**

- New algorithms or parameters.
- A change of family packages or public import paths.
- A split of `GeometricSMOTE` into numeric and categorical classes, which would break its constructor.
- Public base classes. The new bases are not re-exported, since no client is expected to subclass them.

## Decisions

### Target modules

| Family | Modules after the change |
|---|---|
| `classification` | `_base.py`: `BaseIterativeOverSampler` |
| `tabular/clover` | `_distribution.py`: `BaseDistributor`, `DensityDistributor` |
| | `_cluster.py`: `BaseClusterOverSampler`, `ClusterOverSampler`, and the cluster functions |
| | `_som.py`: `SOM` |
| | `_smote.py`: `KMeansSMOTE`, `BaseSOMO`, `SOMO`, `GeometricSOMO` |
| `tabular/curation` | `_sampler.py`: `CuratedOverSampler` and the training dynamics |
| `tabular/generative` | `_generators.py` with `BaseGenerator`, and `_sampler.py` |
| `tabular/llm` | `_sampler.py` with the proxy and the feedback, and `_rows.py` |
| `tabular/smote` | `_geometric_smote.py`, and `_simplicial_smote.py` with `BaseSimplicialSMOTE` |
| `text` | `_base.py`: `check_texts`, `embed`, `BaseTextOverSampler`, in place of `_texts.py` |
| `text/llm` | `_base.py`: the calls, `template_fields`, `PromptOptimizationMixin`. `_optimizer.py` |
| `text/generation` | `_sampler.py` with the feedback, `_prompt.py`, and `_filters.py` |
| `text/embedding` | `_sampler.py`, `_generator.py` with the parent recovery, and `_decoder.py` |

`clover`, `curation`, `tabular/llm`, `text/llm`, `text/generation`, and `text/embedding` go from 24 modules to 15. A
module stays separate when it holds a public component of its own or when two siblings use it. `_rows.py` stays, since
reading and writing CSV rows is a concern apart from sampling. The alternative of one module per family was rejected,
since `clover` would pass 1500 lines.

### `BaseClusterOverSampler` is abstract, and `ClusterOverSampler` becomes a sibling

The base holds `fit`, `_fit_resample`, and the sampling inside and between clusters. A subclass implements
`_check_estimators`, which sets `oversampler_`, `clusterer_`, and `distributor_`. `KMeansSMOTE` and `BaseSOMO` inherit
from a class whose `oversampler`, `clusterer`, `distributor`, and `transformer` parameters they do not have, which is
why they override methods only to undo it. `BaseSOMO` resolves `som_estimator`, and its subclasses supply the inner
oversampler and the arguments of the distributor. Keeping the concrete parent would preserve `isinstance`, but it would
also keep the cause of the duplication.

### A pipeline stays a supported `oversampler`

imbalanced-learn's pipeline has `fit_resample` and returns transformed data, so a pipeline inside `ClusterOverSampler`
follows its behavior. It also covers a case `transformer` does not: clusters on the original data with samples generated
in the transformed space. `transformer` does the reverse, so both stay, and the user guide says when to use each.

The base class has a method that maps the data to the space of the oversampler and returns it unchanged.
`ClusterOverSampler` overrides it with the clones of the steps before the oversampler, fitted and exposed as
`pipeline_transformer_`, so the base knows nothing about pipelines. Removing the support was rejected, since it would
take away that case to save a few lines.

### `BaseIterativeOverSampler` runs the rounds

It sits in `classification/_base.py`, the lowest package that holds its tabular and text users. It offers:

- `_refill(X, y, missing, max_rounds, random_state, **round_params)`, which calls `_sample_round` until nothing is
  missing, the rounds run out, or `CallBudgetExhaustedError` is raised. It counts what each round returned and returns
  the new samples, the new labels, and the reason it stopped.
- `_sample_round(X, y, missing, round_, random_state, **round_params)`, abstract, which returns the accepted samples
  and their labels.
- `_warn_short(missing, reason)`, one message with the count reached and asked for per class, ending with a hint that
  is a class constant.
- `_hold_out(y, validation_size, random_state)`, the validation split of the two LLM samplers. Both versions draw the
  same rows today, so one replaces the other without changing an output.

Working data travels as arguments, as `fit_params` do in scikit-learn, so nothing private stays on the fitted sampler.
`GenerativeOverSampler` calls `_refill` once per class, which keeps its order of random draws. `TextOverSampler` keeps
its output grouped by class. Four separate loops were the alternative, and they are what let the warnings and the
template checks drift apart.

### `BaseTextOverSampler` joins the iterative base by multiple inheritance

Both bases derive from `BaseOverSampler`. `TextOverSampler(BaseTextOverSampler, BaseIterativeOverSampler)` takes its
validation and tags from the first and its rounds from the second, and `EmbeddingOverSampler` takes only the first. The
two bases define no method in common.

### `BaseGenerator` is a template

`fit` validates the parameters and the data, sets `random_state_`, and calls the abstract `_fit`. `sample` checks that
the generator is fitted and calls the abstract `_sample`. `ConditionalGAN` overrides only the two public signatures,
since `is_conditional` reads the `y` argument of `sample`. The base is not required of a caller's generator, which still
needs only `fit` and `sample`.

### Components are cloned with `clone(..., safe=False)`

scikit-learn clones estimators and deep-copies other objects the same way for nested parameters. `TextOverSampler`
already treats a decoder and an optimizer so when it clones the generator that holds them. Resetting the counters of the
caller's object was rejected, since it would still change that object.

### Templates are checked in one place

`PromptOptimizationMixin` declares the fields a template needs as a class constant and checks both the first template
and the ones an optimizer returns. `InterpolationPromptDecoder` uses the same function. A wrong first template raises
`InvalidTemplateError`, which derives from `ValueError`, so code that catches `ValueError` still works.

### The round size becomes a public, optional method

`PromptGenerator._round_size` becomes `round_size(n_samples)`. The sampler calls it on a refining generator that has it,
as it does with `refine`. Limiting `sample` itself was rejected, since direct callers would receive fewer texts than
they asked for.

### Constitution 3.2.0

- Modules and Surface gains: logic that two classes share MUST sit in a base class or a mixin, a concrete class MUST
  NOT inherit from another concrete class whose parameters it lacks, and a module that only one sibling uses MUST be
  merged into it unless it holds a public component or a concern of its own.
- The Project Profile states that the new bases are private, and names `classification/_base.py` as the shared module
  of the data types.

## Risks / Trade-offs

- [An output changes for a fixed seed] → Record the outputs of every sampler and generator before the first edit, and
  compare them after each task group. Any difference blocks the group.
- [A caller's decoder or optimizer cannot be deep-copied, for example when it holds a network client] → The same limit
  already applies inside `TextOverSampler`. The user guide says to pass the client through a function, which is not
  copied.
- [The change is large] → The task groups are ordered so that the suite passes after each one, and each is one commit.
- [Breaking changes] → They are listed in the changelog, and the next release is 0.7.0.

## Migration Plan

| Before | After |
|---|---|
| `isinstance(sampler, ClusterOverSampler)` for `KMeansSMOTE`, `SOMO`, `GeometricSOMO` | check the class itself |
| `except MissingMethodError` | `except InvalidParameterError`, from `sklearn.utils._param_validation`, or `ValueError` |
| a `PromptGenerator` template without one of its fields | add the missing field |
