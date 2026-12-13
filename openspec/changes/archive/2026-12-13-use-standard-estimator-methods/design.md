## Context

`TextOverSampler` fits one generator and one set of filters on all real texts, and passes the class to each call. That
argument is what forced the custom `generate` and `reject` methods.

## Goals / Non-Goals

**Goals:**

- Generators and filters with the methods of scikit-learn's generative models and outlier detectors.

**Non-Goals:**

- New generators or filters, or a change of what the filters accept.

## Decisions

- **One clone per class.** The sampler clones and fits the generator and the filters once for each class it
  oversamples. This is how class-conditional sampling is done with a scikit-learn generative model, and it removes the
  class argument from every call.
- **Generators fit on the texts of one class.** `fit(X, y)` receives the real texts of the class and their labels, so
  `PromptGenerator` can name the class in its prompt. It names every class in `y`, so it stays a valid estimator when
  fitted on several.
- **Filters fit on all texts with a membership target.** The fidelity filter needs the texts of the other classes, so
  filters get the embeddings of all real texts and a `y` that is true for the texts of the class they judge for. The
  novelty filter ignores `y`, and the support filter keeps the texts where it is true.
- **`predict` returns 1 or -1.** This is the convention of scikit-learn's outlier detectors. The alternative, a boolean
  mask, has no precedent in scikit-learn.
- **Accepted candidates through `partial_fit`.** The novelty filter compares a candidate to the accepted ones too.
  Instead of a third argument, the sampler passes each accepted embedding to `partial_fit` of the filters that have it,
  the scikit-learn method for adding data to a fitted estimator.
- **The filter's class name as the reason.** It replaces the reason string each filter returned, and needs nothing from
  a custom filter.
- **A budget per class.** Each fitted generator holds its own `max_calls`. When one class spends it, the sampler stops
  asking for that class and goes on with the others, instead of stopping every class.

## Risks / Trade-offs

- [Every user of the 0.3.0 API breaks] → The user guide documents the new methods; the release is a minor version
  before 1.0, as for the restructure.
- [`max_calls` now caps each class, so a run can make more calls in total] → The docstring states the cap is per class.
