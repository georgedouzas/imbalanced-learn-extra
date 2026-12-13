## 1. Generators

- [x] 1.1 Replace `PromptGenerator.generate(target_class, n_samples)` with `sample(n_samples)`, naming the fitted classes in the prompt and capping calls per fitted generator

## 2. Filters

- [x] 2.1 Replace `reject` with `predict(X)` returning 1 or -1 on every filter, fit them on a class-membership target, and add `NoveltyFilter.partial_fit(X)` for accepted candidates

## 3. Sampler

- [x] 3.1 Fit one generator clone and one set of filter clones per class, expose `generators_` and `filters_` by class, record the filter class name as the reason, and stop only the class whose budget is spent

## 4. Tests

- [x] 4.1 Update the generator, filter, and sampler tests to the new methods and test every modified scenario

## 5. Documentation

- [x] 5.1 Update the user guide, the docstrings, and the example, and the plans `add-embedding-oversampler` and `add-prompt-optimization`, and re-post them
