## 1. Relevance estimator

- [x] 1.1 Replace `box_plot_relevance` in `src/imblearn_extra/regression/_relevance.py` with `BoxPlotRelevance`, with `fit`, `transform`, `median_`, `lower_`, `upper_`, and a doctest
- [x] 1.2 Export `BoxPlotRelevance` from `imblearn_extra.regression` and add it to the API reference
- [x] 1.3 Accept a relevance estimator in `RegressionOverSampler(relevance=...)`: clone it, fit the clone on the target when it is unfitted, and transform, and keep callables and `None`

## 2. Tests

- [x] 2.1 Test `BoxPlotRelevance` in `tests/regression/test_relevance.py`: same relevance as before, fitted control points on a subset, a side without outliers gives `None`, parameter validation, cloning, and the unfitted error. scikit-learn's estimator checks do not apply, because `fit` and `transform` take the target only, as in `LabelEncoder`
- [x] 2.2 Test the sampler in `tests/regression/test_sampler.py`: cross-validation with a `FrozenEstimator`-wrapped relevance on a target with a fold without outliers, and an unfitted relevance left unfitted

## 3. Documentation

- [x] 3.1 Replace the cross-validation workaround in the user guide with `FrozenEstimator(BoxPlotRelevance().fit(y))`, say why the wrapper is needed, and state what leaks
- [x] 3.2 Mention the fitted relevance in the `RegressionOverSampler` docstring
