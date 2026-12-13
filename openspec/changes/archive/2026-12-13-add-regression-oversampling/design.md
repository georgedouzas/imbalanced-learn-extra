## Context

imbalanced-learn's `BaseOverSampler.fit_resample` checks the target with `check_target_type` and rejects a continuous
one. The paper extends Geometric SMOTE to regression as SMOTER (Torgo et al., 2013) extends SMOTE: a relevance function
(Ribeiro, 2011) maps each target value to [0, 1], samples with relevance above a threshold are rare, the rare samples
are told apart by the extreme they belong to, and the synthetic target is a distance-weighted average of the targets of
the two instances that generate the sample. `split-package-by-task` makes the task the first level of the package.

## Goals / Non-Goals

**Goals:**

- Any oversampler, of any data type, becomes a regression oversampler through one meta-estimator.
- A faithful implementation of Geometric SMOTE for regression as the paper describes it.

**Non-Goals:**

- Native continuous targets in the classification samplers. They stay classification samplers.
- Undersampling of common target regions, which SMOGN combines with oversampling. It can follow as a separate sampler.
- Multi-output regression targets.

## Decisions

- **One meta-estimator.** `RegressionOverSampler(oversampler)` wraps any oversampler, as `TransformedTargetRegressor`
  wraps any regressor. It is the only regression entry point, so the classification samplers keep one task and no
  regression parameters. It lives in `imblearn_extra.regression` and is exposed from the task surface, since it takes
  any data type.
- **Float targets are continuous.** scikit-learn's `type_of_target` calls a target of whole numbers `'multiclass'`, which
  would pass counts and prices through as class labels. A one-dimensional target of float dtype with more than two
  distinct values is therefore continuous, and any other target holds class labels. A float target with one or two
  values has no rare region, so it is passed through too.
- **Bins as classes.** The wrapper labels each sample normal, or rare of the lower or the upper extreme, as the paper
  differentiates rare samples by the range of the target they belong to, and resamples these bins as classes with a
  clone of the oversampler. A user relevance with more rare regions gives one bin per region of consecutive rare values.
  The normal bin is labeled 0 and the rare bins 1, 2, and so on by increasing target. `bins_` holds the target range of
  each bin.
- **`sampling_strategy` keeps imbalanced-learn's meaning.** With the normal bin as the majority class, `'auto'`, floats,
  and dicts mean what they mean for classes. The default is `None`, as in `ClusterOverSampler`: it means `'auto'` for a
  continuous target and keeps the oversampler's own sampling strategy for class labels. A float is turned into a dict,
  since imbalanced-learn accepts floats for two classes only. The wrapper sets the resulting dict on its clone of the
  oversampler. The paper did not balance fully: its training sets were one third rare, which a float reproduces.
- **Parents when known.** An oversampler that records, for each synthetic sample, the indices of the two input samples
  it comes from in `parents_` and their distances to it in `parent_distances_` gets the paper's and SMOTER's rule: with
  distances `d_1` and `d_2` and targets `y_1` and `y_2`, `y = (d_2 * y_1 + d_1 * y_2) / (d_1 + d_2)`. `GeometricSMOTE`
  records them, measured in the space where it generates, so the encoded space when it has categorical features.
- **A regressor otherwise.** No imbalanced-learn oversampler reports parents, so the target is predicted by `regressor`,
  a scikit-learn regressor fitted on the real samples of the bin, and clipped to the bin's range. The default
  `KNeighborsRegressor(n_neighbors=2, weights='distance')` applies the same formula to the two nearest real samples,
  which are the parents when the sample lies between them, and gives a duplicate the exact target of its original. For
  text, the regressor is a pipeline that embeds the texts first.
- **Geometric SMOTE's selection strategies on bins.** The wrapper passes bins, so `GeometricSMOTE`'s `'majority'`
  strategy picks the nearest sample outside the seed's bin. With the default relevance this is a normal sample, as in
  the paper, unless the opposite extreme is nearer, which the box plot makes unlikely.
- **Relevance as in the paper.** The default is Ribeiro's automatic method: relevance 0 at the median and 1 at and
  beyond the adjacent values of the box plot, with piecewise cubic Hermite interpolation and zero slopes between them,
  for the extremes chosen with `extremes`. With one extreme, the values on the other side of the median get relevance 0.
  As in the `phi.control` function of the UBL R package, a side is extreme only when it has values beyond its adjacent
  value, so a target without outliers has no rare values and is rejected. The default `relevance_threshold` is 0.8, the
  paper's default. Users can pass a callable with `relevance`, since the paper notes the method is independent of the
  relevance function.
- **Benchmark with the paper's protocol, reduced.** Three of the paper's 18 datasets that load from OpenML, concrete,
  machineCPU, and treasury, all with upper extremes and threshold 0.8, its baselines, two repetitions of 5-fold
  cross-validation stratified by rare and normal samples, and its four learners with one setting each from its grids.
  Boston fails to parse with scikit-learn's OpenML loader, and OpenML's stock has no outliers, so its rare values differ
  from the paper's. SMOTER is
  `RegressionOverSampler(SMOTE())` with the default regressor. Root mean squared error is reported overall and on the
  rare samples; the paper's F1 measure for regression needs Ribeiro's utility function and is not ported.

## Risks / Trade-offs

- [The regressor rule is less precise than known parents] → Oversamplers can record parents, as `GeometricSMOTE`
  does, and the documentation states which rule applies.
- [Text prompts name a bin label, not a target range] → The prompt template of `PromptGenerator` can describe the bins.
- [Very small rare bins] → A bin with a single sample cannot be interpolated, so the oversampler's own handling of a
  one-sample class applies, and the documentation names the minimum bin size.
- [The default relevance is computed per training set, so a fold of a target with few outliers can have no rare
  values] → The user guide recommends a relevance function defined once on the whole target, as the paper does and
  as the benchmark does.
- [No rare samples] → The wrapper raises a `ValueError` asking for a lower `relevance_threshold`.

## Benchmark Results

The protocol of the paper, reduced: concrete, machineCPU, and treasury from OpenML, upper extremes at threshold 0.8,
relevance defined once on the whole target, two repetitions of 5-fold cross-validation stratified by rare and normal
samples, a third of each training set made rare (`sampling_strategy=0.5`), linear regression, gradient boosting, SVR
with `C=100` on standardized features and target, and a random forest with 100 trees, `max_features=0.5`, and
`min_samples_split=5`. Geometric SMOTE is reported with its defaults and with the best of the paper's grid of 147
settings per dataset and learner, chosen on the cross-validation scores as in the paper, which favors it.

Mean root mean squared error across the three datasets:

| Learner | None | RU | RO | SMOTER | G-SMOTE default | G-SMOTE tuned |
| --- | --- | --- | --- | --- | --- | --- |
| LR | **27.38** | 30.59 | 28.97 | 28.81 | 29.40 | 28.02 |
| GBR | 20.50 | 23.78 | 21.01 | 20.87 | 21.21 | **19.28** |
| SVR | 29.47 | 31.77 | 29.11 | 29.97 | 23.68 | **22.51** |
| RF | 20.62 | 23.38 | 20.64 | 20.69 | 20.94 | **19.82** |

Mean root mean squared error on the rare samples:

| Learner | None | RU | RO | SMOTER | G-SMOTE default | G-SMOTE tuned |
| --- | --- | --- | --- | --- | --- | --- |
| LR | 50.03 | 51.34 | 49.15 | **48.95** | 55.81 | 50.45 |
| GBR | 44.17 | 46.55 | 44.96 | 44.91 | 46.66 | **42.37** |
| SVR | 65.43 | 63.91 | 63.94 | 66.64 | 52.40 | **48.73** |
| RF | 45.17 | 46.20 | 45.14 | 45.63 | 46.42 | **42.81** |

Tuned Geometric SMOTE for regression has the lowest errors, overall and on the rare samples, with gradient boosting,
SVR, and random forests, in line with the paper; with linear regression, no resampling and SMOTER are best. With its
default hypersphere, Geometric SMOTE generates samples far from both parents and is worse than no resampling for three
of the four learners, so its factors need tuning, as in the paper. The most frequent best setting is the `'majority'`
strategy with `truncation_factor=1.0`. Means across datasets are dominated by machineCPU, whose target has the largest
scale.

