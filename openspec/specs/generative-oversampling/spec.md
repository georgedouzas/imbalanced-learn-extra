# generative-oversampling Specification

## Purpose

Oversample with generative models fitted per class, such as a conditional GAN and forest-based generators.

## Requirements

### Requirement: Per-class generative sampling

`GenerativeOverSampler` SHALL fit a clone of its `generator` on the samples of each class the strategy oversamples and
SHALL append the number of samples the strategy asks for, drawn from that clone.

#### Scenario: Generator protocol

- **WHEN** the generator is any object with `fit(X)` and `sample(n_samples)`
- **THEN** `fit_resample` returns the original samples followed by the generated ones with their class labels

#### Scenario: Missing protocol

- **WHEN** the generator lacks `fit` or `sample`
- **THEN** `InvalidParameterError` is raised, naming `generator` and the methods it must have

#### Scenario: Conditional generator

- **WHEN** the generator's `sample` takes a `y` argument
- **THEN** the sampler fits it once with `fit(X, y)` and draws the rows of each oversampled class with `sample(n, y)`

### Requirement: Conditional GAN

`ConditionalGAN` SHALL be a conditional generator after Douzas and Bacao (2018): a generator and a discriminator with
one hidden layer of ReLU units and a sigmoid output each, conditioned on the one-hot class label, trained with the
logistic GAN losses and Adam, on features min-max scaled to [0, 1]. It SHALL need no dependency beyond the default
install, and its `sample(n_samples, y)` SHALL return rows on the original feature scale.

#### Scenario: Class-conditional samples

- **WHEN** a `ConditionalGAN` is fitted on two well-separated classes and sampled for one of them
- **THEN** the samples lie near that class and within the range of the training features

#### Scenario: Reproducible training

- **WHEN** two `ConditionalGAN` with the same `random_state` are fitted on the same data
- **THEN** they return the same samples

#### Scenario: Usable as an oversampler

- **WHEN** `GenerativeOverSampler(ConditionalGAN())` resamples a binary or multiclass dataset
- **THEN** each oversampled class reaches the size the sampling strategy asks for

### Requirement: Forest generators

`ForestFlow` and `AdversarialRandomForest` SHALL be unconditional generators with `fit(X)` and `sample(n_samples)`,
implemented on scikit-learn with no further dependency. `ForestFlow` SHALL generate by Euler steps of a flow learned by
one regressor per noise level, and `AdversarialRandomForest` SHALL generate from the leaves of an adversarially trained
random forest with a truncated normal per feature.

#### Scenario: Samples within the data

- **WHEN** either generator is fitted on a sample of a class and sampled
- **THEN** the samples lie within the range of the fitted features and near the fitted class

#### Scenario: Reproducible generators

- **WHEN** either generator is fitted twice with the same `random_state`
- **THEN** it returns the same samples

### Requirement: Overlap class

When `overlap_class=True`, the sampler SHALL label as overlap every sample whose `k_neighbors` nearest neighbors are
mostly of another class, SHALL fit the generator of each oversampled class on its samples outside the overlap, and
SHALL return no sample of the overlap label.

#### Scenario: Overlap samples are not generated

- **WHEN** two classes overlap in part of the space and `overlap_class=True`
- **THEN** the synthetic samples of the minority class come from its non-overlapping region

### Requirement: Memorization check

The sampler SHALL reject a synthetic sample whose distance to the closest real sample is below
`min_distance_quantile` of the distances between real samples of its class, and SHALL report the rejected count in
`n_rejected_`.

#### Scenario: Copied rows are rejected

- **WHEN** the generator returns a copy of a real sample
- **THEN** that sample is absent from the output and counted in `n_rejected_`
