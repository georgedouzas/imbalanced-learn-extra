## Context

`ClusterOverSampler` already wraps an oversampler and a clusterer through protocols. A generator wrapper follows the
same pattern, so any generator package becomes usable through a thin adapter.

## Goals / Non-Goals

**Goals:**

- A generator-agnostic sampler with two CPU adapters.
- The cGAN oversampler of Douzas and Bacao (2018) in the default install.

**Non-Goals:**

- GPU deep generators such as TabDDPM or TabSyn. synthcity already offers them, and an adapter can be added later on
  the same protocol. A TabPFN-based generator is a possible later adapter as well.

## Decisions

- One generator clone per class for an unconditional generator, since the two adapters are unconditional. A generator
  whose `sample` takes a `y` argument is conditional: the sampler fits it once with the labels and asks it for rows of
  each oversampled class. Detecting the argument keeps one protocol with no extra parameter.
- `ConditionalGAN` is written in NumPy, with backpropagation by hand. The networks are as small as the paper's, a
  single hidden layer each, so a deep learning stack would add an install burden for no speed. It follows the paper:
  ReLU hidden layers, sigmoid outputs, the logistic losses of the vanilla cGAN, Adam with its default rates, no
  dropout, and one discriminator update per generator update. The sigmoid output needs the data in [0, 1], so the
  generator min-max scales the features at fit and inverts the scaling at sample.
- The label enters both networks one-hot, which reduces to the binary label of the paper for two classes and serves
  the overlap class as a third label with no special case.
- The parameters are `noise_dim`, `generator_hidden_units`, `discriminator_hidden_units`, `n_epochs`, `batch_size`,
  `learning_rate`, and `random_state`. The paper tuned the noise dimension and hidden units per dataset and found 2000
  to 10000 epochs and batches of 1/20 to 1/100 of the samples best, so the defaults scale with the data and the
  documentation says to tune them.
- The overlap rule reuses the danger definition of Borderline-SMOTE, so the library has one definition of a sample
  surrounded by another class.
- The memorization threshold is relative to the class, since absolute distances depend on scaling.

## Risks / Trade-offs

- With fewer than about 30 samples a generator memorizes or collapses. The sampler warns below `min_class_size`.
- ForestFlow cost grows with features times noise levels. The documentation gives the cost.
- GAN training is unstable, as the cGAN paper reports. The tests fix the seed and check the distribution of the
  samples, not a converged loss.
- The TabDDPM authors found SMOTE competitive on several datasets, so the documentation presents this sampler for mixed
  types and small-data regimes rather than as a default.
