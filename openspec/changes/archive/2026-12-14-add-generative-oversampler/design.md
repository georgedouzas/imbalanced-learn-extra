## Context

`ClusterOverSampler` already wraps an oversampler and a clusterer through protocols. A generator wrapper follows the
same pattern, so any generator package becomes usable through a thin adapter.

## Goals / Non-Goals

**Goals:**

- A generator-agnostic sampler with three CPU generators.
- The cGAN oversampler of Douzas and Bacao (2018) in the default install, without a new dependency.

**Non-Goals:**

- Categorical and missing values inside the generators. The generators take numeric features, as the samplers of the
  library do, so categorical features are one-hot encoded before them.

- GPU deep generators such as TabDDPM or TabSyn. synthcity already offers them, and an adapter can be added later on
  the same protocol. A TabPFN-based generator is a possible later adapter as well.

## Decisions

- The generators are implemented in the library, not wrapped. arfpy and ForestDiffusion are young packages, and arfpy
  0.1.1 fails on NumPy 2.4, so their code is a source of ideas only. `AdversarialRandomForest` follows Watson et al.
  and arfpy: a forest separates real rows from rows drawn feature-wise within its leaves until its out-of-bag accuracy
  falls to 0.5 + `delta`, keeping the forest before the last; each leaf then gets its share of the real rows and a
  truncated normal per feature within its box, and sampling draws a leaf and then each feature. A leaf with fewer than
  `min_samples_leaf` real rows is replaced by its nearest ancestor with enough, instead of arfpy's pruning, so no leaf
  copies a single real row, and the leaves at the edge of the forest are bounded by the range of the data, so the
  samples stay within it. `ForestFlow` follows Jolicoeur-Martineau et al. and ForestDiffusion: features scaled to
  [-1, 1], the data duplicated `duplicate_K` times against Gaussian noise, one regressor per noise level fitted from
  the interpolation to the velocity, and Euler steps from noise at sampling, clipped to the data range. Its
  `regressor` defaults to gradient boosting, and is wrapped per feature when it lacks multi-output support.
- One generator clone per class for an unconditional generator, since the two forest generators are unconditional. A generator
  whose `sample` takes a `y` argument is conditional: the sampler fits it once with the labels and asks it for rows of
  each oversampled class. Detecting the argument keeps one protocol with no extra parameter.
- `ConditionalGAN` is written in NumPy, with backpropagation by hand. The networks are as small as the paper's, a
  single hidden layer each, so a deep learning stack would add an install burden for no speed. It follows the paper:
  ReLU hidden layers, sigmoid outputs, the logistic losses of the vanilla cGAN, Adam, no dropout, and one
  discriminator update per generator update. Adam departs from the paper's defaults: with a learning rate of 0.001 and
  a first moment decay of 0.9, the networks oscillated on two Gaussian classes, with the discriminator at its
  equilibrium loss and the samples collapsed off the class means. A learning rate of 0.0002 and a decay of 0.5, as in
  DCGAN, brought the class means within about half a standard deviation over three seeds, with at least 64 hidden
  units. The sigmoid output needs the data in [0, 1], so the
  generator min-max scales the features at fit and inverts the scaling at sample.
- The label enters both networks one-hot, which reduces to the binary label of the paper for two classes and serves
  the overlap class as a third label with no special case.
- The parameters are `noise_dim`, `generator_hidden_units`, `discriminator_hidden_units`, `n_epochs`, `batch_size`,
  `learning_rate`, and `random_state`. The paper tuned the noise dimension and hidden units per dataset and found 2000
  to 10000 epochs and batches of 1/20 to 1/100 of the samples best, so the defaults scale with the data and the
  documentation says to tune them.
- The overlap rule reuses the danger definition of Borderline-SMOTE, so the library has one definition of a sample
  surrounded by another class. The share of neighbors of another class moves to `imblearn_extra.utils`, shared with
  the Simplicial samplers.
- The sampler encodes the labels as integers before a conditional generator sees them, with one more integer for the
  overlap class, so the overlap label never collides with a class label of any dtype.
- The memorization threshold is relative to the class, since absolute distances depend on scaling: the
  `min_distance_quantile` quantile of the distances from each real sample of the class to its nearest other real
  sample of the class. Rejected rows are drawn again, up to ten rounds, and a warning says when a class stays short.

## Risks / Trade-offs

- With fewer than about 30 samples a generator memorizes or collapses. The sampler warns below `min_class_size`.
- ForestFlow fits `n_t` regressors, times the features when the regressor is single-output, on `duplicate_K` times
  the class rows. The documentation gives the cost.
- GAN training is unstable, as the cGAN paper reports. The tests fix the seed and check the distribution of the
  samples, not a converged loss.
- The TabDDPM authors found SMOTE competitive on several datasets, so the documentation presents this sampler for mixed
  types and small-data regimes rather than as a default.

## Measured Results

Five-fold stratified cross-validation, default parameters, on three imbalanced-learn datasets with continuous and
binary features. SMOTENC treats the binary features as categorical. ForestFlow used a multi-output extra-trees
regressor with 50 trees, `n_t=20`, and `duplicate_K=20`, since the default per-feature gradient boosting was too slow
for the run. Balanced accuracy:

| Dataset | Classifier | SMOTENC | ARF | ARF + overlap | cGAN | cGAN + overlap | ForestFlow | ForestFlow + overlap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| abalone | LR | 0.790 | 0.785 | 0.787 | 0.699 | 0.619 | 0.768 | 0.776 |
| abalone | RF | 0.660 | 0.668 | 0.622 | 0.583 | 0.561 | 0.550 | 0.548 |
| sick_euthyroid | LR | 0.884 | 0.910 | 0.890 | 0.771 | 0.854 | 0.660 | 0.647 |
| sick_euthyroid | RF | 0.927 | 0.934 | 0.930 | 0.913 | 0.921 | 0.925 | 0.932 |
| thyroid_sick | LR | 0.845 | 0.855 | 0.874 | 0.808 | 0.771 | 0.626 | 0.699 |
| thyroid_sick | RF | 0.931 | 0.902 | 0.900 | 0.885 | 0.889 | 0.896 | 0.896 |

Mean resampling time per fold: SMOTENC 1.3 s, ARF 1.2 s, ForestFlow 53 s, cGAN 116 s, on a heavily loaded machine.
The adversarial random forest beat SMOTENC in four of six cases, the cGAN in none, so the default generator is the
adversarial random forest rather than the cGAN. The overlap class gave no consistent gain.

