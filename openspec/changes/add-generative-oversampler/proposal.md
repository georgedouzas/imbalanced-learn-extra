## Why

Tabular generative models that learn the data distribution can sample minority rows that interpolation cannot reach,
and they handle mixed types and missing values natively. Two recent ones run on a CPU with no deep learning stack:
ForestFlow, or Forest-Diffusion (Jolicoeur-Martineau, Fatras, Kachman, AISTATS 2024, PMLR 238:1288–1296,
<https://proceedings.mlr.press/v238/jolicoeur-martineau24a.html>), and adversarial random forests (Watson, Blesch,
Kapar, Wright, AISTATS 2023, PMLR 206:5357–5375, <https://arxiv.org/abs/2205.09435>). D'souza, M, and Sarawagi (AAAI
2025, <https://arxiv.org/abs/2412.15657>) showed that relabeling the region where the classes overlap as a third class
before fitting a generator improves its minority samples across generators. The generators exist as packages, but none
is usable as an imbalanced-learn sampler, and none applies the overlap class. Earlier, Douzas and Bacao (Expert Systems
with Applications 91, 464–471, 2018, <https://doi.org/10.1016/j.eswa.2017.09.030>) used a conditional generative
adversarial network (cGAN), conditioned on the class label, as an oversampler. On 12 UCI datasets with undersampled
variants and 10 simulated ones, it beat random oversampling, SMOTE, Borderline-SMOTE, ADASYN, and Cluster-SMOTE with
logistic regression, SVM, nearest neighbors, decision trees, and gradient boosting. Its reference code is written for the
2017 TensorFlow API.

## What Changes

- Add `GenerativeOverSampler`, which takes a generator object with `fit(X)` and `sample(n_samples)`, fits a clone per
  minority class, and samples the number of rows the sampling strategy asks for. A conditional generator, with
  `fit(X, y)` and `sample(n_samples, y)`, is fitted once on all classes and sampled per class label.
- Add `ConditionalGAN`, the cGAN of Douzas and Bacao written in NumPy: a generator and a discriminator with one hidden
  layer each, ReLU hidden units, sigmoid outputs, the vanilla logistic losses, and Adam. It extends the binary label of
  the paper to a one-hot label, so it conditions on any number of classes.
- Add the option `overlap_class`, which marks minority and majority samples whose nearest neighbors are mostly of
  another class as an overlap class, fits the generators with that class, and drops the overlap samples from the
  output.
- Add adapters for ForestFlow and adversarial random forests behind the optional extras `forest-diffusion` and `arf`.
- Add a distance-to-closest-record check that rejects synthetic rows closer to a real row than a threshold, against
  memorization.

## Capabilities

### New Capabilities

- `generative-oversampling`: oversampling with class-conditional tabular generative models, including a conditional
  GAN, with the overlap class and a memorization check.

### Modified Capabilities

## Impact

- New family `src/imblearn_extra/classification/tabular/generative/`. Depends on `restructure-by-data-type` for the layout.
- Two optional extras. The default install gains no dependency, since `ConditionalGAN` needs only NumPy.
- The README and the user guide cite the cGAN paper.
- Registers its estimators in the estimator-check harness that `comply-with-estimator-checks` adds, so they pass
  the scikit-learn and imbalanced-learn checks from the start.
