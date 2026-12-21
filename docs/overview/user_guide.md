[scikit-learn]: <http://scikit-learn.org/stable/>
[imbalanced-learn]: <http://imbalanced-learn.org/stable/>
[BorderlineSMOTE]: <https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.BorderlineSMOTE.html>
[SMOTE]: <https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html>
[SMOTENC]: <https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html>
[KMeans]:  <https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html>
[DBSCAN]:  <https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html>

# User guide

`imbalanced-learn-extra` is a Python package that extends [imbalanced-learn]. It implements algorithms that are not included in
[imbalanced-learn] due to their novelty or lower citation number. The current version includes the following:

- A general interface for clustering-based oversampling algorithms that introduces the `ClusterOverSampler` class, while
  `KMeansSMOTE`, `SOMO` and `GeometricSOMO` classes are provided for convinience. The distribution of the generated samples to the
  clusters is controled by the `distributor` parameter with `DensityDistributor` being an example of distribution that is based on
  the density of the clusters.

- The Geometric SMOTE algorithm as a geometrically enhanced drop-in replacement for SMOTE, that handles numerical as well as
categorical features.

- Simplicial SMOTE with `SimplicialSMOTE`, `SimplicialBorderlineSMOTE`, and `SimplicialADASYN`, which generate samples
  inside the simplices of the minority neighborhood graph.

- Generative oversampling with `GenerativeOverSampler`, which draws the samples of each class from a generative model.

- Curated oversampling with `CuratedOverSampler`, which keeps only the synthetic samples of any oversampler that the
  real data supports.

- LLM tabular oversampling with `LLMTabularOverSampler`, which prompts an LLM with class-balanced rows written as CSV,
  after EPIC.

- Text oversampling with `TextOverSampler`, which asks a generator such as `PromptGenerator` for new texts of a class
  and keeps only those that its filters accept, by default the `NoveltyFilter`.

- Prompt optimization with `TextualGradientOptimizer`, which rewrites the prompt of an LLM generator from the recall of
  its class on held-out real data, for text and tabular data.

- Oversampling of text in embedding space with `EmbeddingOverSampler`, and the experimental `InterpolationGenerator`,
  which decodes synthetic embeddings to text.

- Regression oversampling with `RegressionOverSampler`, which converts any oversampler, of any data type, into one that
  oversamples the rare values of a continuous target.

The algorithms are grouped by task and then by method, so the algorithms of a package share how they generate samples.

| Package | Content |
| --- | --- |
| `imblearn_extra.classification.smote` | Variations of SMOTE |
| `imblearn_extra.classification.clover` | Clustering-based oversampling |
| `imblearn_extra.classification.generative.models` | Generative models of the classes |
| `imblearn_extra.classification.generative.curation` | Curation of the samples of any oversampler |
| `imblearn_extra.classification.generative.llm` | LLM oversampling of mixed-type data, and the tools of every LLM method |
| `imblearn_extra.classification.generative.text` | Oversampling of texts and of their embeddings |
| `imblearn_extra.regression` | Regression oversampling, for any data type |

The packages under `generative` generate candidates, check them, and ask for more until each class is full. The tools of
every LLM method are `TextualGradientOptimizer`, `ask_llm`, `check_strings`, `check_template`, and `template_fields`.

## Migrating from earlier versions

Version 0.7.0 groups the classification algorithms by method instead of data type. The old paths were removed without a
deprecation period, so each import needs the change below.

| Old import path | New import path |
| --- | --- |
| `imblearn_extra.classification.tabular.smote` (0.6) | `imblearn_extra.classification.smote` |
| `imblearn_extra.classification.tabular.clover` (0.6) | `imblearn_extra.classification.clover` |
| `imblearn_extra.classification.tabular.generative` (0.6) | `imblearn_extra.classification.generative.models` |
| `imblearn_extra.classification.tabular.curation` (0.6) | `imblearn_extra.classification.generative.curation` |
| `imblearn_extra.classification.tabular.llm` (0.6) | `imblearn_extra.classification.generative.llm` |
| `imblearn_extra.classification.text.llm` (0.6) | `imblearn_extra.classification.generative.llm` |
| `imblearn_extra.classification.text.generation` (0.6) | `imblearn_extra.classification.generative.text` |
| `imblearn_extra.classification.text.embedding` (0.6) | `imblearn_extra.classification.generative.text` |
| `imblearn_extra.utils.ask_llm` (0.5) | `imblearn_extra.classification.generative.llm.ask_llm` |
| `imblearn_extra.utils.check_strings` (0.5) | `imblearn_extra.classification.generative.llm.check_strings` |
| `imblearn_extra.utils.template_fields` (0.5) | `imblearn_extra.classification.generative.llm.template_fields` |
| `imblearn_extra.tabular.clover` (0.4) | `imblearn_extra.classification.clover` |
| `imblearn_extra.tabular.smote` (0.4) | `imblearn_extra.classification.smote` |
| `imblearn_extra.text.generation` (0.4) | `imblearn_extra.classification.generative.text` |
| `imblearn_extra.clover.over_sampling` (0.3) | `imblearn_extra.classification.clover` |
| `imblearn_extra.clover.clusterer` (0.3) | `imblearn_extra.classification.clover` |
| `imblearn_extra.clover.distribution` (0.3) | `imblearn_extra.classification.clover` |
| `imblearn_extra.clover.distribution.base` (0.3) | `imblearn_extra.classification.clover` |
| `imblearn_extra.gsmote` (0.3) | `imblearn_extra.classification.smote` |
| `imblearn_extra.gsmote.geometric_smote` (0.3) | `imblearn_extra.classification.smote` |

For example, `from imblearn_extra.classification.tabular.clover import KMeansSMOTE` becomes
`from imblearn_extra.classification.clover import KMeansSMOTE`.

Version 0.7.0 changes three behaviors:

- `KMeansSMOTE`, `SOMO`, and `GeometricSOMO` are no longer instances of `ClusterOverSampler`, so check for the class
  itself.
- `MissingMethodError` was removed. A generator or an optimizer without a required method raises the
  `InvalidParameterError` of scikit-learn, which is a `ValueError` and a `TypeError`.
- The `template` of `PromptGenerator` must have exactly the fields `{label}`, `{examples}`, and `{n_samples}`. Another
  template raises `InvalidTemplateError`, which is a `ValueError`, before any LLM call.

## When to oversample

Oversampling is not a general fix for imbalanced data. On 73 datasets, Elor and Averbuch-Elor[^6] found that balancing
the data helps weak classifiers but not strong ones such as gradient-boosted trees, that tuning the decision threshold
works as well as balancing, and that random oversampling matches the SMOTE variants. In risk prediction, van den
Goorbergh et al.[^7] found that imbalance corrections ruin the calibration of the predicted probabilities without
improving the ROC AUC.

Much of what oversampling does to a model is to move the point where it calls a sample positive. A classifier trained
on imbalanced data with the default threshold of 0.5 finds few minority samples, and a classifier trained on balanced
data finds more, but scikit-learn can move the threshold of the first one directly:

- `TunedThresholdClassifierCV` picks the threshold of a binary classifier that maximizes a metric, such as the F1
  score, by internal cross-validation, and leaves the data and the model unchanged.
- The `class_weight` parameter of many scikit-learn classifiers weights the minority class instead of copying it.

Oversampling is the right tool when one of these holds:

- The learner is weak or local, such as k-nearest neighbors or a shallow tree, so synthetic samples change what it
  learns, not only its threshold.
- The threshold cannot be tuned, for example in a pipeline that ends in `predict` with a fixed threshold, or in a
  multi-class problem, where `TunedThresholdClassifierCV` does not apply.
- The sampler adds information from outside the data, as `TextOverSampler` does when an LLM writes new texts.

Oversampling distorts the predicted probabilities, because the model is trained on a class prior that the real data
does not have. When the probabilities matter, as in risk prediction, tune the threshold instead, or calibrate the
resampled model with `CalibratedClassifierCV`, which fits it on resampled training folds and calibrates it on held-out
folds of the original data.

The example [When to oversample](../generated/examples/plot_when_to_oversample.md) compares SMOTE and threshold tuning
for k-nearest neighbors and gradient boosting on a benchmark dataset.

## Clustering-based oversampling

Initially, we generate multi-class imbalanced data represented by the input data `X` and targets `y`:

```python
>>> from collections import Counter
>>> from sklearn.datasets import make_classification
>>> X, y = make_classification(n_classes=3, weights=[0.10, 0.10, 0.80], random_state=0, n_informative=10)
>>> print(sorted(Counter(y).items()))
[(0, 10), (1, 10), (2, 80)]
```

Below we provided some examples of the `imblearn_extra.classification.clover` functionality.

### KMeans-SMOTE algorithm

KMeans-SMOTE[^2] algorithm is a combination of [KMeans] clusterer and [SMOTE] oversampler and it is implemented by the
`KMeansSMOTE` class. We initialize it with the default parameters and use it to resample the data:

```python
>>> from imblearn_extra.classification.clover import KMeansSMOTE
>>> kmeans_smote = KMeansSMOTE(random_state=5)
>>> X_resampled, y_resampled = kmeans_smote.fit_resample(X, y)
>>> print(sorted(Counter(y_resampled).items()))
[(0, 80), (1, 80), (2, 80)]
```

The augmented data set can be used instead of the original data set to train a classifier:

```python
>>> from sklearn.tree import DecisionTreeClassifier
>>> clf = DecisionTreeClassifier()
>>> clf.fit(X_resampled, y_resampled)
DecisionTreeClassifier()
```

#### Differences from imbalanced-learn's KMeansSMOTE

[imbalanced-learn] also ships a `KMeansSMOTE` class, in `imblearn.over_sampling`. The two differ in how they select
clusters and distribute the samples, and `KMeansSMOTE` of this library follows its paper[^2]:

- A cluster is filtered for a minority class when the ratio of majority to class samples in it is at most
  `imbalance_ratio_threshold`, which defaults to the largest imbalance ratio of the data. imbalanced-learn compares the
  class proportion of a cluster with `cluster_balance_threshold`, and raises an error when a class finds no cluster.
- A cluster with too few class samples for `k_neighbors` is used with fewer neighbors, or with random oversampling for
  a single sample, where imbalanced-learn skips it.
- The density of a cluster is its number of class samples over its mean distance raised to `distances_exponent`, which
  defaults to the number of features. imbalanced-learn's `density_exponent` defaults to a function of the cluster size.
- The default `k_neighbors` is 5, where imbalanced-learn's is 2.

On multiclass data with a rare class the difference shows:

```python
>>> X_multi, y_multi = make_classification(n_samples=1000, n_classes=3, weights=[0.6, 0.3, 0.1],
...     n_informative=4, n_clusters_per_class=2, random_state=0)
>>> X_res, y_res = KMeansSMOTE(random_state=0).fit_resample(X_multi, y_multi)
>>> print(sorted(Counter(y_res.tolist()).items()))
[(0, 597), (1, 597), (2, 597)]
```

On the same data, imbalanced-learn's `KMeansSMOTE(random_state=0)` raises `RuntimeError: No clusters found with
sufficient samples of class 2` from version 0.14 on.

The two classes live in different modules, so an alias at import keeps both available, as above.

### Combining clusterers and oversamplers

The `ClusterOverSampler` class allows to combine [imbalanced-learn] oversamplers with [scikit-learn] clusterers. This achieved
through the use of the parameters `oversampler` and `clusterer`. For example, we can select [BorderlineSMOTE] as the oversampler
and [DBSCAN] as the clustering algorithm:

```python
>>> from sklearn.cluster import DBSCAN
>>> from imblearn.over_sampling import BorderlineSMOTE
>>> from imblearn_extra.classification.clover import ClusterOverSampler
>>> dbscan_bsmote = ClusterOverSampler(oversampler=BorderlineSMOTE(random_state=5), clusterer=DBSCAN())
>>> X_resampled, y_resampled = dbscan_bsmote.fit_resample(X, y)
>>> print(sorted(Counter(y_resampled).items()))
[(0, 80), (1, 80), (2, 80)]
```

Additionally, if the clusterer supports a neighboring structure for the clusters through a `neighbors_` attribute, then it can
be used to generate inter-cluster artificial data similarly to SOMO[^1] and G-SOMO[^3] algorithms.

### Clustering mixed data

Clusterers need numeric data, while oversamplers such as [SMOTENC] and `GeometricSMOTE` with `categorical_features` handle
categories themselves. The parameter `transformer` of the `ClusterOverSampler` maps the data to the space the clusterer and the
distributor work in, while the oversampler generates samples from the original features. Strings are accepted only when the
oversampler accepts them:

```python
>>> import numpy as np
>>> from sklearn.cluster import KMeans
>>> from sklearn.compose import ColumnTransformer
>>> from sklearn.preprocessing import OneHotEncoder
>>> from imblearn.over_sampling import SMOTENC
>>> rng = np.random.RandomState(0)
>>> X_mixed = np.empty((100, 3), dtype=object)
>>> X_mixed[:, 0] = rng.choice(['red', 'green', 'blue'], size=100)
>>> X_mixed[:, 1:] = rng.normal(size=(100, 2))
>>> y_mixed = np.array([0] * 80 + [1] * 20)
>>> transformer = ColumnTransformer([('colors', OneHotEncoder(), [0])], remainder='passthrough')
>>> kmeans_smotenc = ClusterOverSampler(
...     oversampler=SMOTENC(categorical_features=[0], random_state=5),
...     clusterer=KMeans(n_clusters=3, random_state=5),
...     transformer=transformer,
... )
>>> X_resampled, y_resampled = kmeans_smotenc.fit_resample(X_mixed, y_mixed)
>>> print(sorted(Counter(y_resampled).items()))
[(0, 80), (1, 80)]
```

The transformer is fitted on the data and the targets. The `oversampler` can also be an imbalanced-learn `Pipeline` that
ends in an oversampler. The two differ in the space of the output:

- With `transformer`, the clusters are found in the transformed space, and the samples are generated and returned in the
  original one. Use it when the clusterer needs other features than the oversampler.
- With a pipeline as the `oversampler`, the clusters are found in the original space, the samples are generated in the
  space of the steps before the oversampler, and the original samples are returned transformed too, as the pipeline
  alone returns them. Use it when the oversampler needs the transformation, such as SMOTE on scaled features.

```python
>>> from imblearn.over_sampling import SMOTE
>>> from imblearn.pipeline import make_pipeline
>>> from sklearn.preprocessing import StandardScaler
>>> X_numeric = X_mixed[:, 1:].astype(float)
>>> scaled_smote = ClusterOverSampler(
...     oversampler=make_pipeline(StandardScaler(), SMOTE(random_state=5)),
...     clusterer=KMeans(n_clusters=3, random_state=5),
... )
>>> X_resampled, y_resampled = scaled_smote.fit_resample(X_numeric, y_mixed)
>>> print(sorted(Counter(y_resampled).items()))
[(0, 80), (1, 80)]
>>> bool(np.allclose(X_resampled[:100], StandardScaler().fit_transform(X_numeric)))
True
```

The sampler fits clones of the steps, which are in `pipeline_transformer_`.

### Adjusting the distribution of generated samples

The parameter `distributor` of the `ClusterOverSampler` is used to define the distribution of the generated samples to the
clusters. The `DensityDistributor` class implements a density based distribution and it is the default `distributor` for all
objects of the `ClusterOverSampler` class:

```python
>>> from sklearn.cluster import AgglomerativeClustering
>>> from imblearn.over_sampling import SMOTE
>>> agg_smote = ClusterOverSampler(oversampler=SMOTE(random_state=5), clusterer=AgglomerativeClustering())
>>> agg_smote.fit(X, y)
ClusterOverSampler(clusterer=AgglomerativeClustering(),
                   oversampler=SMOTE(random_state=5))
>>> agg_smote.distributor_
DensityDistributor()
```

The `DensityDistributor` objects can be parametrized:

```python
>>> from imblearn_extra.classification.clover import DensityDistributor
>>> distributor = DensityDistributor(distances_exponent=0)
```

In order to distribute the samples a `labels` parameter is required, while `neighbors` is optional:

```python
>>> from sklearn.cluster import KMeans
>>> clusterer = KMeans(n_clusters=4, random_state=1).fit(X, y)
>>> labels = clusterer.labels_
```

The distributor is fitted with `fit`, and the distribution of the generated samples is stored in the
`intra_distribution_` and `inter_distribution_` dictionaries:

```python
>>> distributor = distributor.fit(X, y, labels, neighbors=None)
>>> intra_distribution, inter_distribution = distributor.intra_distribution_, distributor.inter_distribution_
>>> print(distributor.filtered_clusters_)
[(3, 1), (1, 0), (1, 1)]
>>> print(distributor.clusters_density_)
{(3, 1): 3.0, (1, 0): 7.0, (1, 1): 7.0}
>>> print(intra_distribution)
{(3, 1): 0.7, (1, 0): 1.0, (1, 1): 0.3}
>>> print(inter_distribution)
{}
```

The keys of the above dictionaries are tuples of `(cluster_label, class_label)` shape, while their values are proportions of the
total generated samples for the particular class. For example `(0, 1): 0.7` means that 70% of samples of class `1` will be
generated in the cluster `0`. Any other distributor can be defined by extending the `BaseDistributor` class.

## Geometric SMOTE algorithm

SMOTE algorithm, as well as any other over-sampling method based on the SMOTE mechanism, generates synthetic samples along line
segments that join minority class instances. Geometric SMOTE[^4] (G-SMOTE) is an enhancement of the SMOTE data generation
mechanism. G-SMOTE generates synthetic samples in a geometric region of the input space, around each selected minority instance.
The `GeometricSMOTE` class can be used with multiple classes as well as binary classes classification. It uses a one-vs-rest
approach by selecting each targeted class and computing the necessary statistics against the rest of the data set which are
grouped in a single class.

Initially, we generate multi-class imbalanced data represented by the input data `X` and targets `y`:

```python
>>> from collections import Counter
>>> from sklearn.datasets import make_classification
>>> X, y = make_classification(n_classes=3, weights=[0.10, 0.10, 0.80], random_state=0, n_informative=10)
>>> print(sorted(Counter(y).items()))
[(0, 10), (1, 10), (2, 80)]
```

We can use `GeometricSMOTE` to resample the data:

```python
>>> from imblearn_extra.classification.smote import GeometricSMOTE
>>> geometric_smote = GeometricSMOTE()
>>> X_resampled, y_resampled = geometric_smote.fit_resample(X, y)
>>> from collections import Counter
>>> print(sorted(Counter(y_resampled).items()))
[(0, 80), (1, 80), (2, 80)]
```

The augmented data set can be used instead of the original data set to train a classifier:

```python
>>> from sklearn.tree import DecisionTreeClassifier
>>> clf = DecisionTreeClassifier()
>>> clf.fit(X_resampled, y_resampled)
DecisionTreeClassifier()
```

`GeometricSMOTE` can be used also in a machine learning pipeline:

```python
>>> from imblearn.pipeline import make_pipeline
>>> pipeline = make_pipeline(GeometricSMOTE(), DecisionTreeClassifier())
>>> pipeline.fit(X, y)
Pipeline(steps=[('geometricsmote', GeometricSMOTE()),
                ('decisiontreeclassifier', DecisionTreeClassifier())])
```

### Keeping synthetic values within the data

The hypersphere of Geometric SMOTE gives every feature of a synthetic sample a random offset. Without a restriction,
it never reproduces a value that occurs in the data, even when both parents of the sample share it, and it can place
values outside the range of their feature, such as a negative proportion or a one-hot column at 1.07. Tree models
split on exactly such values, so they can tell the synthetic samples from the real ones and largely ignore them. By
default, `restrict_to_data=True` keeps every continuous feature at the value its two parents share, when they share
one, and clips it to the range of the feature in the data:

```python
>>> X_new = X_resampled[len(X) :]
>>> bool(((X_new >= X.min(axis=0)) & (X_new <= X.max(axis=0))).all())
True
```

`restrict_to_data=False` follows the geometry of the paper unchanged. With many correlated features, the full
hypersphere of the default `deformation_factor=0` still moves the samples off the correlations of the data. A
`deformation_factor` close to 1 flattens the hypersphere towards the line between the parents, as in SMOTE, and is
worth tuning on such data.

Removing the artifact does not make held-out scores better across the board. In a nested cross-validation on 16
benchmark datasets of imbalanced-learn, with an inner search over the parameters of Geometric SMOTE and of the
classifier on F1, the restricted samples raised the balanced accuracy for logistic regression, k-nearest neighbors,
random forest, and gradient boosting, significantly for random forest. They lowered the F1 score for k-nearest
neighbors, significantly, and for gradient boosting, and left the ROC AUC about the same. Tune `restrict_to_data` with the
other parameters when the metric matters.

### Compatibility

The API of `imblearn_extra` is fully compatible with [imbalanced-learn]. In particular, `ClusterOverSampler` without
clustering, with `clusterer=None`, treats all samples as one cluster and applies the oversampler to it. It returns the
original samples followed by as many synthetic samples per class, in the same class order, as the [imbalanced-learn]
oversampler alone. The synthetic samples themselves differ, because each cluster job draws its own seed from the
`random_state` of `ClusterOverSampler`:

```python
>>> import numpy as np
>>> X_res_im, y_res_im = SMOTE(random_state=5).fit_resample(X, y)
>>> X_res_cl, y_res_cl = ClusterOverSampler(SMOTE(random_state=5), clusterer=None).fit_resample(X, y)
>>> np.testing.assert_equal(y_res_im, y_res_cl)
>>> np.testing.assert_equal(X_res_im[: len(X)], X_res_cl[: len(X)])
```

## Simplicial SMOTE

SMOTE places each synthetic sample on the segment between a minority sample and one of its nearest neighbors, so it only
fills the edges of the minority neighborhood graph. Simplicial SMOTE[^8] fills its simplices instead. It connects two
minority samples when either is among the `k_neighbors` nearest neighbors of the other, takes the cliques of that graph
as simplices, up to dimension `max_dim`, and places each synthetic sample at a random convex combination of the
vertices of a simplex drawn uniformly, with weights from a flat Dirichlet distribution. With `max_dim=1`, the simplices
are edges, as in SMOTE:

```python
>>> from imblearn_extra.classification.smote import SimplicialSMOTE
>>> X, y = make_classification(n_classes=3, weights=[0.10, 0.10, 0.80], random_state=0, n_informative=10)
>>> sampler = SimplicialSMOTE(k_neighbors=5, max_dim=3, random_state=0)
>>> X_resampled, y_resampled = sampler.fit_resample(X, y)
>>> print(sorted(Counter(y_resampled).items()))
[(0, 80), (1, 80), (2, 80)]
>>> max(len(simplex) for simplex in sampler.simplices_[0]) <= 4
True
```

`SimplicialBorderlineSMOTE` draws only the simplices with a vertex in danger, a minority sample with at least half,
but not all, of its `m_neighbors` nearest neighbors in other classes, as in Borderline-SMOTE. `SimplicialADASYN` draws
each simplex with probability proportional to the mean ADASYN difficulty of its vertices, the share of their nearest
neighbors in other classes. The number of simplices grows quickly with `k_neighbors` and `max_dim`, and Dirichlet
weights over many vertices concentrate near the center of the simplex. The samplers accept numerical data only,
dense or sparse.

## Generative oversampling

SMOTE and its variants interpolate between neighbors, so their samples stay on the segments, regions, or simplices
that the minority samples span. `GenerativeOverSampler` instead fits a generative model of each class to oversample and
draws the synthetic samples from it. Any object with `fit` and `sample` is a generator. An unconditional one, with
`fit(X)` and `sample(n_samples)`, is cloned and fitted per class. A conditional one, whose `sample(n_samples, y)` takes
a class, is fitted once on all samples, with the classes encoded as integers, and asked for each class. The library
offers three generators that need no dependency beyond scikit-learn:

- `ConditionalGAN`, the conditional generative adversarial network of Douzas and Bacao[^9]. A generator and
  a discriminator with one hidden layer each are trained against each other, both conditioned on the one-hot class.
- `ForestFlow`, the flow-matching forest of Jolicoeur-Martineau, Fatras, and Kachman[^10]. One regressor per noise level
  learns the velocity from noise to the data, and sampling follows it with Euler steps.
- `AdversarialRandomForest`, the adversarial random forest of Watson, Blesch, Kapar, and Wright[^11], the default. A
  forest is
  trained against samples drawn from its own leaves until it cannot tell them from the real ones, and samples come
  from a truncated normal per feature within a leaf.

With `overlap_class=True`, the samples where the classes overlap become a class of their own, as D'souza, M, and
Sarawagi[^12] propose: a sample is in the overlap when at least half, but not all, of its `k_neighbors` nearest
neighbors belong to other classes, the danger rule of Borderline-SMOTE. A conditional generator sees the overlap as
one more class, and an unconditional one is fitted without it, so the synthetic samples come from the region each class
does not share. No sample of the overlap is generated, and the original samples keep their labels:

```python
>>> from imblearn_extra.classification.generative.models import AdversarialRandomForest, GenerativeOverSampler
>>> X, y = make_classification(n_samples=1000, weights=[0.9, 0.1], random_state=0)
>>> sampler = GenerativeOverSampler(AdversarialRandomForest(), overlap_class=True, random_state=0)
>>> X_resampled, y_resampled = sampler.fit_resample(X, y)
>>> print(sorted(Counter(y_resampled.tolist()).items()))
[(0, 897), (1, 897)]
```

Against memorization, a synthetic sample is rejected when its distance to the closest real sample is below the
`min_distance_quantile` quantile of the distances from each real sample of its class to its nearest other one, and is
drawn again. The rejected samples are counted in `n_rejected_`. With the default of 0, a sample closer to a real sample
than any two real samples of the class are to each other is rejected, and `None` turns the check off.

The generators take numerical features, so categorical features are one-hot encoded before them. They need more
samples than interpolation does: below 30 samples of a class, the sampler warns that its generator may memorize or
collapse. The conditional GAN is unstable to train, as its paper reports, and its noise dimension, hidden units, and
number of epochs are worth tuning. ForestFlow fits `n_t` regressors, times the number of features for a single-output
regressor such as the default gradient boosting, on `duplicate_K` times the samples of the class, so it is the slowest.

On three imbalanced-learn datasets with continuous and binary features, abalone, sick_euthyroid, and thyroid_sick, with
logistic regression and a random forest in a 5-fold cross-validation at default parameters, the adversarial random
forest matched SMOTENC, which treated the binary features as categorical: it had the higher balanced accuracy in four
of the six cases. The conditional GAN had a lower balanced accuracy than SMOTENC in all six, and took about a hundred
times longer to fit. ForestFlow, with a multi-output extra-trees regressor at 20 noise levels to keep it affordable, was
the weakest with logistic regression. The overlap class helped in some cases and hurt in others, with no consistent
gain. The adversarial random forest is therefore the default, and the other two generators are worth trying with tuned
parameters.

## Curated oversampling

Every oversampler keeps all the synthetic samples it generates, including those that land in the region of another
class or on top of label noise. `CuratedOverSampler` wraps any oversampler that appends its synthetic samples after the
original ones, and keeps only the synthetic samples that the real data supports, as Curated LLM[^13] does for rows
written by an LLM. It fits an `estimator` on the original samples and reads its class probabilities at checkpoints of
its training, the stages of `staged_predict_proba` or ten epochs of `partial_fit`. For each synthetic sample, the
confidence is the mean probability of its assigned class across the checkpoints, and the aleatoric uncertainty the
mean of `p * (1 - p)`. A sample is kept when its confidence is at least `confidence_threshold`, 0.8 by default, and its
uncertainty at most `uncertainty_threshold`, 0.2 by default, the thresholds of the paper's code. The oversampler is asked
again for the samples still missing, until every class reaches its sampling strategy or `max_rounds` rounds have run:

```python
>>> from imblearn.over_sampling import SMOTE
>>> from imblearn_extra.classification.generative.curation import CuratedOverSampler
>>> X, y = make_classification(n_samples=500, weights=[0.8, 0.2], flip_y=0.05, random_state=0)
>>> sampler = CuratedOverSampler(SMOTE(), random_state=0)
>>> X_resampled, y_resampled = sampler.fit_resample(X, y)
>>> print(sorted(Counter(y_resampled.tolist()).items()))
[(0, 393), (1, 393)]
>>> bool(sampler.kept_mask_.all())
False
```

The candidates of every round, their confidence and uncertainty, and whether each was kept are in `candidates_`,
`confidence_`, `uncertainty_`, and `kept_mask_`. The original samples are never removed, and a sampler that changes
them, such as one that also cleans the data, is rejected. Strict thresholds discard the borderline samples that
Borderline-SMOTE exists to create, and curation can undo the recall that oversampling adds as well as the precision it
costs, so the thresholds are worth tuning together with the oversampler.

## LLM tabular oversampling

With a handful of minority rows, an interpolating oversampler has little to interpolate between. An LLM that has read
about the domain can write plausible new rows instead. `LLMTabularOverSampler` implements EPIC[^16]. Each prompt
holds `n_sets` sets of real rows written as CSV. A set is the header, with the class as the first column, followed by
`n_examples_per_class` rows of every class grouped by class, with no row twice in a prompt, and the prompt ends with
the header alone. The model continues the pattern with rows of every class, which EPIC found to capture the features of
each class better than asking for one class. The values of each categorical column, the class included, are written as
distinct random tokens of three uppercase letters and digits, so that a value such as `yes` in two columns does not
read as the same thing. Numeric values are written with the decimals of their column.

The LLM is reached only through the `llm` callable, which takes a prompt and a number of responses and returns a list
of strings, as for `PromptGenerator`. A round is one call. Every line of the response is parsed and validated, and a
row is kept when it has every column, its numbers lie within the observed range of their column widened by
`range_tolerance` times the range on each side, its integers are integral, its tokens are known, and its class still
needs rows:

```python
>>> import pandas as pd
>>> from imblearn_extra.classification.generative.llm import LLMTabularOverSampler
>>> member = pd.Categorical(['yes', 'no', 'no', 'yes', 'no', 'yes'])
>>> X = pd.DataFrame({'age': [25, 32, 47, 51, 38, 62], 'member': member})
>>> y = pd.Series([0, 0, 0, 0, 1, 1], name='churn')
>>> def llm(prompt, n_samples):
...     rows = [line for line in prompt.splitlines()[1:] if not line.startswith('class')]
...     return ['\n'.join(rows)]
>>> sampler = LLMTabularOverSampler(llm, n_sets=1, n_examples_per_class=2, random_state=0)
>>> X_resampled, y_resampled = sampler.fit_resample(X, y)
>>> print(sorted(Counter(y_resampled.tolist()).items()))
[(0, 4), (1, 4)]
>>> X_resampled.dtypes.equals(X.dtypes)
True
```

The fake `llm` above copies the rows of the prompt, which a real model does not. The output has the type and dtypes of
the input, and arrays get the column names `x0`, `x1`, and so on. Input with missing values is rejected. Each round is
recorded in `history_`, with every dropped line and the reason it was dropped, and the tokens in `tokens_`. The
`template` has the single field `{examples}` and defaults to it, which is EPIC's prompt without instructions. A chat
model may need a sentence before the rows asking it to continue them and to return only CSV rows.

With a `validation_size`, a share of the real rows of each oversampled class is held out of every prompt, and after
each round a class-balanced gradient boosting model, trained on the other real rows and the rows kept so far, scores
the prompt by its recall on them. With a `prompt_optimizer` too, such as `TextualGradientOptimizer`, the prompt is
rewritten from that feedback for at most `n_iterations` rounds, and the best-scoring prompt is kept, as in the text
section below. The rows of every prompt are sent to the provider of the model, so the privacy cost of the text section
applies here too.

In a benchmark with 20 minority rows of two of EPIC's datasets and Claude Haiku, EPIC had the highest balanced accuracy
on Income, 0.726 against 0.680 for random oversampling and 0.657 for SMOTENC, and was level with random oversampling on
Sick. Its minority F1 was lower than theirs, since its rows raise recall at a cost in precision, so tune the decision
threshold of the classifier after it. Each run took 19 calls for 280 rows.

## Text oversampling

Interpolating feature vectors does not produce new texts. `TextOverSampler` instead takes the raw texts and asks a
generator to write new ones for the classes that need them, round after round, until the sampling strategy is met or
`max_rounds` rounds have run. It is an imbalanced-learn sampler, so it goes first in an imbalanced-learn pipeline,
before the vectorizer.

### Generators

A generator is a scikit-learn estimator with `fit(X, y)` on the real texts of a class and `sample(n_samples)`
returning a list of new texts, like the `sample` method of scikit-learn's generative models. For each class to
oversample, the sampler clones it, seeds it with its own `random_state` when the generator has none, and fits it on the
texts of the class; the fitted clones are in `generators_`. `PromptGenerator` prompts an LLM with the class and
`n_seed_examples` of its real texts, drawn at random, and asks for at most `batch_size` new texts per call. The LLM is any callable that takes a prompt and a number of texts and
returns a list of strings, so the package depends on no provider and never holds credentials:

```python
>>> from collections import Counter
>>> import numpy as np
>>> from imblearn_extra.classification.generative.text import PromptGenerator, TextOverSampler
>>> texts = ['good movie', 'great film', 'nice plot', 'fine acting', 'awful movie', 'bad film']
>>> labels = [1, 1, 1, 1, 0, 0]
>>> def llm(prompt, n_samples):
...     return [f'poor film number {index}' for index in range(n_samples)]
>>> def embedder(texts):
...     return np.array([[len(text), text.count('o')] for text in texts], dtype=float)
>>> sampler = TextOverSampler(PromptGenerator(llm), embedder, filters=[], random_state=0)
>>> texts_resampled, labels_resampled = sampler.fit_resample(texts, labels)
>>> sorted(Counter(labels_resampled).items())
[(0, 4), (1, 4)]
```

The `template` parameter replaces the default prompt. It must have exactly the fields `{label}`, `{examples}`, and
`{n_samples}`, and `fit` raises `InvalidTemplateError` otherwise.

A generator whose `sample` also takes `y` is conditional: the sampler fits one clone on the texts of every class and
calls `sample(n_samples, y=label)` for each class to oversample, so the generator can use the other classes, as
`InterpolationGenerator` does. A generator with a `refine(feedback)` method receives the feedback of each round when
`validation_size` is set, as described in [Prompt optimization](#prompt-optimization). When it also has a
`round_size(n_samples)` method, which takes the number of texts still missing, each of these rounds asks for as many
texts as it returns. To write a generator of your own around an LLM, `imblearn_extra.classification.generative.llm` has
`ask_llm`, which calls the LLM within a budget of calls and through a joblib cache, `check_template`, which raises when
a template does not have the fields you need, and `template_fields`, which lists the fields of a prompt template:

```python
>>> from joblib import Memory
>>> from imblearn_extra.classification.generative.llm import ask_llm, template_fields
>>> template_fields('Write {n_samples} texts of {label}, like {examples}')
['n_samples', 'label', 'examples']
>>> ask_llm(llm, 'Write two poor reviews.', 2, 0, Memory(location=None, verbose=0), 0, None)
(['poor film number 0', 'poor film number 1'], 1)
```

### Filters

The `embedder` maps texts to one row of features each, and the filters judge each candidate on its embedding. Like a
scikit-learn outlier detector, a filter is fitted with `fit(X, y)` and its `predict(X)` returns 1 for a candidate it
accepts and -1 for one it rejects. For each class to oversample, the sampler fits clones of the filters on the
embeddings of all real texts and a `y` that is true for the texts of the class; the fitted clones are in `filters_`. A
candidate is kept only when every filter accepts it, and is then passed to `partial_fit` of the filters that have it:

- `FidelityFilter` rejects a candidate that a proxy classifier, fitted on the real embeddings, does not assign to the
  target class with probability at least `threshold`. The default classifier is a logistic regression with balanced
  class weights, so the imbalance does not bias it against the minority class.
- `NoveltyFilter` rejects a candidate whose cosine similarity to a real text or an already accepted one, added with
  `partial_fit`, reaches `duplicate_threshold`.
- `SupportFilter` rejects a candidate farther from the real texts of the class than the `quantile` of the distances
  between them.

`filters=None` uses `NoveltyFilter` alone, and `filters=[]` accepts every candidate, which measures what the filters
add. A new filter extends `BaseFilter`. Every candidate is recorded in `history_` with its class, round, whether it was
accepted, and the class name of the filter that rejected it.

`FidelityFilter` and `SupportFilter` are not in the default because they judge a candidate against the few real texts
of a minority class: the proxy classifier accepts only candidates it already assigns to the class, and the support
radius only candidates inside the spread of the real texts. Both reject the candidates that add the most. On a public
benchmark with 15 minority texts, adding them lowered the balanced accuracy on both data sets, and with a TF-IDF
embedder, which gives the new words of a candidate no weight, the fidelity filter rejected almost every candidate. Add
them when the generator often writes texts of another class or off topic, as a small local LLM may, and with an
embedder that places unseen texts by meaning, such as a sentence-embedding model:

```python
>>> from imblearn_extra.classification.generative.text import FidelityFilter, NoveltyFilter, SupportFilter
>>> filters = [FidelityFilter(), NoveltyFilter(), SupportFilter()]
>>> sampler = TextOverSampler(PromptGenerator(llm), embedder, filters=filters, random_state=0)
```

### Prompt optimization

Texts written from a fixed prompt help a classifier less than real texts do, and more so for subjective tasks[^14], so
the prompt of each class can be optimized against its real data. With `validation_size`, the sampler holds out that
share of the real texts of each class to oversample, which never reach the generator. After each round it retrains a
proxy classifier, the classifier of the first `FidelityFilter` or a balanced logistic regression, on the other real
texts and the texts accepted in the round, and sends the generator a feedback with the recall of the class on its
held-out texts, the held-out texts it missed, the rejected candidates with the filter that rejected each, and the
acceptance and diversity of the round. The feedback of every round is in `feedback_`.

The sampler sends the feedback to the `refine` method of the generator, which `PromptGenerator` has.
`PromptGenerator` scores the prompt that wrote the round by the recall, and uses the feedback when it has a
`prompt_optimizer`, an object whose `step(prompt, feedback)` returns
a new prompt. `TextualGradientOptimizer` implements the textual gradient descent of TextGrad[^15] on a caller-supplied
`llm`: one call critiques the prompt from the feedback, and a second rewrites it from the critique, keeping the fields
of the template. The optimizer always rewrites the best-scoring prompt so far, for at most `n_iterations` rounds, and
the best-scoring prompt writes the rounds after that. While steps remain, each round writes one batch, so that each
prompt is scored on a round of its own. Every prompt and its score are in `history_`, and the chosen prompt in
`prompt_`. The optimizer has its own `max_calls` and `memory`, and when its calls are spent the best prompt so far
writes the remaining rounds:

```python
>>> from imblearn_extra.classification.generative.llm import TextualGradientOptimizer
>>> def critic(prompt, n_samples):
...     if 'Do not write the new prompt' in prompt:
...         return ['Ask for short reviews.']
...     return ['Write {n_samples} short reviews of the class {label}, like:\n{examples}']
>>> optimizer = TextualGradientOptimizer(critic)
>>> generator = PromptGenerator(llm, batch_size=1, prompt_optimizer=optimizer, n_iterations=1)
>>> sampler = TextOverSampler(generator, embedder, filters=[], validation_size=0.5, random_state=0)
>>> texts_resampled, labels_resampled = sampler.fit_resample(texts, labels)
>>> len(sampler.generators_[0].history_)
2
```

The split happens inside `fit_resample`, so in a cross-validated pipeline the held-out texts come from the training
folds only. Calling `fit_resample` on the whole data set before splitting it leaks them. Holding out texts leaves fewer
examples for the prompt, so leave `validation_size` unset for a class with fewer than about ten texts. Each step of
`TextualGradientOptimizer` costs two calls of its own `llm`, which `max_calls` does not count, at most `n_iterations`
steps per class. Its `llm` must return each response whole, not one text per line.

Each fit clones the optimizer, so every fit starts from a fresh one and the optimizer you pass does not change. The
clone that ran is in `prompt_optimizer_` of the fitted generator, with its `critiques_`. Cloning copies the `llm` of the
optimizer too. A function is not copied, so when the `llm` uses a network client, pass a function that calls it.

Optimization needs enough held-out texts for the recall to rank prompts. In a benchmark with 15 minority texts, on
the SMS Spam Collection and two newsgroups of 20 Newsgroups with Claude Haiku, the recall on 4 held-out texts moved in
steps of 0.25, and the optimized prompt did not beat the fixed prompt. Use it for classes with a few dozen real texts
or more.

### Oversampling in embedding space

The numeric oversamplers apply to text once a frozen encoder maps the texts to embeddings, which improves the
classifier head on imbalanced text[^17]. `EmbeddingOverSampler` embeds the texts with an `embedder` and resamples the
embeddings with any numeric `oversampler`, SMOTE by default, under its own `sampling_strategy`. It returns the original
and synthetic embeddings, a training set for a classifier on the embeddings:

```python
>>> from imblearn.over_sampling import SMOTE
>>> from imblearn_extra.classification.generative.text import EmbeddingOverSampler
>>> vocabulary = ['good', 'great', 'fine', 'bad', 'poor', 'dull']
>>> def embedder(texts):
...     return np.array([[text.split().count(word) for word in vocabulary] for text in texts], dtype=float)
>>> texts = ['good movie', 'great film', 'fine plot', 'bad movie', 'poor film', 'dull plot', 'bad plot', 'poor movie']
>>> sampler = EmbeddingOverSampler(embedder, SMOTE(k_neighbors=2), random_state=0)
>>> embeddings, labels = sampler.fit_resample(texts, [1, 1, 1, 0, 0, 0, 0, 0])
>>> embeddings.shape
(10, 6)
```

An imbalanced-learn pipeline skips samplers when it predicts, so in a pipeline embed the texts with a transformer, such
as `FunctionTransformer(embedder)`, followed by the numeric oversampler itself.

To obtain texts, `InterpolationGenerator` is a generator for `TextOverSampler`, and is experimental. It is conditional:
its `sample` takes the class `y`, so `TextOverSampler` fits it once on the texts of every class, and oversamplers that
use the other classes, such as Borderline-SMOTE, place their points as they do on numeric data. Asked for texts of a
class, it runs the oversampler on the embeddings, recovers the parents of each synthetic point as the convex
combination of the real embeddings of the class that reproduces it, and asks its `decoder` for a text.
`InterpolationPromptDecoder` prompts an `llm` with the parent texts and their weights, such as 0.7 and 0.3 for a SMOTE
point 30 percent of the way between two texts, and asks for one text blending them in those proportions. A decoder is
any object with `decode(parents, weights)`, such as a wrapper of Vec2Text[^18]. A decoded text is kept only when its
embedding lies within `max_decode_distance` of its point, by default no farther than the farthest parent, and the
dropped decodings are counted in `n_rejected_`:

```python
>>> from imblearn_extra.classification.generative.text import InterpolationGenerator
>>> class Decoder:
...     def decode(self, parents, weights):
...         return parents[int(np.argmax(weights))]
>>> generator = InterpolationGenerator(embedder, Decoder(), SMOTE(k_neighbors=2))
>>> sampler = TextOverSampler(generator, embedder, filters=[], random_state=0)
>>> texts_resampled, labels_resampled = sampler.fit_resample(texts, [1, 1, 1, 0, 0, 0, 0, 0])
>>> print(sorted(Counter(labels_resampled).items()))
[(0, 5), (1, 5)]
```

The parents are exact for SMOTE when the class has fewer texts than the embedding has dimensions, the usual case for a
language model encoder. Otherwise they are a sparse combination that reproduces the point. `n_parents` bounds the
search to the nearest real embeddings, for classes of thousands of texts. A conditional generator has one decoder, so
its `max_calls` is shared by all classes. Each fit clones the decoder into `decoder_`, so the budget starts again at
every fit and the decoder you pass does not change. As for an optimizer, a decoder must be possible to copy.

In a benchmark with balanced classes of 75 texts, an LSA encoder, and Claude Haiku, `InterpolationGenerator` reached a
balanced accuracy of 0.627 on the SMS Spam Collection against 0.901 for `PromptGenerator`, and was level with it on two
newsgroups of 20 Newsgroups. Start with `PromptGenerator`.

### Cost, reproducibility, and privacy

Each round costs one LLM call per batch. `max_calls` caps the calls of a fitted `PromptGenerator`, so each class has
its own budget, and a class that spends it gets no more rounds. The sampler warns with the texts obtained per class
when the budget or `max_rounds` stops it before the sampling strategy is met. `memory`
caches the responses with joblib, as in scikit-learn, so a rerun with the same data and `random_state` makes no call
and returns the same texts; cached responses do not count against `max_calls`.

The prompts contain real texts of the minority classes, and they are sent to whatever model the `llm` callable reaches.
When the texts are confidential, use a model that runs locally or one whose terms allow that data.

## Regression oversampling

Rare target values, such as extreme prices or failure times, are underrepresented in a regression problem in the same
way that minority classes are in classification. `RegressionOverSampler` follows Geometric SMOTE for regression[^5] and
SMOTER: it marks the rare values of the target with a relevance function, cuts the target into bins, and lets any
oversampler resample the bins as classes. Each synthetic sample then gets a continuous target.

### Relevance and bins

By default, the relevance is the box-plot method of Ribeiro: 0 at the median, 1 at and beyond the adjacent values of
the box plot, and a smooth cubic step between them. Following the UBL R package, a side of the median is extreme only
when it has values beyond its adjacent value. The `extremes` parameter selects the sides, `'both'`, `'upper'`, or
`'lower'`, and the samples with relevance at least `relevance_threshold`, 0.8 by default, are rare. The default is
`BoxPlotRelevance(extremes)`, and the `relevance` parameter replaces it with another relevance estimator, with `fit` and
`transform`, or with a function of the target values.

The normal samples form bin 0, and each region of consecutive rare values forms a rare bin, labeled by increasing
target. The fitted sampler exposes the relevance of each sample in `relevance_` and the target range of each bin in
`bins_`:

```python
>>> import numpy as np
>>> from imblearn.over_sampling import SMOTE
>>> from imblearn_extra.regression import RegressionOverSampler
>>> rng = np.random.RandomState(0)
>>> X = rng.normal(size=(500, 2))
>>> y = np.exp(X[:, 0] + rng.normal(size=500))
>>> sampler = RegressionOverSampler(SMOTE(), extremes='upper', random_state=0)
>>> X_res, y_res = sampler.fit_resample(X, y)
>>> sampler.bins_.shape
(2, 2)
>>> sampler.sampling_strategy_
{1: 348}
```

The sampler clones the relevance estimator and fits it on the target it receives, so in cross-validation the relevance
is computed on each training set. When the target has few values beyond its adjacent values, a training set may have
none and is then rejected for having no rare values. In that case, fit the relevance once on the whole target, as the
paper does, and wrap it in scikit-learn's `FrozenEstimator`, so that cloning keeps its fit:

```python
>>> from sklearn.frozen import FrozenEstimator
>>> from sklearn.linear_model import LinearRegression
>>> from sklearn.model_selection import cross_val_score
>>> from imblearn.pipeline import make_pipeline
>>> from imblearn_extra.regression import BoxPlotRelevance, RegressionOverSampler
>>> relevance = FrozenEstimator(BoxPlotRelevance(extremes='upper').fit(y))
>>> pipeline = make_pipeline(RegressionOverSampler(SMOTE(), relevance=relevance), LinearRegression())
>>> scores = cross_val_score(pipeline, X, y)
```

Only the median and the adjacent values of the whole target reach the training sets this way, not the test targets
themselves.

The sampling strategy keeps the meaning it has in [imbalanced-learn], with the normal bin as the majority class. By
default, every rare bin is brought to the size of the normal bin. A float brings every rare bin to that fraction of it,
so `sampling_strategy=0.5` with one rare bin makes a third of the training set rare, as in the experiments of the
paper.

### Targets of the synthetic samples

When the fitted oversampler records the two samples each synthetic sample comes from, the target is their average
weighted by inverse distance, the rule of the paper and of SMOTER. `GeometricSMOTE` records them in `parents_` and
`parent_distances_`, so `RegressionOverSampler(GeometricSMOTE())` is Geometric SMOTE for regression. Its `'majority'`
selection strategy picks the nearest sample outside the seed's bin, which with the default relevance is a normal sample
unless the opposite extreme is nearer.

Other oversamplers record no parents, so a regressor fitted on the real samples of each bin predicts the targets,
clipped to the target range of the bin. The default `KNeighborsRegressor(n_neighbors=2, weights='distance')` averages
the targets of the two nearest real samples weighted by inverse distance, which makes `RegressionOverSampler(SMOTE())`
an approximation of SMOTER and gives a duplicate of `RandomOverSampler` the exact target of its original. Any
scikit-learn regressor can replace it with the `regressor` parameter. The default regressor needs at least two samples
in a bin; a bin with a single target value gives that value to all its synthetic samples.

### Other data types

The input is passed to the oversampler unchanged, so any oversampler can be wrapped. For texts, wrap a
`TextOverSampler` and pass a regressor pipeline that embeds the texts first, for example
`make_pipeline(FunctionTransformer(embedder), KNeighborsRegressor(n_neighbors=2, weights='distance'))`.

A one-dimensional target of float dtype with more than two distinct values is continuous, even when its values are whole
numbers, so cast a target of integer counts to float. Any other target holds class labels, which are passed to the
oversampler unchanged, so the sampler can also be used for classification, where it behaves as the oversampler it
wraps.

## References

[^1]: [G. Douzas, F. Bacao, "Self-Organizing Map Oversampling (SOMO) for imbalanced data set learning", Expert Systems with
    Applications, vol. 82, pp. 40-52, 2017.](https://www.sciencedirect.com/science/article/abs/pii/S0957417417302324)  
[^2]: [G. Douzas, F. Bacao, F. Last, "Improving imbalanced learning through a heuristic oversampling method based on k-means and SMOTE", Information Sciences, vol. 465, pp. 1-20,
    2018.](https://www.sciencedirect.com/science/article/abs/pii/S0020025518304997)  
[^3]: [G. Douzas, F. Bacao, F. Last, "G-SOMO: An oversampling approach based on self-organized maps and geometric SMOTE", Expert
    Systems with Applications, vol. 183,115230, 2021.](https://www.sciencedirect.com/science/article/abs/pii/S095741742100662X)  
[^4]: [G. Douzas, F. Bacao, F. Last, "Geometric SMOTE a geometrically enhanced drop-in replacement for SMOTE", Information
    Sciences, Volume 501, 2019.](https://www.sciencedirect.com/science/article/abs/pii/S0020025519305353?via%3Dihub)  
[^5]: [L. Camacho, G. Douzas, F. Bacao, "Geometric SMOTE for regression", Expert Systems with Applications, vol. 193,
    116387, 2022.](https://doi.org/10.1016/j.eswa.2021.116387)  
[^6]: [Y. Elor, H. Averbuch-Elor, "To SMOTE, or not to SMOTE?", arXiv:2201.08528,
    2022.](https://arxiv.org/abs/2201.08528)  
[^7]: [R. van den Goorbergh, M. van Smeden, D. Timmerman, B. Van Calster, "The harm of class imbalance corrections for
    risk prediction models: illustration and simulation using logistic regression", Journal of the American Medical
    Informatics Association, vol. 29, no. 9, pp. 1525-1534, 2022.](https://doi.org/10.1093/jamia/ocac093)  
[^8]: [O. Kachan, A. Savchenko, G. Gusev, "Simplicial SMOTE: Oversampling Solution to the Imbalanced Learning Problem",
    Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining,
    2025.](https://doi.org/10.1145/3690624.3709268)  
[^9]: [G. Douzas, F. Bacao, "Effective data generation for imbalanced learning using conditional generative adversarial
    networks", Expert Systems with Applications, vol. 91, pp. 464-471, 2018.](https://doi.org/10.1016/j.eswa.2017.09.030)  
[^10]: [A. Jolicoeur-Martineau, K. Fatras, T. Kachman, "Generating and imputing tabular data via diffusion and
    flow-based gradient-boosted trees", Proceedings of the 27th International Conference on Artificial Intelligence and
    Statistics, PMLR 238, pp. 1288-1296, 2024.](https://proceedings.mlr.press/v238/jolicoeur-martineau24a.html)  
[^11]: [D. S. Watson, K. Blesch, J. Kapar, M. N. Wright, "Adversarial random forests for density estimation and
    generative modeling", Proceedings of the 26th International Conference on Artificial Intelligence and Statistics,
    PMLR 206, pp. 5357-5375, 2023.](https://proceedings.mlr.press/v206/watson23a.html)  
[^12]: [A. D'souza, S. M, S. Sarawagi, "Synthetic tabular data generation for imbalanced classification: the surprising
    effectiveness of an overlap class", Proceedings of the AAAI Conference on Artificial Intelligence,
    2025.](https://arxiv.org/abs/2412.15657)  
[^13]: [N. Seedat, N. Huynh, B. van Breugel, M. van der Schaar, "Curated LLM: Synergy of LLMs and data curation for
    tabular augmentation in low-data regimes", Proceedings of the 41st International Conference on Machine Learning,
    PMLR 235, pp. 44060-44092, 2024.](https://proceedings.mlr.press/v235/seedat24a.html)  
[^14]: [Z. Li, H. Zhu, Z. Lu, M. Yin, "Synthetic data generation with large language models for text classification:
    potential and limitations", Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing,
    pp. 10443-10461, 2023.](https://aclanthology.org/2023.emnlp-main.647)  
[^15]: [M. Yuksekgonul, F. Bianchi, J. Boen, S. Liu, P. Lu, Z. Huang, C. Guestrin, J. Zou, "Optimizing generative AI by
    backpropagating language model feedback", Nature, vol. 639, pp. 609-616,
    2025.](https://www.nature.com/articles/s41586-025-08661-4)  
[^16]: [J. Kim, T. Kim, J. Choo, "EPIC: Effective prompting for imbalanced-class data synthesis in tabular data
    classification via large language models", Advances in Neural Information Processing Systems, vol. 37,
    2024.](https://proceedings.neurips.cc/paper_files/paper/2024/hash/37f2f382b1e1f1e887d610e7ea047086-Abstract.html)  
[^17]: [A. Choudhary, C. Thiels, H. Salehinejad, "Synthetic feature augmentation improves generalization performance of
    language models", IEEE Symposium Series on Computational Intelligence, 2025.](https://arxiv.org/abs/2501.06434)  
[^18]: [J. X. Morris, V. Kuleshov, V. Shmatikov, A. M. Rush, "Text embeddings reveal (almost) as much as text",
    Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pp. 12448-12460,
    2023.](https://aclanthology.org/2023.emnlp-main.765)  
