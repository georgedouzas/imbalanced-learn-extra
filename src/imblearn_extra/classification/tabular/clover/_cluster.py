"""Oversample inside and between the clusters of the data."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import warnings
from abc import ABCMeta, abstractmethod
from collections import Counter, OrderedDict
from numbers import Integral
from typing import ClassVar, Self

import numpy as np
from imblearn.over_sampling import RandomOverSampler
from imblearn.over_sampling.base import BaseOverSampler
from imblearn.pipeline import Pipeline
from imblearn.utils import check_sampling_strategy, check_target_type
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.base import ClusterMixin, TransformerMixin, _fit_context, clone
from sklearn.exceptions import FitFailedWarning
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import Tags, check_random_state, get_tags
from sklearn.utils._param_validation import HasMethods
from sklearn.utils.validation import validate_data

from ...._types import (
    Array,
    ClusterClass,
    FeatureArray,
    FeatureLike,
    IntArray,
    InterDistribution,
    IntraDistribution,
    RandomStateLike,
    SamplingStrategy,
    TargetLike,
)
from ....utils import SEED_BOUND, seed_unseeded, stack_samples
from ._distribution import BaseDistributor, DensityDistributor


def _apportion(total: int, weights: list[float]) -> list[int]:
    """Split a number of samples by weights so the parts sum to it exactly."""
    quotas = [total * weight for weight in weights]
    counts = [int(np.floor(quota)) for quota in quotas]
    remaining = total - sum(counts)
    by_remainder = sorted(range(len(quotas)), key=lambda index: counts[index] - quotas[index])
    for index in by_remainder[:remaining]:
        counts[index] += 1
    return counts


def _apportion_samples(
    intra_distribution: IntraDistribution,
    inter_distribution: InterDistribution,
    sampling_strategy: OrderedDict[int, int],
) -> tuple[dict[ClusterClass, int], dict[tuple[ClusterClass, ClusterClass], int]]:
    """Split the samples of each class of the sampling strategy across clusters and cluster pairs."""
    intra_counts: dict[ClusterClass, int] = {}
    inter_counts: dict[tuple[ClusterClass, ClusterClass], int] = {}
    for class_label, n_samples in sampling_strategy.items():
        intra_keys = [multi_label for multi_label in intra_distribution if multi_label[1] == class_label]
        inter_keys = [multi_labels for multi_labels in inter_distribution if multi_labels[0][1] == class_label]
        if n_samples == 0 or not intra_keys + inter_keys:
            continue
        weights = [intra_distribution[key] for key in intra_keys] + [inter_distribution[key] for key in inter_keys]
        counts = _apportion(n_samples, weights)
        intra_counts.update(zip(intra_keys, counts[: len(intra_keys)], strict=True))
        inter_counts.update(zip(inter_keys, counts[len(intra_keys) :], strict=True))
    return intra_counts, inter_counts


def modify_nn(n_neighbors: NearestNeighbors | int, n_samples: int) -> NearestNeighbors | int:
    """Limit the number of neighbors to the ones the samples have.

    An integer does not count the sample itself among its neighbors, while a `NearestNeighbors` object does, as in
    imbalanced-learn. The limit is therefore one higher for an object.

    Args:
        n_neighbors:
            The `NearestNeighbors` object or number.
        n_samples:
            The number of samples.

    Returns:
        The modified `NearestNeighbors` object or number.
    """
    if isinstance(n_neighbors, NearestNeighbors):
        n_neighbors = (
            clone(n_neighbors).set_params(n_neighbors=n_samples)
            if n_neighbors.n_neighbors > n_samples
            else clone(n_neighbors)
        )
    elif isinstance(n_neighbors, int) and n_neighbors >= n_samples:
        n_neighbors = n_samples - 1
    return n_neighbors


def clone_modify(oversampler: BaseOverSampler, class_label: int, y_in_cluster: Array) -> BaseOverSampler:
    """Clone and modify attributes of oversampler for corner cases.

    Args:
        oversampler:
            The oversampler to modify its attributes.
        class_label:
            The class label.
        y_in_cluster:
            The data of the target in the cluster.

    Returns:
        A cloned oversampler with modified number of nearest neighbors.
    """
    # Clone oversampler
    oversampler = clone(oversampler)

    # Not modify attributes case
    if isinstance(oversampler, RandomOverSampler):
        return oversampler

    # Select and modify oversampler
    y_in_cluster_count: dict[int, int] = dict(Counter(y_in_cluster))
    n_minority_samples = y_in_cluster_count[class_label]
    if n_minority_samples == 1:
        oversampler = RandomOverSampler(random_state=getattr(oversampler, 'random_state', None))
    else:
        if hasattr(oversampler, 'k_neighbors'):
            oversampler.k_neighbors = modify_nn(oversampler.k_neighbors, n_minority_samples)
        if hasattr(oversampler, 'm_neighbors'):
            oversampler.m_neighbors = modify_nn(oversampler.m_neighbors, y_in_cluster.size)
        if hasattr(oversampler, 'n_neighbors'):
            oversampler.n_neighbors = modify_nn(oversampler.n_neighbors, n_minority_samples)
    return oversampler


def extract_intra_data(
    X: FeatureArray,
    y: Array,
    cluster_labels: IntArray,
    intra_counts: dict[ClusterClass, int],
) -> list[tuple[dict[int, int], FeatureArray, Array]]:
    """Extract data for each filtered cluster.

    Args:
        X:
            The input data.
        y:
            The targets.
        cluster_labels:
            The cluster labels.
        intra_counts:
            The number of samples to generate inside each cluster, by cluster and class label.

    Returns:
        The intra-clusters data.
    """
    majority_class_label = Counter(y).most_common()[0][0]
    clusters_data = []
    for (cluster_label, class_label), n_minority_samples in intra_counts.items():
        if n_minority_samples == 0:
            continue
        mask = (cluster_labels == cluster_label) & (np.isin(y, [majority_class_label, class_label]))
        rows = np.flatnonzero(mask)
        clusters_data.append(({class_label: n_minority_samples}, X[rows], y[rows]))
    return clusters_data


def extract_inter_data(
    X: FeatureArray,
    y: Array,
    cluster_labels: IntArray,
    inter_counts: dict[tuple[ClusterClass, ClusterClass], int],
    random_state: np.random.RandomState,
) -> list[tuple[dict[int, int], FeatureArray, Array]]:
    """Extract data between filtered clusters.

    Args:
        X:
            The input data.
        y:
            The targets.
        cluster_labels:
            The cluster labels.
        inter_counts:
            The number of samples to generate between each pair of clusters, by cluster and class labels.
        random_state:
            Control the randomization of the algorithm.

    Returns:
        The inter-clusters data.
    """
    majority_class_label = Counter(y).most_common()[0][0]
    clusters_data = []
    for (
        ((cluster_label1, class_label1), (cluster_label2, class_label2)),
        n_minority_samples,
    ) in inter_counts.items():
        rows1 = np.flatnonzero((cluster_labels == cluster_label1) & np.isin(y, [majority_class_label, class_label1]))
        rows2 = np.flatnonzero((cluster_labels == cluster_label2) & np.isin(y, [majority_class_label, class_label2]))
        minority_rows1, majority_rows1 = (
            rows1[y[rows1] != majority_class_label],
            rows1[y[rows1] == majority_class_label],
        )
        minority_rows2, majority_rows2 = (
            rows2[y[rows2] != majority_class_label],
            rows2[y[rows2] == majority_class_label],
        )
        for _ in range(n_minority_samples):
            ind1, ind2 = (
                random_state.randint(0, minority_rows1.size),
                random_state.randint(0, minority_rows2.size),
            )
            rows = np.hstack(([minority_rows1[ind1], minority_rows2[ind2]], majority_rows1, majority_rows2))
            X_in_clusters, y_in_clusters = X[rows], y[rows]
            clusters_sampling_strategy = {class_label1: 1}
            clusters_data.append((clusters_sampling_strategy, X_in_clusters, y_in_clusters))
    return clusters_data


def generate_in_cluster(
    oversampler: BaseOverSampler,
    transformer: TransformerMixin,
    cluster_sampling_strategy: dict[int, int],
    X_in_cluster: FeatureArray,
    y_in_cluster: Array,
    random_state: int | None = None,
) -> tuple[FeatureArray, Array]:
    """Generate intra-cluster or inter-cluster new samples.

    Args:
        oversampler:
            Oversampler to apply to each selected cluster.
        transformer:
            Transformer to apply before oversampling.
        cluster_sampling_strategy:
            The sampling strategy in the cluster.
        X_in_cluster:
            The input data in the cluster.
        y_in_cluster:
            The targets in the cluster.
        random_state:
            The seed of the clone of the oversampler used in the cluster, when the oversampler has a `random_state`. If
            `None`, the clone keeps the seed of the oversampler.

    Returns:
        X_new:
            The generated.
        y_new:
            The corresponding label of resampled data.
    """

    # Create oversampler for specific cluster and class
    class_label = next(iter(cluster_sampling_strategy.keys()))
    oversampler = clone_modify(oversampler, class_label, y_in_cluster)
    if random_state is not None and 'random_state' in oversampler.get_params(deep=False):
        oversampler.set_params(random_state=random_state)
    oversampler.sampling_strategy_ = cluster_sampling_strategy
    oversampler.n_features_in_ = X_in_cluster.shape[1]

    # Resample cluster and class data
    X_res, y_res = oversampler._fit_resample(
        transformer.transform(X_in_cluster) if transformer is not None else X_in_cluster,
        y_in_cluster,
    )

    # Filter only new data, in a sparse format that supports row slicing whatever the oversampler returned
    if sparse.issparse(X_res):
        X_res = X_res.tocsr()
    X_new, y_new = X_res[X_in_cluster.shape[0] :], y_res[y_in_cluster.shape[0] :]

    return X_new, y_new


class BaseClusterOverSampler(BaseOverSampler, metaclass=ABCMeta):
    """Cluster the data, distribute the samples across the clusters, and oversample inside and between them.

    A subclass implements `_check_estimators`, which sets `oversampler_`, `clusterer_`, and `distributor_`. It overrides
    `_accepts_sparse` and `_accepts_strings` when its estimators accept such data.
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseOverSampler._parameter_constraints,
        'raise_error': ['boolean'],
        'n_jobs': [Integral, None],
    }

    @abstractmethod
    def __init__(
        self: Self,
        sampling_strategy: SamplingStrategy | None,
        random_state: RandomStateLike,
        raise_error: bool,
        n_jobs: int | None,
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.random_state = random_state
        self.raise_error = raise_error
        self.n_jobs = n_jobs

    def __sklearn_tags__(self: Self) -> Tags:
        """Declare sparse and string support only when the inner estimators support them."""
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = self._accepts_sparse()
        tags.input_tags.string = self._accepts_strings()
        return tags

    def _accepts_sparse(self: Self) -> bool:
        """Return whether the inner estimators accept sparse input."""
        return False

    def _accepts_strings(self: Self) -> bool:
        """Return whether the oversampler accepts strings."""
        return False

    @abstractmethod
    def _check_estimators(self: Self, X: FeatureArray, y: Array) -> Self:
        """Set the oversampler, the clusterer, and the distributor.

        Args:
            X:
                The data.

            y:
                The classes.

        Returns:
            The sampler.
        """

    def _clustering_data(self: Self, X: FeatureArray, y: Array) -> FeatureArray:
        """Return the data in the space of the clusterer and the distributor."""
        return X

    def _sampling_transformer(self: Self) -> TransformerMixin | None:
        """Return the fitted transformer to the space of the oversampler, or `None` for the original features."""
        return None

    def _check_X_y(  # noqa: N802
        self: Self,
        X: FeatureLike,
        y: TargetLike,
        accept_sparse: list[str] | None = None,
    ) -> tuple[FeatureArray, Array, bool]:
        """Validate the data, keeping strings only when the oversampler accepts them."""
        y, binarize_y = check_target_type(y, indicate_one_vs_all=True)
        X_array: FeatureArray
        y_array: Array
        X_array, y_array = validate_data(
            self,
            X=X,
            y=y,
            reset=True,
            accept_sparse=['csr', 'csc'] if accept_sparse is None else accept_sparse,
            dtype=None if self._accepts_strings() else 'numeric',
        )
        return X_array, y_array, binarize_y

    def _cluster_sample(
        self: Self,
        clusters_data: list[tuple[dict[int, int], FeatureArray, Array]],
        random_state: np.random.RandomState,
    ) -> tuple[FeatureArray, Array] | None:
        """Generate the samples of each cluster in parallel, each with a seed of its own."""
        seeds = random_state.randint(SEED_BOUND, size=len(clusters_data))
        generated_data = Parallel(n_jobs=self.n_jobs)(
            delayed(generate_in_cluster)(self.oversampler_, self._sampling_transformer(), *data, random_state=seed)
            for seed, data in zip(seeds, clusters_data, strict=True)
        )
        if generated_data:
            X_generated, y_generated = zip(*generated_data, strict=True)
            return stack_samples(X_generated[0], list(X_generated[1:])), np.concatenate(y_generated)
        return None

    def _intra_sample(
        self: Self,
        X: FeatureArray,
        y: Array,
        intra_counts: dict[ClusterClass, int],
        random_state: np.random.RandomState,
    ) -> tuple[FeatureArray, Array] | None:
        """Generate the samples inside clusters."""
        clusters_data = extract_intra_data(X, y, self.labels_, intra_counts)
        return self._cluster_sample(clusters_data, random_state)

    def _inter_sample(
        self: Self,
        X: FeatureArray,
        y: Array,
        inter_counts: dict[tuple[ClusterClass, ClusterClass], int],
        random_state: np.random.RandomState,
    ) -> tuple[FeatureArray, Array] | None:
        """Generate the samples between neighboring clusters."""
        clusters_data = extract_inter_data(X, y, self.labels_, inter_counts, self.random_state_)
        return self._cluster_sample(clusters_data, random_state)

    def _check_sampling_strategy(self: Self, y: Array) -> Self:
        """Set the number of samples to generate per class from the strategy of the oversampler."""
        self.sampling_strategy_ = check_sampling_strategy(
            self.oversampler_.sampling_strategy,
            y,
            self._sampling_type,
        )
        return self

    def _check(self: Self, X: FeatureArray, y: Array) -> Self:
        """Set the random state, the inner estimators, and the sampling strategy."""
        # Check random state
        self.random_state_ = check_random_state(self.random_state)

        # Check sparse input against the declared support
        if sparse.issparse(X) and not self._accepts_sparse():
            msg = f'{type(self).__name__} needs dense input, as its clusterer or oversampler rejects sparse data.'
            raise TypeError(msg)

        # Check estimators and sampling strategy
        self._check_estimators(X, y)._check_sampling_strategy(y)

        # Seed the inner estimators that have no seed of their own
        for estimator in (self.oversampler_, self.clusterer_):
            if estimator is not None:
                seed_unseeded(estimator, self.random_state_)

        return self

    def _fit(self: Self, X: FeatureArray, y: Array, **fit_params: object) -> Self:
        """Fit the clusterer and the distributor in the clustering space."""
        X_clustering = self._clustering_data(X, y)

        # Fit clusterer
        if self.clusterer_ is not None:
            self.clusterer_.fit(X_clustering, y, **fit_params)

        # Extract labels and neighbors
        self.labels_ = getattr(self.clusterer_, 'labels_', np.zeros(X.shape[0], dtype=int))
        self.neighbors_ = getattr(self.clusterer_, 'neighbors_', None)

        # fit distributor
        self.distributor_.fit(X_clustering, y, labels=self.labels_, neighbors=self.neighbors_)

        return self

    def _fit_resample(
        self: Self,
        X: FeatureArray,
        y: Array,
        **fit_params: object,
    ) -> tuple[FeatureArray, Array]:
        """Fit the clusterer and the distributor, then generate the samples inside and between clusters."""
        self._check(X, y)
        if not any(self.sampling_strategy_.values()):
            return X, y
        return self._fit(X, y, **fit_params)._generate_samples(X, y)

    def _generate_samples(self: Self, X: FeatureArray, y: Array) -> tuple[FeatureArray, Array]:
        """Generate the samples inside and between clusters, following the fitted distribution."""

        # Split the samples of each class across clusters and cluster pairs
        intra_counts, inter_counts = _apportion_samples(
            self.distributor_.intra_distribution_,
            self.distributor_.inter_distribution_,
            self.sampling_strategy_,
        )

        # Case when no samples are generated
        if not any(intra_counts.values()) and not any(inter_counts.values()):
            msg = 'No samples were generated. Try to modify the parameters of the clusterer or distributor.'
            if self.raise_error:
                raise ValueError(msg)
            warnings.warn(msg, FitFailedWarning, stacklevel=1)

        # Draw the seeds of the cluster jobs from the oversampler's random state
        random_state = check_random_state(
            self.oversampler_.get_params(deep=False).get('random_state', self.random_state_),
        )

        # Generate the samples inside and between clusters
        samples = [
            self._intra_sample(X, y, intra_counts, random_state),
            self._inter_sample(X, y, inter_counts, random_state),
        ]
        X_new = [block[0] for block in samples if block is not None]
        y_new = [block[1] for block in samples if block is not None]

        # Set the sampling strategy to the generated counts
        self.sampling_strategy_ = OrderedDict(sorted(Counter(np.concatenate([y[:0], *y_new]).tolist()).items()))

        # Append the samples to the data, in the space of the oversampler
        transformer = self._sampling_transformer()
        X_original = X if transformer is None else transformer.transform(X)
        return stack_samples(X_original, X_new), np.hstack([y, *y_new])

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self: Self, X: FeatureLike, y: TargetLike) -> Self:
        """Check inputs and statistics of the sampler.

        You should use `fit_resample` to generate the synthetic data.

        Args:
            X:
                Data array.
            y:
                Target array.

        Returns:
            self:
                Return the instance itself.
        """
        X_array: FeatureArray
        y_array: Array
        X_array, y_array, _ = self._check_X_y(X, y)
        self._check(X_array, y_array)
        return self


class ClusterOverSampler(BaseClusterOverSampler):
    """A class that handles clustering-based oversampling.

    Any combination of oversampler, clusterer and distributor can
    be used.

    Read more in the [user_guide].

    Args:
        oversampler:
            Oversampler to apply to each selected cluster.

            - When an oversampler is given, it generates samples from the original features.

            - When an imbalanced-learn `Pipeline` is given, its last step is the
            oversampler, and the steps before it map the data to the space the samples
            are generated in. The clusterer still works on the original features, and the
            original samples are returned transformed, as the pipeline alone returns them.

        clusterer:
            Clusterer to apply to input space before oversampling.

            - When `None`, it corresponds to a clusterer that assigns
            a single cluster to all the samples equivalent to no clustering.

            - When clusterer is given, it applies clustering to the input space. Then
            oversampling is applied inside each cluster and between clusters.

        distributor:
            Distributor to distribute the generated samples per cluster label.

            - When `None` and a clusterer is provided then it corresponds to the
            density distributor. If clusterer is also `None` than the distributor
            does not affect the over-sampling procedure.

            - When distributor object is provided, it is used to distribute the
            generated samples to the clusters.

        raise_error:
            Raise an error when no samples are generated.

            - If `True`, it raises an error when no filtered clusters are
            identified and therefore no samples are generated.

            - If `False`, it displays a warning.

        random_state:
            Control the randomization of the algorithm.

            - If `int`, it is the seed used by the random number
            generator.
            - If `np.random.RandomState` instance, it is the random number
            generator.
            - If `None`, the random number generator is the `RandomState`
            instance used by `np.random`.

        n_jobs:
            Number of CPU cores used.

            - If `None`, it means `1` unless in a `joblib.parallel_backend` context.

            - If `-1` means using all processors.

        sampling_strategy:
            Sampling information to resample the data set.

            - When `float`, it corresponds to the desired ratio of the number of
            samples in the minority class over the number of samples in the
            majority class after resampling. It is only available for binary
            classification.

            - When `str`, specify the class targeted by the resampling. The
            number of samples in the different classes will be equalized.
            Possible choices are:
                - `'minority'`: resample only the minority class.
                - `'not minority'`: resample all classes but the minority class.
                - `'not majority'`: resample all classes but the majority class.
                - `'all'`: resample all classes.
                - `'auto'`: equivalent to `'not majority'`.

            - When `dict`, the keys correspond to the targeted classes. The
            values correspond to the desired number of samples for each targeted
            class.

            - When callable, function taking `y` and returns a `dict`. The keys
            correspond to the targeted classes. The values correspond to the
            desired number of samples for each class.

            - When `None`, the sampling strategy of the `oversampler` is used.

            A value other than `None` overrides the sampling strategy of the `oversampler`.

        transformer:
            Transformer that maps the data to the space the clusterer and the
            distributor work in, while the oversampler generates samples from
            the original features.

            - When `None`, the clusterer works on the original features.

            - When a transformer is given, it is fitted on the data and the targets,
            for example a `ColumnTransformer` that encodes the categorical features
            of mixed data for an oversampler such as `SMOTENC`.

    Attributes:
        oversampler_ (imblearn.over_sampling.base.BaseOverSampler):
            A fitted clone of the `oversampler` parameter, or of its last step when it is a pipeline.

        pipeline_transformer_ (imblearn.pipeline.Pipeline):
            A fitted clone of the steps before the oversampler when the `oversampler`
            parameter is a pipeline, or `None` otherwise.

        transformer_ (sklearn.base.TransformerMixin):
            A fitted clone of the `transformer` parameter or `None` when a
            transformer is not given.

        clusterer_ (sklearn.base.ClusterMixin):
            A fitted clone of the `clusterer` parameter or `None` when a
            clusterer is not given.

        distributor_ (imblearn_extra.classification.tabular.clover.BaseDistributor):
            A fitted clone of the `distributor` parameter or a fitted instance of
            the `DensityDistributor` when a distributor is not given.

        labels_ (numpy.ndarray):
            Cluster labels of each sample.

        neighbors_ (numpy.ndarray):
            An array that contains all neighboring pairs with each row being
            a unique neighboring pair. It is `None` when the clusterer does not
            support this attribute.

        random_state_ (np.random.RandomState):
            An instance of `np.random.RandomState` class.

        sampling_strategy_ (dict[int, int]):
            Actual sampling strategy.

    Examples:
        >>> import numpy as np
        >>> from collections import Counter
        >>> from imblearn_extra.classification.tabular.clover import ClusterOverSampler
        >>> from sklearn.datasets import make_classification
        >>> from sklearn.cluster import KMeans
        >>> from imblearn.over_sampling import SMOTE
        >>> np.set_printoptions(legacy='1.25')
        >>> X, y = make_classification(random_state=0, n_classes=2, weights=[0.9, 0.1])
        >>> print('Original dataset shape %s' % Counter(y))
        Original dataset shape Counter({0: 90, 1: 10})
        >>> cluster_oversampler = ClusterOverSampler(
        ... oversampler=SMOTE(random_state=5),
        ... clusterer=KMeans(random_state=10, n_init='auto'))
        >>> X_res, y_res = cluster_oversampler.fit_resample(X, y)
        >>> print('Resampled dataset shape %s' % Counter(y_res))
        Resampled dataset shape Counter({0: 90, 1: 90})
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseClusterOverSampler._parameter_constraints,
        'sampling_strategy': [*BaseOverSampler._parameter_constraints['sampling_strategy'], None],
        'oversampler': [HasMethods(['fit_resample'])],
        'clusterer': [HasMethods(['fit']), None],
        'distributor': [HasMethods(['fit']), None],
        'transformer': [HasMethods(['fit', 'transform']), None],
    }

    def __init__(
        self: Self,
        oversampler: BaseOverSampler,
        clusterer: ClusterMixin | None = None,
        distributor: BaseDistributor | None = None,
        raise_error: bool = True,
        random_state: RandomStateLike = None,
        n_jobs: int | None = None,
        sampling_strategy: SamplingStrategy | None = None,
        transformer: TransformerMixin | None = None,
    ) -> None:
        super().__init__(
            sampling_strategy=sampling_strategy,
            random_state=random_state,
            raise_error=raise_error,
            n_jobs=n_jobs,
        )
        self.oversampler = oversampler
        self.clusterer = clusterer
        self.distributor = distributor
        self.transformer = transformer

    def _accepts_sparse(self: Self) -> bool:
        """Return whether the oversampler and the clusterer accept sparse input."""
        clusterer_accepts_sparse = self.clusterer is None or get_tags(self.clusterer).input_tags.sparse
        return bool(get_tags(self.oversampler).input_tags.sparse and clusterer_accepts_sparse)

    def _accepts_strings(self: Self) -> bool:
        """Return whether the oversampler accepts strings, which the transformer maps to the clustering space."""
        return bool(get_tags(self.oversampler).input_tags.string)

    def _check_estimators(self: Self, X: FeatureArray, y: Array) -> Self:
        """Clone the given estimators, and split a pipeline into its transformer and its oversampler."""
        # Check transformer and oversampler
        self.transformer_: TransformerMixin | None = None if self.transformer is None else clone(self.transformer)
        self.pipeline_transformer_: TransformerMixin | None = None
        oversampler = self.oversampler
        if isinstance(oversampler, Pipeline):
            if len(oversampler.steps) > 1:
                self.pipeline_transformer_ = clone(Pipeline(oversampler.steps[:-1])).fit(X, y)
            oversampler = oversampler.steps[-1][-1]
        self.oversampler_ = clone(oversampler)

        # Override the sampling strategy of the oversampler when one is given
        if self.sampling_strategy is not None:
            self.oversampler_.set_params(sampling_strategy=self.sampling_strategy)

        # Check clusterer and distributor
        if self.clusterer is None and self.distributor is not None:
            msg = (
                'Distributor was found but clusterer is set to `None`. '
                'Either set parameter `distributor` to `None` or use a clusterer.'
            )
            raise ValueError(msg)
        elif self.clusterer is None and self.distributor is None:
            self.clusterer_ = None
            self.distributor_ = BaseDistributor()
        else:
            self.clusterer_ = clone(self.clusterer)
            self.distributor_ = DensityDistributor() if self.distributor is None else clone(self.distributor)
        return self

    def _clustering_data(self: Self, X: FeatureArray, y: Array) -> FeatureArray:
        """Return the data mapped by the transformer, when one is given."""
        return X if self.transformer_ is None else self.transformer_.fit_transform(X, y)

    def _sampling_transformer(self: Self) -> TransformerMixin | None:
        """Return the fitted steps before the oversampler, when the oversampler is a pipeline."""
        return self.pipeline_transformer_
