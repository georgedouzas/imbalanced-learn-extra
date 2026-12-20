"""Share the clustering, the distribution, and the generation of samples of the clustering-based samplers."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import warnings
from abc import ABCMeta, abstractmethod
from collections import Counter, OrderedDict
from numbers import Integral, Real
from typing import ClassVar, Self

import numpy as np
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.over_sampling.base import BaseOverSampler
from imblearn.utils import check_sampling_strategy, check_target_type
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.base import BaseEstimator, ClusterMixin, TransformerMixin, _fit_context, clone
from sklearn.exceptions import FitFailedWarning
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import Tags, check_array, check_random_state
from sklearn.utils._param_validation import Interval, RealNotInt
from sklearn.utils.validation import validate_data

from ..._types import (
    Array,
    ClusterClassTuple,
    FeatureArray,
    FeatureLike,
    IntArray,
    InterDistributionDict,
    IntraDistributionDict,
    RandomStateLike,
    SamplingStrategyLike,
    TargetLike,
)
from ...utils import SEED_BOUND, seed_estimator, stack_samples

CLUSTERER_SIZES = [
    Interval(Integral, 1, None, closed='left'),
    Interval(RealNotInt, 0.0, 1.0, closed='both'),
    None,
]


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
    intra_distribution: IntraDistributionDict,
    inter_distribution: InterDistributionDict,
    sampling_strategy: OrderedDict[int, int],
) -> tuple[dict[ClusterClassTuple, int], dict[tuple[ClusterClassTuple, ClusterClassTuple], int]]:
    """Split the samples of each class of the sampling strategy across clusters and cluster pairs."""
    intra_counts: dict[ClusterClassTuple, int] = {}
    inter_counts: dict[tuple[ClusterClassTuple, ClusterClassTuple], int] = {}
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
    intra_counts: dict[ClusterClassTuple, int],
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
    inter_counts: dict[tuple[ClusterClassTuple, ClusterClassTuple], int],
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
        sampling_strategy: SamplingStrategyLike | None,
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
        intra_counts: dict[ClusterClassTuple, int],
        random_state: np.random.RandomState,
    ) -> tuple[FeatureArray, Array] | None:
        """Generate the samples inside clusters."""
        clusters_data = extract_intra_data(X, y, self.labels_, intra_counts)
        return self._cluster_sample(clusters_data, random_state)

    def _inter_sample(
        self: Self,
        X: FeatureArray,
        y: Array,
        inter_counts: dict[tuple[ClusterClassTuple, ClusterClassTuple], int],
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
                seed_estimator(estimator, self.random_state_)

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


class BaseDistributor(BaseEstimator):
    """The base class for distributors.

    A distributor sets the proportion of samples to be generated inside each cluster and between clusters. Warning: This
    class should not be used directly. Use the derive classes instead.
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {}
    _dtype: ClassVar[str | None] = None

    def __sklearn_tags__(self: Self) -> Tags:
        """Declare that the distributor accepts sparse input, and strings when it does not require numeric data."""
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = True
        tags.input_tags.string = self._dtype is None
        return tags

    def _intra_distribute(
        self: Self,
        X: FeatureArray,
        y: Array,
        labels: IntArray | None,
        neighbors: IntArray | None,
    ) -> Self:
        return self

    def _inter_distribute(
        self: Self,
        X: FeatureArray,
        y: Array,
        labels: IntArray | None,
        neighbors: IntArray | None,
    ) -> Self:
        return self

    def _validate_fitting(self: Self) -> Self:
        # Check labels
        if len(self.labels_) != self.n_samples_:
            msg = (
                f'Number of labels should be equal to the number of samples. '
                f'Got {len(self.labels_)} and {self.n_samples_} instead.'
            )
            raise ValueError(msg)

        # Check neighbors
        if not set(self.labels_).issuperset(self.neighbors_.flatten()):
            masg = 'Attribute `neighbors_` contains unknown labels.'
            raise ValueError(masg)
        unique_neighbors = {tuple(set(pair)) for pair in self.neighbors_}
        if len(unique_neighbors) < len(self.neighbors_):
            msg = 'Elements of `neighbors_` attribute are not unique.'
            raise ValueError(msg)

        # Check distribution
        proportions = {
            class_label: 0.0
            for class_label in self.unique_class_labels_
            if class_label not in self.majority_class_labels_
        }
        for (_, class_label), proportion in self.intra_distribution_.items():
            proportions[class_label] += proportion
        for (
            ((cluster_label1, class_label1), (cluster_label2, class_label2)),
            proportion,
        ) in self.inter_distribution_.items():
            if class_label1 != class_label2:
                multi_label = (
                    (cluster_label1, class_label1),
                    (cluster_label2, class_label2),
                )
                msg = (
                    'Multi-labels for neighboring cluster pairs should '
                    f'have a common class label. Got {multi_label} instead.'
                )
                raise ValueError(msg)
            proportions[class_label1] += proportion
        if not all(np.isclose(val, 0) or np.isclose(val, 1) for val in proportions.values()):
            msg = (
                'Intra-distribution and inter-distribution sum of proportions for each '
                f'class label should be either equal to 0 or 1. Got {proportions} instead.'
            )
            raise ValueError(msg)

        return self

    def _fit(
        self: Self,
        X: FeatureArray,
        y: Array,
        labels: IntArray | None,
        neighbors: IntArray | None,
    ) -> Self:
        if labels is not None:
            self._intra_distribute(X, y, labels, neighbors)
        if neighbors is not None:
            self._inter_distribute(X, y, labels, neighbors)
        return self

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(
        self: Self,
        X: FeatureLike,
        y: TargetLike,
        labels: IntArray | None = None,
        neighbors: IntArray | None = None,
    ) -> Self:
        """Generate the intra-label and inter-label distribution.

        Args:
            X:
                Matrix containing the data which have to be sampled.

            y:
                Corresponding label for each sample in X.
            labels:
                Labels of each sample.
            neighbors:
                An array that contains all neighboring pairs. Each row is
                a unique neighboring pair.

        Returns:
            The object itself.
        """
        # Check data
        X_array: FeatureArray
        y_array: Array
        X_array, y_array = validate_data(self, X, y, dtype=self._dtype, accept_sparse=['csr', 'csc'])

        # Set statistics
        counts: dict[int, int] = dict(Counter(y_array))
        self.majority_class_labels_: list[int] = [
            class_label
            for class_label, class_label_count in counts.items()
            if class_label_count == max(counts.values())
        ]
        self.unique_cluster_labels_ = np.unique(labels) if labels is not None else np.array(0, dtype=int)
        self.unique_class_labels_ = np.unique(y_array)
        self.n_samples_ = X_array.shape[0]

        # Set default attributes
        self.labels_ = np.repeat(0, X_array.shape[0]) if labels is None else check_array(labels, ensure_2d=False)
        self.neighbors_ = np.empty((0, 2), dtype=int) if neighbors is None else check_array(neighbors, ensure_2d=False)
        self.intra_distribution_: IntraDistributionDict = {
            (0, class_label): 1.0
            for class_label in np.unique(y_array)
            if class_label not in self.majority_class_labels_
        }
        self.inter_distribution_: InterDistributionDict = {}

        # Fit distributor
        self._fit(X_array, y_array, labels, neighbors)

        # Validate fitting procedure
        self._validate_fitting()

        return self


class BaseClusterSMOTE(BaseClusterOverSampler):
    """Combine a clusterer of a fixed type with a variant of SMOTE and the density distributor.

    A subclass names in `_clusterer_param` the parameter that holds the clusterer, the number of clusters, or their
    share of the samples, and implements `_make_oversampler`, `_make_clusterer`, and `_make_distributor`.
    """

    _clusterer_param: ClassVar[str]
    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseClusterOverSampler._parameter_constraints,
        'k_neighbors': SMOTE._parameter_constraints['k_neighbors'],
    }

    @abstractmethod
    def __init__(
        self: Self,
        sampling_strategy: SamplingStrategyLike,
        random_state: RandomStateLike,
        k_neighbors: NearestNeighbors | int,
        raise_error: bool,
        n_jobs: int | None,
    ) -> None:
        super().__init__(
            sampling_strategy=sampling_strategy,
            random_state=random_state,
            raise_error=raise_error,
            n_jobs=n_jobs,
        )
        self.k_neighbors = k_neighbors

    @abstractmethod
    def _make_oversampler(self: Self) -> BaseOverSampler:
        """Return the variant of SMOTE that runs inside and between clusters."""

    @abstractmethod
    def _make_clusterer(self: Self, n_clusters: float | None) -> ClusterMixin:
        """Return the clusterer, of its default size when the number of clusters is `None`."""

    @abstractmethod
    def _make_distributor(self: Self) -> BaseDistributor:
        """Return the distributor of the samples across the clusters."""

    def _check_estimators(self: Self, X: FeatureArray, y: Array) -> Self:
        """Set the oversampler, the clusterer of the given type, number, or share of clusters, and the distributor."""
        clusterer = getattr(self, self._clusterer_param)
        self.oversampler_ = self._make_oversampler()
        if clusterer is None:
            self.clusterer_ = self._make_clusterer(None)
        elif isinstance(clusterer, Integral):
            self.clusterer_ = self._make_clusterer(int(clusterer))
        elif isinstance(clusterer, Real):
            self.clusterer_ = self._make_clusterer((X.shape[0] - 1) * clusterer + 1)
        else:
            self.clusterer_ = clone(clusterer)
        self.distributor_ = self._make_distributor()
        return self
