"""Implementation of the main class for clustering-based oversampling."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import warnings
from collections import Counter, OrderedDict
from collections.abc import Callable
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

from ..._types import (
    FeatureArray,
    InputData,
    InterDistribution,
    IntraDistribution,
    Labels,
    MultiLabel,
    TargetArray,
    Targets,
)
from ._density import DensityDistributor
from ._distribution import BaseDistributor


def _seed(estimator: BaseOverSampler, seed: int) -> BaseOverSampler:
    """Return a clone of the estimator with its random state set to the seed, when it has one."""
    estimator = clone(estimator)
    if 'random_state' in estimator.get_params(deep=False):
        estimator.set_params(random_state=seed)
    return estimator


def _vstack(blocks: list[FeatureArray]) -> FeatureArray:
    """Stack data blocks vertically, keeping the sparse type and format of the first block."""
    if isinstance(blocks[0], np.ndarray):
        return np.vstack(blocks)
    return type(blocks[0])(sparse.vstack(blocks, format=blocks[0].format))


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
) -> tuple[dict[MultiLabel, int], dict[tuple[MultiLabel, MultiLabel], int]]:
    """Split the samples of each class of the sampling strategy across clusters and cluster pairs."""
    intra_counts: dict[MultiLabel, int] = {}
    inter_counts: dict[tuple[MultiLabel, MultiLabel], int] = {}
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
    """Modify the nearest neighbors object.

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
            clone(n_neighbors).set_params(n_neighbors=n_samples - 1)
            if n_neighbors.n_neighbors >= n_samples
            else clone(n_neighbors)
        )
    elif isinstance(n_neighbors, int) and n_neighbors >= n_samples:
        n_neighbors = n_samples - 1
    return n_neighbors


def clone_modify(oversampler: BaseOverSampler, class_label: int, y_in_cluster: TargetArray) -> BaseOverSampler:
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
    y: TargetArray,
    cluster_labels: Labels,
    intra_counts: dict[MultiLabel, int],
) -> list[tuple[dict[int, int], FeatureArray, TargetArray]]:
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
    y: TargetArray,
    cluster_labels: Labels,
    inter_counts: dict[tuple[MultiLabel, MultiLabel], int],
    random_state: np.random.RandomState,
) -> list[tuple[dict[int, int], FeatureArray, TargetArray]]:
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
    y_in_cluster: TargetArray,
) -> tuple[FeatureArray, TargetArray]:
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

    Returns:
        X_new:
            The generated.
        y_new:
            The corresponding label of resampled data.
    """

    # Create oversampler for specific cluster and class
    class_label = next(iter(cluster_sampling_strategy.keys()))
    oversampler = clone_modify(oversampler, class_label, y_in_cluster)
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


class ClusterOverSampler(BaseOverSampler):
    """A class that handles clustering-based oversampling.

    Any combination of oversampler, clusterer and distributor can
    be used.

    Read more in the [user_guide].

    Args:
        oversampler:
            Oversampler to apply to each selected cluster.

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
            A fitted clone of the `oversampler` parameter.

        transformer_ (sklearn.base.TransformerMixin):
            A fitted clone of the `transformer` parameter or `None` when a
            transformer is not given.

        clusterer_ (sklearn.base.ClusterMixin):
            A fitted clone of the `clusterer` parameter or `None` when a
            clusterer is not given.

        distributor_ (imblearn_extra.tabular.clover.BaseDistributor):
            A fitted clone of the `distributor` parameter or a fitted instance of
            the `DensityDistributor` when a distributor is not given.

        labels_ (Labels):
            Cluster labels of each sample.

        neighbors_ (Neighbors):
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
        >>> from imblearn_extra.tabular.clover import ClusterOverSampler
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
        **BaseOverSampler._parameter_constraints,
        'sampling_strategy': [*BaseOverSampler._parameter_constraints['sampling_strategy'], None],
        'oversampler': [HasMethods(['fit_resample'])],
        'clusterer': [HasMethods(['fit']), None],
        'distributor': [HasMethods(['fit_distribute']), None],
        'raise_error': ['boolean'],
        'n_jobs': [Integral, None],
        'transformer': [HasMethods(['fit', 'transform']), None],
    }

    def __init__(
        self: Self,
        oversampler: BaseOverSampler,
        clusterer: ClusterMixin | None = None,
        distributor: BaseDistributor | None = None,
        raise_error: bool = True,
        random_state: np.random.RandomState | int | None = None,
        n_jobs: int | None = None,
        sampling_strategy: dict[int, int] | str | float | Callable[[TargetArray], dict[int, int]] | None = None,
        transformer: TransformerMixin | None = None,
    ) -> None:
        self.oversampler = oversampler
        self.clusterer = clusterer
        self.distributor = distributor
        self.raise_error = raise_error
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.sampling_strategy = sampling_strategy
        self.transformer = transformer

    def __sklearn_tags__(self: Self) -> Tags:
        """Declare sparse and string support only when the inner estimators support them."""
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = self._accepts_sparse()
        tags.input_tags.string = self._accepts_strings()
        return tags

    def _accepts_sparse(self: Self) -> bool:
        """Return whether the oversampler and the clusterer accept sparse input."""
        clusterer_accepts_sparse = self.clusterer is None or get_tags(self.clusterer).input_tags.sparse
        return bool(get_tags(self.oversampler).input_tags.sparse and clusterer_accepts_sparse)

    def _accepts_strings(self: Self) -> bool:
        """Return whether the oversampler accepts strings, which the transformer maps to the clustering space."""
        return bool(get_tags(self.oversampler).input_tags.string)

    def _check_X_y(  # noqa: N802
        self: Self,
        X: InputData,
        y: Targets,
        accept_sparse: list[str] | None = None,
    ) -> tuple[FeatureArray, TargetArray, bool]:
        """Validate the data, keeping strings only when the oversampler accepts them."""
        y, binarize_y = check_target_type(y, indicate_one_vs_all=True)
        X_array: FeatureArray
        y_array: TargetArray
        X_array, y_array = validate_data(
            self,
            X=X,
            y=y,
            reset=True,
            accept_sparse=['csr', 'csc'] if accept_sparse is None else accept_sparse,
            dtype=None if self._accepts_strings() else 'numeric',
        )
        return X_array, y_array, binarize_y

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self: Self, X: InputData, y: Targets) -> Self:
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
        y_array: TargetArray
        X_array, y_array, _ = self._check_X_y(X, y)
        self._check(X_array, y_array)
        return self

    def _cluster_sample(
        self: Self,
        clusters_data: list[tuple[dict[int, int], FeatureArray, TargetArray]],
        random_state: np.random.RandomState,
    ) -> tuple[FeatureArray, TargetArray] | None:
        seeds = random_state.randint(np.iinfo(np.int32).max, size=len(clusters_data))
        generated_data = Parallel(n_jobs=self.n_jobs)(
            delayed(generate_in_cluster)(_seed(self.oversampler_, seed), self._pipeline_transformer, *data)
            for seed, data in zip(seeds, clusters_data, strict=True)
        )
        if generated_data:
            X_generated, y_generated = zip(*generated_data, strict=True)
            return _vstack(list(X_generated)), np.concatenate(y_generated)
        return None

    def _intra_sample(
        self: Self,
        X: FeatureArray,
        y: TargetArray,
        intra_counts: dict[MultiLabel, int],
        random_state: np.random.RandomState,
    ) -> tuple[FeatureArray, TargetArray] | None:
        clusters_data = extract_intra_data(X, y, self.labels_, intra_counts)
        return self._cluster_sample(clusters_data, random_state)

    def _inter_sample(
        self: Self,
        X: FeatureArray,
        y: TargetArray,
        inter_counts: dict[tuple[MultiLabel, MultiLabel], int],
        random_state: np.random.RandomState,
    ) -> tuple[FeatureArray, TargetArray] | None:
        clusters_data = extract_inter_data(X, y, self.labels_, inter_counts, self.random_state_)
        return self._cluster_sample(clusters_data, random_state)

    def _check_estimators(self: Self, X: FeatureArray, y: TargetArray) -> Self:

        # Check transformer and oversampler
        self.transformer_: TransformerMixin | None = None if self.transformer is None else clone(self.transformer)
        if isinstance(self.oversampler, Pipeline):
            msg = (
                'Passing a `Pipeline` as `oversampler` is deprecated in 0.3.0 and will be removed in 0.5.0. Pass the '
                'oversampler alone and the preceding steps as `transformer`, which maps the data to the clustering '
                'space while the samples are generated from the original features.'
            )
            warnings.warn(msg, FutureWarning, stacklevel=2)
            if self.oversampler.steps[:-1]:
                self._pipeline_transformer: TransformerMixin | None = Pipeline(self.oversampler.steps[:-1]).fit(X, y)
            self.oversampler_ = clone(self.oversampler.steps[-1][-1])
        else:
            self.oversampler_ = clone(self.oversampler)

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

    def _check_sampling_strategy(self: Self, y: TargetArray) -> Self:
        self.sampling_strategy_ = check_sampling_strategy(
            self.oversampler_.sampling_strategy,
            y,
            self._sampling_type,
        )
        return self

    def _check(self: Self, X: FeatureArray, y: TargetArray) -> Self:

        # Check random state
        self.random_state_ = check_random_state(self.random_state)

        # Check transformers
        self.transformer_ = None
        self._pipeline_transformer = None

        # Check sparse input against the declared support
        if sparse.issparse(X) and not self._accepts_sparse():
            msg = f'{type(self).__name__} needs dense input, as its clusterer or oversampler rejects sparse data.'
            raise TypeError(msg)

        # Check estimators and sampling strategy
        self._check_estimators(X, y)._check_sampling_strategy(y)

        # Seed the inner estimators that have no seed of their own
        for estimator in (self.oversampler_, self.clusterer_):
            if estimator is not None and estimator.get_params(deep=False).get('random_state', 0) is None:
                estimator.set_params(random_state=self.random_state_.randint(np.iinfo(np.int32).max))

        return self

    def _fit(self: Self, X: FeatureArray, y: TargetArray, **fit_params: object) -> Self:

        # Map the data to the clustering space
        X_clustering = X if self.transformer_ is None else self.transformer_.fit_transform(X, y)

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
        y: TargetArray,
        **fit_params: object,
    ) -> tuple[FeatureArray, TargetArray]:
        """Fit the clusterer and the distributor, then generate the samples inside and between clusters."""
        self._check(X, y)
        if not any(self.sampling_strategy_.values()):
            return X, y
        return self._fit(X, y, **fit_params)._generate_samples(X, y)

    def _generate_samples(self: Self, X: FeatureArray, y: TargetArray) -> tuple[FeatureArray, TargetArray]:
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

        # Intracluster oversampling
        data_intra = self._intra_sample(X, y, intra_counts, random_state)
        if data_intra is not None:
            X_intra_new, y_intra_new = data_intra
        else:
            X_intra_new, y_intra_new = None, None
        intra_count: Counter = Counter(y_intra_new)

        # Intercluster oversampling
        data_inter = self._inter_sample(X, y, inter_counts, random_state)
        if data_inter is not None:
            X_inter_new, y_inter_new = data_inter
        else:
            X_inter_new, y_inter_new = None, None
        inter_count: Counter = Counter(y_inter_new)

        # Set sampling strategy
        self.sampling_strategy_ = OrderedDict({})
        for class_label in set(intra_count.keys()).union(inter_count.keys()):
            self.sampling_strategy_[class_label] = intra_count.get(class_label, 0) + inter_count.get(class_label, 0)

        # Stack resampled data
        X_resampled_unstacked = [
            self._pipeline_transformer.transform(X) if self._pipeline_transformer is not None else X,
            X_intra_new,
            X_inter_new,
        ]
        y_resampled_unstacked = [y, y_intra_new, y_inter_new]
        X_resampled, y_resampled = (
            _vstack([X for X in X_resampled_unstacked if X is not None]),
            np.hstack([y for y in y_resampled_unstacked if y is not None]),
        )

        return X_resampled, y_resampled
