"""Combine clustering with SMOTE and its geometric variant."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from abc import abstractmethod
from math import sqrt
from numbers import Integral
from typing import ClassVar, Self

from imblearn.over_sampling import SMOTE
from imblearn.over_sampling.base import BaseOverSampler
from sklearn.base import clone
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.utils._param_validation import Interval, RealNotInt

from ...._types import Array, FeatureArray, RandomStateLike, SamplingStrategy
from ..smote import GeometricSMOTE
from ._cluster import BaseClusterOverSampler
from ._distribution import DensityDistributor
from ._som import SOM


class KMeansSMOTE(BaseClusterOverSampler):
    """KMeans-SMOTE algorithm.

    Applies KMeans clustering to the input space before applying SMOTE. Read
    more in the [user_guide].

    It implements the algorithm of its paper, and differs from
    `imblearn.over_sampling.KMeansSMOTE` of imbalanced-learn:

    - A cluster is filtered for a minority class when the ratio of majority to
    class samples in it is at most `imbalance_ratio_threshold`, which defaults
    to the largest imbalance ratio of the data, so the rarest classes of
    multiclass data still find clusters. imbalanced-learn compares the class
    proportion of a cluster with `cluster_balance_threshold` and raises an
    error when a class finds no cluster.

    - A cluster with too few class samples for `k_neighbors` is used with
    fewer neighbors, or with random oversampling for a single sample, where
    imbalanced-learn skips it.

    - The density of a cluster is its number of class samples over its mean
    distance raised to `distances_exponent`, which defaults to the number of
    features as in the paper. imbalanced-learn's `density_exponent` defaults to
    a function of the cluster size.

    - The default `k_neighbors` is 5, where imbalanced-learn's is 2.

    Args:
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

        random_state:
            Control the randomization of the algorithm.

            - If `int`, it is the seed used by the random number
            generator.
            - If `np.random.RandomState` instance, it is the random number
            generator.
            - If `None`, the random number generator is the `RandomState`
            instance used by `np.random`.

        k_neighbors:
            Defines the number of nearest neighbors to be used by SMOTE.

            - If `int`, this number is used to construct synthetic
            samples.

            - If `object`, an estimator that inherits from
            `sklearn.neighbors.base.KNeighborsMixin` that will be
            used to find the number of nearest neighbors.

        kmeans_estimator:
            Defines the KMeans clusterer applied to the input space.

            - If `None`, `sklearn.cluster.MiniBatchKMeans` is used which
            tends to be better with large number of samples.

            - If KMeans object, then an instance from either
            `sklearn.cluster.KMeans` or `sklearn.cluster.MiniBatchKMeans`.

            - If `int`, the number of clusters to be used.

            - If `float`, the proportion of the number of clusters over the number
            of samples to be used.

        imbalance_ratio_threshold:
            The threshold of a filtered cluster. It can be any non-negative number or
            `'auto'` to be calculated automatically.

            - If `'auto'`, the filtering threshold is calculated from the imbalance
            ratio of the target for the binary case or the maximum of the target's
            imbalance ratios for the multiclass case.

            - If `float` then it is manually set to this number.

            Any cluster that has an imbalance ratio smaller than the filtering threshold is
            identified as a filtered cluster and can be potentially used to generate
            minority class instances. Higher values increase the number of filtered
            clusters.

        distances_exponent:
            The exponent of the mean distance in the density calculation. It can be
            any non-negative number or `'auto'` to be calculated automatically.

            - If `'auto'` then it is set equal to the number of
            features. Higher values make the calculation of density more sensitive
            to the cluster's size i.e. clusters with large mean euclidean distance
            between samples are penalized.

            - If `float` then it is manually set to this number.

        raise_error:
            Raise an error when no samples are generated.

            - If `True`, it raises an error when no filtered clusters are
            identified and therefore no samples are generated.

            - If `False`, it displays a warning.

        n_jobs:
            Number of CPU cores used.

            - If `None`, it means `1` unless in a `joblib.parallel_backend` context.

            - If `-1` means using all processors.

    Attributes:
        oversampler_ (imblearn.over_sampling.SMOTE):
            A fitted `imblearn.over_sampling.SMOTE` instance.

        clusterer_ (sklearn.cluster.KMeans | sklearn.cluster.MiniBatchKMeans):
            A fitted `sklearn.cluster.KMeans` or `sklearn.cluster.MiniBatchKMeans` instance.

        distributor_ (imblearn_extra.classification.tabular.clover.DensityDistributor):
            A fitted `imblearn_extra.classification.tabular.clover.DensityDistributor` instance.

        labels_ (numpy.ndarray):
            Cluster labels of each sample.

        neighbors_ (None):
            It is `None` since KMeans does not support this attribute.

        random_state_ (np.random.RandomState):
            An instance of `np.random.RandomState` class.

        sampling_strategy_ (dict[int, int]):
            Actual sampling strategy.

    Examples:
        >>> from collections import Counter
        >>> from sklearn.datasets import make_classification
        >>> from imblearn_extra.classification.tabular.clover import KMeansSMOTE
        >>> X, y = make_classification(n_samples=1000, n_classes=3, weights=[0.6, 0.3, 0.1],
        ...     n_informative=4, n_clusters_per_class=2, random_state=0)
        >>> print(sorted(Counter(y.tolist()).items()))
        [(0, 597), (1, 302), (2, 101)]
        >>> X_res, y_res = KMeansSMOTE(random_state=0).fit_resample(X, y)
        >>> print(sorted(Counter(y_res.tolist()).items()))
        [(0, 597), (1, 597), (2, 597)]
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseClusterOverSampler._parameter_constraints,
        'k_neighbors': SMOTE._parameter_constraints['k_neighbors'],
        'kmeans_estimator': [
            Interval(Integral, 1, None, closed='left'),
            Interval(RealNotInt, 0.0, 1.0, closed='both'),
            KMeans,
            MiniBatchKMeans,
            None,
        ],
        'imbalance_ratio_threshold': DensityDistributor._parameter_constraints['filtering_threshold'],
        'distances_exponent': DensityDistributor._parameter_constraints['distances_exponent'],
    }

    def __init__(
        self: Self,
        sampling_strategy: SamplingStrategy = 'auto',
        random_state: RandomStateLike = None,
        k_neighbors: NearestNeighbors | int = 5,
        kmeans_estimator: KMeans | MiniBatchKMeans | int | float | None = None,
        imbalance_ratio_threshold: float | str = 'auto',
        distances_exponent: float | str = 'auto',
        raise_error: bool = True,
        n_jobs: int | None = None,
    ) -> None:
        super().__init__(
            sampling_strategy=sampling_strategy,
            random_state=random_state,
            raise_error=raise_error,
            n_jobs=n_jobs,
        )
        self.k_neighbors = k_neighbors
        self.kmeans_estimator = kmeans_estimator
        self.imbalance_ratio_threshold = imbalance_ratio_threshold
        self.distances_exponent = distances_exponent

    def _accepts_sparse(self: Self) -> bool:
        """Return that the sampler accepts sparse input, since SMOTE and k-means do."""
        return True

    def _check_estimators(self: Self, X: FeatureArray, y: Array) -> Self:
        """Check various estimators."""
        # Check oversampler
        self.oversampler_ = SMOTE(
            sampling_strategy=self.sampling_strategy,
            k_neighbors=self.k_neighbors,
            random_state=self.random_state_,
        )

        # Check clusterer
        if self.kmeans_estimator is None:
            self.clusterer_ = MiniBatchKMeans(random_state=self.random_state_, n_init='auto')
        elif isinstance(self.kmeans_estimator, KMeans | MiniBatchKMeans):
            self.clusterer_ = clone(self.kmeans_estimator)
        elif isinstance(self.kmeans_estimator, Integral):
            self.clusterer_ = MiniBatchKMeans(
                n_clusters=self.kmeans_estimator,
                random_state=self.random_state_,
                n_init='auto',
            )
        else:
            n_clusters = round((X.shape[0] - 1) * self.kmeans_estimator + 1)
            self.clusterer_ = MiniBatchKMeans(n_clusters=n_clusters, random_state=self.random_state, n_init='auto')

        # Check distributor
        self.distributor_ = DensityDistributor(
            filtering_threshold=self.imbalance_ratio_threshold,
            distances_exponent=self.distances_exponent,
        )

        return self


class BaseSOMO(BaseClusterOverSampler):
    """Cluster with a self-organizing map before oversampling with a variant of SMOTE.

    A subclass implements `_make_oversampler` and `_make_distributor`.
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseClusterOverSampler._parameter_constraints,
        'som_estimator': [
            Interval(Integral, 1, None, closed='left'),
            Interval(RealNotInt, 0.0, 1.0, closed='both'),
            SOM,
            None,
        ],
        'distribution_ratio': DensityDistributor._parameter_constraints['distribution_ratio'],
    }

    @abstractmethod
    def __init__(
        self: Self,
        sampling_strategy: SamplingStrategy,
        random_state: RandomStateLike,
        k_neighbors: NearestNeighbors | int,
        som_estimator: SOM | int | float | None,
        distribution_ratio: float,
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
        self.som_estimator = som_estimator
        self.distribution_ratio = distribution_ratio

    @abstractmethod
    def _make_oversampler(self: Self) -> BaseOverSampler:
        """Return the variant of SMOTE that runs inside and between clusters.

        Returns:
            The oversampler, with the sampling strategy and the random state of the sampler.
        """

    @abstractmethod
    def _make_distributor(self: Self) -> DensityDistributor:
        """Return the distributor of the samples across the clusters.

        Returns:
            The distributor.
        """

    def _make_clusterer(self: Self, n_samples: int) -> SOM:
        """Return the self-organizing map, whose size follows the number or the share of clusters when given."""
        if self.som_estimator is None:
            return SOM(random_state=self.random_state_)
        if isinstance(self.som_estimator, SOM):
            return clone(self.som_estimator)
        is_number = isinstance(self.som_estimator, Integral)
        n_clusters = self.som_estimator if is_number else (n_samples - 1) * self.som_estimator + 1
        n = round(sqrt(n_clusters))
        return SOM(n_columns=n, n_rows=n, random_state=self.random_state_)

    def _check_estimators(self: Self, X: FeatureArray, y: Array) -> Self:
        """Set the oversampler, the self-organizing map, and the distributor."""
        self.oversampler_ = self._make_oversampler()
        self.clusterer_ = self._make_clusterer(X.shape[0])
        self.distributor_ = self._make_distributor()
        return self


class SOMO(BaseSOMO):
    """SOMO algorithm.

    Applies the SOM algorithm to the input space before applying SMOTE. Read
    more in the [user_guide].

    Args:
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

        random_state:
            Control the randomization of the algorithm.

            - If `int`, it is the seed used by the random number
            generator.
            - If `np.random.RandomState` instance, it is the random number
            generator.
            - If `None`, the random number generator is the `RandomState`
            instance used by `np.random`.

        k_neighbors:
            Defines the number of nearest neighbors to be used by SMOTE.

            - If `int`, this number is used to construct synthetic
            samples.

            - If `object`, an estimator that inherits from
            `sklearn.neighbors.base.KNeighborsMixin` that will be
            used to find the number of nearest neighbors.

        som_estimator:
            Defines the SOM clusterer applied to the input space.

            - If `None`, `SOM` is used which
            tends to be better with large number of samples.

            - If SOM object, then it is a `imblearn_extra.classification.tabular.clover.SOM` instance.

            - If `int`, the number of clusters to be used.

            - If `float`, the proportion of the number of clusters over the number
            of samples to be used.

        distribution_ratio:
            The ratio of intra-cluster to inter-cluster generated samples. It is a
            number in the `[0.0, 1.0]` range. The default value is `0.8`, a
            number equal to the proportion of intra-cluster generated samples over
            the total number of generated samples. As the number decreases, less
            intra-cluster and more inter-cluster samples are generated.

        raise_error:
            Raise an error when no samples are generated.

            - If `True`, it raises an error when no filtered clusters are
            identified and therefore no samples are generated.

            - If `False`, it displays a warning.

        n_jobs:
            Number of CPU cores used.

            - If `None`, it means `1` unless in a `joblib.parallel_backend` context.

            - If `-1` means using all processors.

    Attributes:
        oversampler_ (imblearn.over_sampling.SMOTE):
            A fitted `imblearn.over_sampling.SMOTE` instance.

        clusterer_ (imblearn_extra.classification.tabular.clover.SOM):
            A fitted `imblearn_extra.classification.tabular.clover.SOM` instance.

        distributor_ (imblearn_extra.classification.tabular.clover.DensityDistributor):
            A fitted `imblearn_extra.classification.tabular.clover.DensityDistributor` instance.

        labels_ (numpy.ndarray):
            Cluster labels of each sample.

        neighbors_ (numpy.ndarray):
            An array that contains all neighboring pairs with each row being
            a unique neighboring pair.

        random_state_ (np.random.RandomState):
            An instance of `np.random.RandomState` class.

        sampling_strategy_ (dict[int, int]):
            Actual sampling strategy.

    Examples:
        >>> from collections import Counter
        >>> from sklearn.datasets import make_classification
        >>> from imblearn_extra.classification.tabular.clover import SOMO
        >>> X, y = make_classification(n_samples=500, weights=[0.9, 0.1], flip_y=0, random_state=0)
        >>> X_res, y_res = SOMO(random_state=0).fit_resample(X, y)
        >>> sorted(Counter(y.tolist()).items())
        [(0, 450), (1, 50)]
        >>> sorted(Counter(y_res.tolist()).items())
        [(0, 450), (1, 450)]
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseSOMO._parameter_constraints,
        'k_neighbors': SMOTE._parameter_constraints['k_neighbors'],
    }

    def __init__(
        self: Self,
        sampling_strategy: SamplingStrategy = 'auto',
        random_state: RandomStateLike = None,
        k_neighbors: NearestNeighbors | int = 5,
        som_estimator: SOM | int | float | None = None,
        distribution_ratio: float = 0.8,
        raise_error: bool = True,
        n_jobs: int | None = None,
    ) -> None:
        super().__init__(
            sampling_strategy=sampling_strategy,
            random_state=random_state,
            k_neighbors=k_neighbors,
            som_estimator=som_estimator,
            distribution_ratio=distribution_ratio,
            raise_error=raise_error,
            n_jobs=n_jobs,
        )

    def _make_oversampler(self: Self) -> SMOTE:
        """Return SMOTE.

        Returns:
            The oversampler, with the sampling strategy and the random state of the sampler.
        """
        return SMOTE(
            sampling_strategy=self.sampling_strategy,
            k_neighbors=self.k_neighbors,
            random_state=self.random_state_,
        )

    def _make_distributor(self: Self) -> DensityDistributor:
        """Return the distributor with the fixed threshold and exponent of SOMO.

        Returns:
            The distributor.
        """
        return DensityDistributor(
            distribution_ratio=self.distribution_ratio,
            filtering_threshold=1,
            distances_exponent=2,
        )


class GeometricSOMO(BaseSOMO):
    """Geometric SOMO algorithm.

    Applies the SOM algorithm to the input space before applying Geometric
    SMOTE. Read more in the [user_guide].

    Args:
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

        random_state:
            Control the randomization of the algorithm.

            - If `int`, it is the seed used by the random number
            generator.
            - If `np.random.RandomState` instance, it is the random number
            generator.
            - If `None`, the random number generator is the `RandomState`
            instance used by `np.random`.

        k_neighbors:
            Defines the number of nearest neighbors to be used by SMOTE.

            - If `int`, this number is used to construct synthetic
            samples.

            - If `object`, an estimator that inherits from
            `sklearn.neighbors.base.KNeighborsMixin` that will be
            used to find the number of nearest neighbors.

        truncation_factor:
            The type of truncation. The values should be in the `[-1.0, 1.0]` range.

        deformation_factor:
            The type of geometry. The values should be in the `[0.0, 1.0]` range.

        selection_strategy:
            The type of Geometric SMOTE algorithm with the following options:
            `'combined'`, `'majority'`, `'minority'`.

        som_estimator:
            Defines the SOM clusterer applied to the input space.

            - If `None`, a `imblearn_extra.classification.tabular.clover.SOM` instance with default parameters is used.

            - If `imblearn_extra.classification.tabular.clover.SOM` object then is used with the given parameters.

            - If `int`, the number of clusters to be used.

            - If `float`, the proportion of the number of clusters over the number
            of samples to be used.

        imbalance_ratio_threshold:
            The threshold of a filtered cluster. It can be any non-negative number or
            `'auto'` to be calculated automatically.

            - If `'auto'`, the filtering threshold is calculated from the imbalance
            ratio of the target for the binary case or the maximum of the target's
            imbalance ratios for the multiclass case.

            - If `float` then it is manually set to this number.

            Any cluster that has an imbalance ratio smaller than the filtering threshold is
            identified as a filtered cluster and can be potentially used to generate
            minority class instances. Higher values increase the number of filtered
            clusters.

        distances_exponent:
            The exponent of the mean distance in the density calculation. It can be
            any non-negative number or `'auto'` to be calculated automatically.

            - If `'auto'` then it is set equal to the number of
            features. Higher values make the calculation of density more sensitive
            to the cluster's size i.e. clusters with large mean euclidean distance
            between samples are penalized.

            - If `float` then it is manually set to this number.

        distribution_ratio:
            The ratio of intra-cluster to inter-cluster generated samples. It is a
            number in the `[0.0, 1.0]` range. The default value is `0.8`, a
            number equal to the proportion of intra-cluster generated samples over
            the total number of generated samples. As the number decreases, less
            intra-cluster and more inter-cluster samples are generated.

        raise_error:
            Raise an error when no samples are generated.

            - If `True`, it raises an error when no filtered clusters are
            identified and therefore no samples are generated.

            - If `False`, it displays a warning.

        n_jobs:
            Number of CPU cores used.

            - If `None`, it means `1` unless in a `joblib.parallel_backend` context.

            - If `-1` means using all processors.

    Attributes:
        oversampler_ (smote.GeometricSMOTE):
            A fitted `smote.GeometricSMOTE` instance.

        clusterer_ (SOM):
            A fitted `clovar.clusterer.SOM` instance.

        distributor_ (imblearn_extra.classification.tabular.clover.DensityDistributor):
            A fitted `imblearn_extra.classification.tabular.clover.DensityDistributor` instance.

        labels_ (numpy.ndarray):
            Labels of each sample.

        neighbors_ (numpy.ndarray):
            An array that contains all neighboring pairs with each row being
            a unique neighboring pair.

        random_state_ (numpy.random.RandomState):
            An instance of `numpy.random.RandomState` class.

        sampling_strategy_ (dict[int, int]):
            Actual sampling strategy.

    Examples:
        >>> from collections import Counter
        >>> from sklearn.datasets import make_classification
        >>> from imblearn_extra.classification.tabular.clover import GeometricSOMO
        >>> X, y = make_classification(n_samples=500, weights=[0.9, 0.1], flip_y=0, random_state=0)
        >>> X_res, y_res = GeometricSOMO(random_state=0).fit_resample(X, y)
        >>> sorted(Counter(y.tolist()).items())
        [(0, 450), (1, 50)]
        >>> sorted(Counter(y_res.tolist()).items())
        [(0, 450), (1, 450)]
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseSOMO._parameter_constraints,
        'k_neighbors': GeometricSMOTE._parameter_constraints['k_neighbors'],
        'truncation_factor': GeometricSMOTE._parameter_constraints['truncation_factor'],
        'deformation_factor': GeometricSMOTE._parameter_constraints['deformation_factor'],
        'selection_strategy': GeometricSMOTE._parameter_constraints['selection_strategy'],
        'imbalance_ratio_threshold': DensityDistributor._parameter_constraints['filtering_threshold'],
        'distances_exponent': DensityDistributor._parameter_constraints['distances_exponent'],
    }

    def __init__(
        self: Self,
        sampling_strategy: SamplingStrategy = 'auto',
        random_state: RandomStateLike = None,
        k_neighbors: NearestNeighbors | int = 5,
        truncation_factor: float = 1.0,
        deformation_factor: float = 0.0,
        selection_strategy: str = 'combined',
        som_estimator: SOM | int | float | None = None,
        imbalance_ratio_threshold: float | str = 'auto',
        distances_exponent: float | str = 'auto',
        distribution_ratio: float = 0.8,
        raise_error: bool = True,
        n_jobs: int | None = None,
    ) -> None:
        super().__init__(
            sampling_strategy=sampling_strategy,
            random_state=random_state,
            k_neighbors=k_neighbors,
            som_estimator=som_estimator,
            distribution_ratio=distribution_ratio,
            raise_error=raise_error,
            n_jobs=n_jobs,
        )
        self.truncation_factor = truncation_factor
        self.deformation_factor = deformation_factor
        self.selection_strategy = selection_strategy
        self.imbalance_ratio_threshold = imbalance_ratio_threshold
        self.distances_exponent = distances_exponent

    def _make_oversampler(self: Self) -> GeometricSMOTE:
        """Return Geometric SMOTE.

        Returns:
            The oversampler, with the sampling strategy and the random state of the sampler.
        """
        return GeometricSMOTE(
            sampling_strategy=self.sampling_strategy,
            k_neighbors=self.k_neighbors,
            truncation_factor=self.truncation_factor,
            deformation_factor=self.deformation_factor,
            selection_strategy=self.selection_strategy,
            random_state=self.random_state_,
        )

    def _make_distributor(self: Self) -> DensityDistributor:
        """Return the distributor with the threshold and the exponent of the sampler.

        Returns:
            The distributor.
        """
        return DensityDistributor(
            filtering_threshold=self.imbalance_ratio_threshold,
            distances_exponent=self.distances_exponent,
            distribution_ratio=self.distribution_ratio,
        )
