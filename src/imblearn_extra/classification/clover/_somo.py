"""Implement the self-organizing map and combine it with SMOTE and its geometric variant."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: BSD 3 clause

from collections.abc import Callable
from math import sqrt
from numbers import Integral, Real
from typing import ClassVar, Self

import numpy as np
from imblearn.over_sampling import SMOTE
from minisom import MiniSom
from scipy import sparse
from sklearn.base import BaseEstimator, ClusterMixin, _fit_context
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import minmax_scale
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.validation import validate_data

from ..._types import Array, FeatureLike, FloatArray, RandomStateLike, SamplingStrategyLike, TargetLike
from ...utils import SEED_BOUND
from ..smote import GeometricSMOTE
from ._base import CLUSTERER_SIZES, BaseClusterSMOTE
from ._distribution import DensityDistributor


def generate_labels_mapping(labels_coords: list[tuple[int, int]]) -> dict[tuple[int, int], int]:
    """Generate a mapping between grid labels and cluster labels."""

    # Identify unique grid labels
    unique_labels = sorted(set(labels_coords))

    # Generate mapping
    labels_mapping = dict(zip(unique_labels, range(len(unique_labels)), strict=True))

    return labels_mapping


class SOM(ClusterMixin, BaseEstimator):
    """Class to fit and visualize a Self-Organizing Map (SOM).

    The implementation uses MiniSom from minisom. Read more in the
    [user_guide].

    Args:
        n_columns:
            The number of columns in the map.

        n_rows:
            The number of rows in the map.

        sigma:
            Spread of the neighborhood function.

        learning_rate:
            Initial learning rate.

        decay_function:
            Function that reduces learning_rate at each iteration.
            Possible values: 'inverse_decay_to_zero', 'linear_decay_to_zero',
            'asymptotic_decay' or callable.

        neighborhood_function:
            Function that weights the neighborhood of a position in the map.
            Possible values: 'gaussian', 'mexican_hat', 'bubble', 'triangle'.

        topology:
            Topology of the map. Possible values: 'rectangular', 'hexagonal'.

        activation_distance:
            Distance used to activate the map.
            Possible values: 'euclidean', 'cosine', 'manhattan', 'chebyshev'
            or callable.

        random_state:
            Control the randomization of the algorithm.

            - If int, `random_state` is the seed used by the random number
            generator.
            - If `RandomState` instance, random_state is the random number
            generator.
            - If `None`, the random number generator is the `RandomState`
            instance used by `np.random`.

        sigma_decay_function:
            Function that reduces sigma at each iteration.
            Possible values: 'inverse_decay_to_one', 'linear_decay_to_one',
            'asymptotic_decay'.

        init:
            Initialization of the map's weights.

            - If `'random'`, the weights are drawn at random from the seed.
            - If `'pca'`, the weights span the first two principal components
            of the scaled data. It needs at least two features.

        n_iterations:
            Number of training iterations. A `num_iteration` passed to `fit`
            overrides it.
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        'n_columns': [Interval(Integral, 1, None, closed='left'), None],
        'n_rows': [Interval(Integral, 1, None, closed='left'), None],
        'sigma': [Interval(Real, 0.0, None, closed='neither')],
        'learning_rate': [Interval(Real, 0.0, None, closed='neither')],
        'decay_function': [
            StrOptions({'inverse_decay_to_zero', 'linear_decay_to_zero', 'asymptotic_decay'}),
            callable,
        ],
        'neighborhood_function': [StrOptions({'gaussian', 'mexican_hat', 'bubble', 'triangle'})],
        'topology': [StrOptions({'rectangular', 'hexagonal'})],
        'activation_distance': [StrOptions({'euclidean', 'cosine', 'manhattan', 'chebyshev'}), callable],
        'random_state': ['random_state'],
        'sigma_decay_function': [StrOptions({'inverse_decay_to_one', 'linear_decay_to_one', 'asymptotic_decay'})],
        'init': [StrOptions({'random', 'pca'})],
        'n_iterations': [Interval(Integral, 1, None, closed='left')],
    }

    def __init__(
        self: Self,
        n_columns: int | None = None,
        n_rows: int | None = None,
        sigma: float = 1.0,
        learning_rate: float = 0.5,
        decay_function: str | Callable = 'inverse_decay_to_zero',
        neighborhood_function: str = 'gaussian',
        topology: str = 'rectangular',
        activation_distance: str | Callable = 'euclidean',
        random_state: RandomStateLike = None,
        sigma_decay_function: str = 'asymptotic_decay',
        init: str = 'random',
        n_iterations: int = 1000,
    ) -> None:
        self.n_columns = n_columns
        self.n_rows = n_rows
        self.sigma = sigma
        self.learning_rate = learning_rate
        self.decay_function = decay_function
        self.neighborhood_function = neighborhood_function
        self.topology = topology
        self.activation_distance = activation_distance
        self.random_state = random_state
        self.sigma_decay_function = sigma_decay_function
        self.init = init
        self.n_iterations = n_iterations

    def _grid_size(self: Self, n_samples: int) -> tuple[int, int]:
        """Return the rows and columns of the map, with about five neurons per root of the number of samples."""
        n_neurons = 5 * np.sqrt(n_samples)
        if self.n_rows is not None and self.n_columns is not None:
            return self.n_rows, self.n_columns
        if self.n_rows is not None:
            return self.n_rows, int(np.ceil(n_neurons / self.n_rows))
        if self.n_columns is not None:
            return int(np.ceil(n_neurons / self.n_columns)), self.n_columns
        side = int(np.ceil(np.sqrt(n_neurons)))
        return side, side

    def _train(self: Self, X_scaled: FloatArray, fit_params: dict[str, object]) -> MiniSom:
        """Return the map trained on the scaled data."""
        algorithm = MiniSom(
            x=self.n_rows_,
            y=self.n_columns_,
            input_len=X_scaled.shape[1],
            sigma=self.sigma,
            learning_rate=self.learning_rate,
            decay_function=self.decay_function,
            neighborhood_function=self.neighborhood_function,
            topology=self.topology,
            activation_distance=self.activation_distance,
            random_seed=self.random_state_,
            sigma_decay_function=self.sigma_decay_function,
        )
        if self.init == 'pca':
            algorithm.pca_weights_init(X_scaled)
        algorithm.train(data=X_scaled, **{'num_iteration': self.n_iterations, **fit_params})
        return algorithm

    def _generate_neighbors(
        self: Self,
        labels_coords_unique: list[tuple[int, int]],
        labels_mapping: dict[tuple[int, int], int],
    ) -> Array:
        """Generate the pairs of labels whose units are one unit apart in the map."""
        xx, yy = self.algorithm_.get_euclidean_coordinates()
        coords = np.array([(xx[unit], yy[unit]) for unit in labels_coords_unique]).reshape(-1, 2)
        distances = euclidean_distances(coords)
        units1, units2 = np.nonzero(np.triu(np.isclose(distances, 1.0), k=1))
        neighbors = sorted(
            (labels_mapping[labels_coords_unique[unit1]], labels_mapping[labels_coords_unique[unit2]])
            for unit1, unit2 in zip(units1, units2, strict=True)
        )
        return np.array(neighbors, dtype=int).reshape(-1, 2)

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self: Self, X: FeatureLike, y: TargetLike | None = None, **fit_params: object) -> Self:
        """Train the self-organizing map.

        Args:
            X:
                Training instances to cluster.

            y:
                Ignored.

            **fit_params:
                Parameters to pass to train method of the MiniSom object.

                The following parameters can be used:

                num_iteration: If `use_epochs` is `False`, the weights will be
                updated `num_iteration` times. Otherwise they will be updated
                `len(X) * num_iteration` times. Defaults to `n_iterations`.

                random_order:
                If `True`, samples are picked in random order.
                Otherwise the samples are picked sequentially.

                verbose:
                If `True` the status of the training will be
                printed each time the weights are updated.

                use_epochs:
                If `True` the SOM will be trained for num_iteration epochs.
                In one epoch the weights are updated `len(data)` times and
                the learning rate is constat throughout a single epoch.

        Returns:
            The object itself.

        Raises:
            TypeError: If `X` is sparse, since MiniSom needs dense data.
        """
        # Check random state
        self.random_state_ = check_random_state(self.random_state).randint(SEED_BOUND)

        # Check and normalize input data
        if sparse.issparse(X):
            msg = 'SOM needs dense input, since MiniSom does not accept sparse data.'
            raise TypeError(msg)
        X_scaled = minmax_scale(validate_data(self, X, dtype=np.float32))

        self.n_rows_, self.n_columns_ = self._grid_size(X_scaled.shape[0])
        self.algorithm_ = self._train(X_scaled, fit_params)

        # Label each sample by its winning unit
        labels_coords = [(int(i), int(j)) for i, j in [self.algorithm_.winner(x_scaled) for x_scaled in X_scaled]]
        self.labels_mapping_ = generate_labels_mapping(labels_coords)
        self.labels_ = np.array([self.labels_mapping_[grid_label] for grid_label in labels_coords])
        self.neighbors_ = self._generate_neighbors(sorted(set(labels_coords)), self.labels_mapping_)
        return self

    def fit_predict(
        self: Self,
        X: FeatureLike,
        y: TargetLike | None = None,
        **fit_params: object,
    ) -> Array:
        """Train the self-organizing map and assign cluster labels to samples.

        Args:
            X:
                New data to transform.

            y:
                Ignored.

            **fit_params:
                Parameters to pass to train method of the MiniSom object.

                The following parameters can be used:

                num_iteration: If `use_epochs` is `False`, the weights will be
                updated `num_iteration` times. Otherwise they will be updated
                `len(X) * num_iteration` times. Defaults to `n_iterations`.

                random_order:
                If `True`, samples are picked in random order.
                Otherwise the samples are picked sequentially.

                verbose:
                If `True` the status of the training will be
                printed each time the weights are updated.

                use_epochs:
                If `True` the SOM will be trained for num_iteration epochs.
                In one epoch the weights are updated `len(data)` times and
                the learning rate is constat throughout a single epoch.

        Returns:
            labels:
                Index of the cluster each sample belongs to.
        """
        return self.fit(X=X, y=None, **fit_params).labels_


def _make_som(n_clusters: float | None, random_state: np.random.RandomState) -> SOM:
    """Return a square self-organizing map of about the given number of clusters, or of the default size for `None`."""
    side = None if n_clusters is None else round(sqrt(n_clusters))
    return SOM(n_rows=side, n_columns=side, random_state=random_state)


class SOMO(BaseClusterSMOTE):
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

            - If SOM object, then it is a `imblearn_extra.classification.clover.SOM` instance.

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

        clusterer_ (imblearn_extra.classification.clover.SOM):
            A fitted `imblearn_extra.classification.clover.SOM` instance.

        distributor_ (imblearn_extra.classification.clover.DensityDistributor):
            A fitted `imblearn_extra.classification.clover.DensityDistributor` instance.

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
        >>> from imblearn_extra.classification.clover import SOMO
        >>> X, y = make_classification(n_samples=500, weights=[0.9, 0.1], flip_y=0, random_state=0)
        >>> X_res, y_res = SOMO(random_state=0).fit_resample(X, y)
        >>> sorted(Counter(y.tolist()).items())
        [(0, 450), (1, 50)]
        >>> sorted(Counter(y_res.tolist()).items())
        [(0, 450), (1, 450)]
    """

    _clusterer_param: ClassVar[str] = 'som_estimator'
    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseClusterSMOTE._parameter_constraints,
        'som_estimator': [*CLUSTERER_SIZES, SOM],
        'distribution_ratio': DensityDistributor._parameter_constraints['distribution_ratio'],
    }

    def __init__(
        self: Self,
        sampling_strategy: SamplingStrategyLike = 'auto',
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
            raise_error=raise_error,
            n_jobs=n_jobs,
        )
        self.som_estimator = som_estimator
        self.distribution_ratio = distribution_ratio

    def _make_oversampler(self: Self) -> SMOTE:
        """Return SMOTE."""
        return SMOTE(
            sampling_strategy=self.sampling_strategy,
            k_neighbors=self.k_neighbors,
            random_state=self.random_state_,
        )

    def _make_clusterer(self: Self, n_clusters: float | None) -> SOM:
        """Return the self-organizing map."""
        return _make_som(n_clusters, self.random_state_)

    def _make_distributor(self: Self) -> DensityDistributor:
        """Return the distributor with the fixed threshold and exponent of SOMO."""
        return DensityDistributor(
            distribution_ratio=self.distribution_ratio,
            filtering_threshold=1,
            distances_exponent=2,
        )


class GeometricSOMO(BaseClusterSMOTE):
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

            - If `None`, a `imblearn_extra.classification.clover.SOM` instance with default parameters is used.

            - If `imblearn_extra.classification.clover.SOM` object then is used with the given parameters.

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

        distributor_ (imblearn_extra.classification.clover.DensityDistributor):
            A fitted `imblearn_extra.classification.clover.DensityDistributor` instance.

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
        >>> from imblearn_extra.classification.clover import GeometricSOMO
        >>> X, y = make_classification(n_samples=500, weights=[0.9, 0.1], flip_y=0, random_state=0)
        >>> X_res, y_res = GeometricSOMO(random_state=0).fit_resample(X, y)
        >>> sorted(Counter(y.tolist()).items())
        [(0, 450), (1, 50)]
        >>> sorted(Counter(y_res.tolist()).items())
        [(0, 450), (1, 450)]
    """

    _clusterer_param: ClassVar[str] = 'som_estimator'
    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseClusterSMOTE._parameter_constraints,
        'som_estimator': [*CLUSTERER_SIZES, SOM],
        'distribution_ratio': DensityDistributor._parameter_constraints['distribution_ratio'],
        'k_neighbors': GeometricSMOTE._parameter_constraints['k_neighbors'],
        'truncation_factor': GeometricSMOTE._parameter_constraints['truncation_factor'],
        'deformation_factor': GeometricSMOTE._parameter_constraints['deformation_factor'],
        'selection_strategy': GeometricSMOTE._parameter_constraints['selection_strategy'],
        'imbalance_ratio_threshold': DensityDistributor._parameter_constraints['filtering_threshold'],
        'distances_exponent': DensityDistributor._parameter_constraints['distances_exponent'],
    }

    def __init__(
        self: Self,
        sampling_strategy: SamplingStrategyLike = 'auto',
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
            raise_error=raise_error,
            n_jobs=n_jobs,
        )
        self.som_estimator = som_estimator
        self.distribution_ratio = distribution_ratio
        self.truncation_factor = truncation_factor
        self.deformation_factor = deformation_factor
        self.selection_strategy = selection_strategy
        self.imbalance_ratio_threshold = imbalance_ratio_threshold
        self.distances_exponent = distances_exponent

    def _make_oversampler(self: Self) -> GeometricSMOTE:
        """Return Geometric SMOTE."""
        return GeometricSMOTE(
            sampling_strategy=self.sampling_strategy,
            k_neighbors=self.k_neighbors,
            truncation_factor=self.truncation_factor,
            deformation_factor=self.deformation_factor,
            selection_strategy=self.selection_strategy,
            random_state=self.random_state_,
        )

    def _make_clusterer(self: Self, n_clusters: float | None) -> SOM:
        """Return the self-organizing map."""
        return _make_som(n_clusters, self.random_state_)

    def _make_distributor(self: Self) -> DensityDistributor:
        """Return the distributor with the threshold and the exponent of the sampler."""
        return DensityDistributor(
            filtering_threshold=self.imbalance_ratio_threshold,
            distances_exponent=self.distances_exponent,
            distribution_ratio=self.distribution_ratio,
        )
