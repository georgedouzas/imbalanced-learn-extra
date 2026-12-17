"""Implementation of the Self-Organizing Map (SOM) clusterer."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: BSD 3 clause

from collections.abc import Callable
from numbers import Integral, Real
from typing import ClassVar, Self

import numpy as np
from minisom import MiniSom
from scipy import sparse
from sklearn.base import BaseEstimator, ClusterMixin, _fit_context
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import minmax_scale
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.validation import validate_data

from ...._types import Array, FeatureLike, FloatArray, RandomStateLike, TargetLike
from ....utils import SEED_BOUND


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
