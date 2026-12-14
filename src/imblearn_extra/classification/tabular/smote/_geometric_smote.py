"""Class to perform over-sampling using Geometric SMOTE."""

# Author: Georgios Douzas <gdouzas@icloud.com>
#         Joao Fonseca    <jpmrfonseca@gmail.com>
# License: BSD 3 clause

import math
from collections.abc import Callable
from numbers import Integral, Real
from typing import ClassVar, Self

import numpy as np
from imblearn.over_sampling.base import BaseOverSampler
from imblearn.utils import Substitution, check_neighbors_object, check_target_type
from numpy.linalg import norm
from numpy.typing import ArrayLike
from scipy import sparse
from sklearn.base import clone
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils import Tags, check_array, check_random_state
from sklearn.utils._param_validation import HasMethods, Interval, StrOptions
from sklearn.utils.sparsefuncs import mean_variance_axis
from sklearn.utils.validation import validate_data

from ...._types import Array, FeatureArray, FeatureLike, FloatArray, IntArray, RandomStateLike, TargetLike

SELECTION_STRATEGIES = ('combined', 'majority', 'minority')


def _dense(X: FeatureArray) -> Array:
    """Return the data as a dense array."""
    return X if isinstance(X, np.ndarray) else X.toarray()


def _feature_range(X: FeatureArray, n_features: int) -> tuple[FloatArray, FloatArray]:
    """Return the minimum and the maximum of the first features of the data."""
    X_first = X[:, :n_features]
    return np.ravel(_dense(X_first.min(axis=0))), np.ravel(_dense(X_first.max(axis=0)))


def _restrict_to_data(
    sample: Array,
    center: Array,
    surface_point: Array,
    low: FloatArray,
    high: FloatArray,
) -> Array:
    """Keep the first features of the sample at the values its parents share, then clip them to the data range."""
    sample = sample.copy()
    n_features = low.size
    shared = center[:n_features] == surface_point[:n_features]
    sample[:n_features] = np.clip(np.where(shared, center[:n_features], sample[:n_features]), low, high)
    return sample


def make_geometric_sample(
    center: Array,
    surface_point: Array,
    truncation_factor: float,
    deformation_factor: float,
    random_state: np.random.RandomState,
) -> Array:
    """A support function that returns an artificial point.

    Args:
        center:
            The center point.

        surface_point:
            The point on the surface of the hypersphere.

        truncation_factor:
            The truncation factor of the algorithm.

        deformation_factor:
            The deformation factor of the algorithm.

        random_state:
            The random state of the process.

    Returns:
        geometric_sample:
            The generated geometric sample.
    """

    # Zero radius case
    if np.array_equal(center, surface_point):
        return center

    # Generate a point on the surface of a unit hyper-sphere
    radius = norm(center - surface_point)
    normal_samples = random_state.normal(size=center.size)
    point_on_unit_sphere = normal_samples / norm(normal_samples)
    point: Array = (random_state.uniform(size=1) ** (1 / center.size)) * point_on_unit_sphere

    # Parallel unit vector
    parallel_unit_vector = (surface_point - center) / norm(surface_point - center)

    # Truncation
    close_to_opposite_boundary = truncation_factor > 0 and np.dot(point, parallel_unit_vector) < truncation_factor - 1
    close_to_boundary = truncation_factor < 0 and np.dot(point, parallel_unit_vector) > truncation_factor + 1
    if close_to_opposite_boundary or close_to_boundary:
        point -= 2 * np.dot(point, parallel_unit_vector) * parallel_unit_vector

    # Deformation
    parallel_point_position = np.dot(point, parallel_unit_vector) * parallel_unit_vector
    perpendicular_point_position = point - parallel_point_position
    point = parallel_point_position + (1 - deformation_factor) * perpendicular_point_position

    # Translation
    point = center + radius * point

    return point


def populate_categorical_features(
    X_new: Array,
    neighbors: Array,
    categories_size: list[int] | None,
    random_state: np.random.RandomState,
) -> Array:
    """A support function that populates categorical features."""
    if categories_size is not None:
        for start_idx, end_idx in zip(
            np.cumsum(categories_size)[:-1],
            np.cumsum(categories_size)[1:],
            strict=False,
        ):
            col_maxs = neighbors[:, start_idx:end_idx].sum(axis=0)
            is_max = np.isclose(col_maxs, col_maxs.max(axis=0))
            max_idxs = random_state.permutation(np.argwhere(is_max))
            col_sels = max_idxs[0]
            ys = start_idx + col_sels
            X_new[start_idx:end_idx] = 0
            X_new[ys] = 1
    return X_new


@Substitution(sampling_strategy=BaseOverSampler._sampling_strategy_docstring)
class GeometricSMOTE(BaseOverSampler):
    """Class to to perform over-sampling using Geometric SMOTE.

    This algorithm is an implementation of Geometric SMOTE, a geometrically
    enhanced drop-in replacement for SMOTE. Read more in the [user_guide].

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

        k_neighbors:
            If `int`, number of nearest neighbours to use when synthetic
            samples are constructed for the minority method. If object, an estimator
            that inherits from `sklearn.neighbors.base.KNeighborsMixin` class that
            will be used to find the k_neighbors.

        truncation_factor:
            The type of truncation. The values should be in the [-1.0, 1.0] range.

        deformation_factor:
            The type of geometry. The values should be in the [0.0, 1.0] range.

        selection_strategy:
            The type of Geometric SMOTE algorithm with the following options:
            `'combined'`, `'majority'`, `'minority'`.

        categorical_features:
            Specified which features are categorical. Can either be:

                - `None`, when all features are numerical.

                - `'auto'`, to select the columns of a pandas DataFrame with the
                `category` dtype.

                - array of indices specifying the categorical features.

                - mask array of shape (n_features, ) and `bool` dtype for which
                `True` indicates the categorical features.

                - array of column names of a pandas DataFrame.

        random_state:
            Control the randomization of the algorithm.

            - If `int`, it is the seed used by the random number
            generator.
            - If `np.random.RandomState` instance, it is the random number
            generator.
            - If `None`, the random number generator is the `RandomState`
            instance used by `np.random`.

        categorical_encoder:
            One-hot encoder of the categorical features. A clone of it is fitted.

            - If `None`, a `OneHotEncoder` that ignores unknown categories is used.

            - If an encoder is given, it needs `fit_transform`, `transform`, and
            `inverse_transform` methods and one output column per category.

        restrict_to_data:
            Whether the continuous features of the synthetic samples stay within the values of the data. When `True`,
            a feature keeps the value that the two parents of the sample share, if they share one, and is clipped to
            the range of the feature in the data, so that tree models cannot tell synthetic samples apart by values no
            real sample has. When `False`, the samples follow the hypersphere geometry of the paper unchanged. On
            benchmark data, the restriction tends to raise balanced accuracy and can lower F1, so it is worth tuning.

    Attributes:
        n_features_in_ : int
            Number of features in the input dataset.

        categorical_features_ (numpy.ndarray):
            Sorted indices of the categorical features.

        continuous_features_ (numpy.ndarray):
            Sorted indices of the continuous features.

        categorical_encoder_ (OneHotEncoder):
            A fitted clone of the `categorical_encoder` parameter, or of the default encoder
            when it is `None`. It is fitted only when there are categorical features.

        nns_pos_ : estimator object
            Validated k-nearest neighbours created from the `k_neighbors` parameter. It is
            used to find the nearest neighbors of the same class of a selected
            observation.

        nn_neg_ : estimator object
            Validated k-nearest neighbours created from the `k_neighbors` parameter. It is
            used to find the nearest neighbor of the remaining classes (k=1) of a selected
            observation.

        random_state_ (np.random.RandomState):
            An instance of `np.random.RandomState` class.

        parents_ (numpy.ndarray):
            Indices in the input of the two samples each synthetic sample is generated from, the seed and the
            surface point, one row per synthetic sample in output order.

        parent_distances_ (numpy.ndarray):
            Distances of the two parents to each synthetic sample, in the space where it is generated.

        sampling_strategy_ (dict[int, int]):
            Actual sampling strategy.

    Examples:
        >>> import numpy as np
        >>> from collections import Counter
        >>> from sklearn.datasets import make_classification
        >>> from imblearn_extra.classification.tabular.smote import GeometricSMOTE # doctest: +NORMALIZE_WHITESPACE
        >>> np.set_printoptions(legacy='1.25')
        >>> X, y = make_classification(n_classes=2, class_sep=2,
        ... weights=[0.1, 0.9], n_informative=3, n_redundant=1, flip_y=0,
        ... n_features=20, n_clusters_per_class=1, n_samples=1000, random_state=10)
        >>> print('Original dataset shape %s' % Counter(y))
        Original dataset shape Counter({{1: 900, 0: 100}})
        >>> gsmote = GeometricSMOTE(random_state=1)
        >>> X_resampled, y_resampled = gsmote.fit_resample(X, y)
        >>> print('Resampled dataset shape %s' % Counter(y_resampled))
        Resampled dataset shape Counter({{0: 900, 1: 900}})
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseOverSampler._parameter_constraints,
        'k_neighbors': [Interval(Integral, 1, None, closed='left'), HasMethods(['kneighbors', 'kneighbors_graph'])],
        'truncation_factor': [Interval(Real, -1.0, 1.0, closed='both')],
        'deformation_factor': [Interval(Real, 0.0, 1.0, closed='both')],
        'selection_strategy': [StrOptions(set(SELECTION_STRATEGIES))],
        'categorical_features': ['array-like', StrOptions({'auto'}), None],
        'categorical_encoder': [HasMethods(['fit_transform', 'transform', 'inverse_transform']), None],
        'restrict_to_data': ['boolean'],
    }

    def __init__(
        self: Self,
        sampling_strategy: dict[int, int] | str | float | Callable = 'auto',
        k_neighbors: NearestNeighbors | int = 5,
        truncation_factor: float = 1.0,
        deformation_factor: float = 0.0,
        selection_strategy: str = 'combined',
        categorical_features: ArrayLike | str | None = None,
        random_state: RandomStateLike = None,
        categorical_encoder: OneHotEncoder | None = None,
        restrict_to_data: bool = True,
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.k_neighbors = k_neighbors
        self.truncation_factor = truncation_factor
        self.deformation_factor = deformation_factor
        self.selection_strategy = selection_strategy
        self.categorical_features = categorical_features
        self.random_state = random_state
        self.categorical_encoder = categorical_encoder
        self.restrict_to_data = restrict_to_data

    def __sklearn_tags__(self: Self) -> Tags:
        """Declare string support when categorical features are given, since only they may hold strings."""
        tags = super().__sklearn_tags__()
        tags.input_tags.string = self.categorical_features is not None
        return tags

    def _validate_estimators(self: Self, X: Array) -> Self:
        """Validate nearest neighbors estimators."""

        # Check random state
        self.random_state_ = check_random_state(self.random_state)

        # Number of jobs
        n_jobs = None
        if isinstance(self.k_neighbors, NearestNeighbors):
            n_jobs = self.k_neighbors.n_jobs

        # Create nearest neighbors object for positive class
        if self.selection_strategy in ('minority', 'combined'):
            self.nns_pos_ = check_neighbors_object(
                'nns_positive',
                self.k_neighbors,
                additional_neighbor=1,
            )
            self.nns_pos_.set_params(n_jobs=n_jobs)

        # Create nearest neighbors object for negative class
        if self.selection_strategy in ('majority', 'combined'):
            self.nn_neg_ = check_neighbors_object('nn_negative', nn_object=1)
            self.nn_neg_.set_params(n_jobs=n_jobs)

        # Fit the categorical encoder
        if self.categorical_features_.size:
            self.categorical_encoder_ = (
                OneHotEncoder(handle_unknown='ignore', dtype=X.dtype if X.dtype.name != 'object' else np.float64)
                if self.categorical_encoder is None
                else clone(self.categorical_encoder)
            )
            self.categorical_encoder_.fit(_dense(X[:, self.categorical_features_]))

        return self

    def _validate_categorical_features(self: Self) -> Self:
        """Resolve the categorical and continuous features to sorted column indices."""
        self.categorical_features_ = self._categorical_indices()
        self.continuous_features_: Array = np.setdiff1d(np.arange(self.n_features_in_), self.categorical_features_)
        if self.categorical_features_.size == self.n_features_in_:
            error_msg = (
                'GeometricSMOTE needs some numerical features, since its geometric generation does not suit only '
                "categorical ones. Use imbalanced-learn's SMOTEN for all-categorical data."
            )
            raise ValueError(error_msg)
        return self

    def _categorical_indices(self: Self) -> Array:
        """Return the sorted indices of the categorical features given as detection, mask, names, or indices."""
        if self.categorical_features is None:
            return np.flatnonzero([])
        if isinstance(self.categorical_features, str):
            return self._detected_categorical_indices()
        categorical_features = np.asarray(self.categorical_features)
        if categorical_features.dtype.kind == 'b':
            return np.flatnonzero(categorical_features)
        if categorical_features.dtype.kind in 'OUS':
            return self._named_categorical_indices(categorical_features)
        if any(index not in range(self.n_features_in_) for index in categorical_features):
            error_msg = (
                'Some of the categorical indices are out of range. Indices'
                f' should be between 0 and {self.n_features_in_ - 1}.'
            )
            raise ValueError(error_msg)
        return np.sort(categorical_features)

    def _detected_categorical_indices(self: Self) -> Array:
        """Return the indices of the dataframe columns with the category dtype."""
        dtypes = getattr(self, '_input_dtypes', None)
        if dtypes is None:
            error_msg = (
                "When `categorical_features='auto'`, the input data should be a pandas DataFrame, "
                'whose columns of category dtype are selected.'
            )
            raise ValueError(error_msg)
        return np.flatnonzero([getattr(dtype, 'name', None) == 'category' for dtype in dtypes])

    def _named_categorical_indices(self: Self, names: Array) -> Array:
        """Return the sorted indices of the named dataframe columns."""
        feature_names = getattr(self, 'feature_names_in_', None)
        if feature_names is None:
            error_msg = 'Column names in `categorical_features` need a pandas DataFrame with string column names.'
            raise ValueError(error_msg)
        missing = [str(name) for name in names if name not in feature_names]
        if missing:
            error_msg = f'Columns {missing} of `categorical_features` are not among the columns {list(feature_names)}.'
            raise ValueError(error_msg)
        return np.flatnonzero(np.isin(feature_names, names))

    def _check_X_y(  # noqa: N802
        self: Self,
        X: FeatureLike,
        y: TargetLike,
    ) -> tuple[FeatureArray, Array, bool]:
        """Check input and output data."""
        y, binarize_y = check_target_type(y, indicate_one_vs_all=True)
        self._input_dtypes = getattr(X, 'dtypes', None)
        validated_data: tuple[FeatureArray, Array] = validate_data(
            self,
            X,
            y,
            reset=True,
            dtype=None if self.categorical_features is not None else 'numeric',
            accept_sparse=['csr', 'csc'],
        )
        X, y = validated_data
        return X, y, binarize_y

    def _select_neighbors(
        self: Self,
        X_pos: FeatureArray,
        X_neg: FeatureArray,
        n_samples: int,
    ) -> tuple[IntArray, IntArray, IntArray, IntArray]:
        """Draw the seeds and the columns of their surface points among the nearest neighbors of each strategy."""
        points_pos = points_neg = np.empty((0, 0), dtype=np.intp)
        # Minority or combined strategy
        if self.selection_strategy_ in ('minority', 'combined'):
            self.nns_pos_.fit(X_pos)
            points_pos = self.nns_pos_.kneighbors(X_pos)[1][:, 1:]
            samples_indices = self.random_state_.randint(
                low=0,
                high=len(points_pos.flatten()),
                size=n_samples,
            )
            rows = np.floor_divide(samples_indices, points_pos.shape[1])
            cols = np.mod(samples_indices, points_pos.shape[1])

        # Majority or combined strategy
        if self.selection_strategy_ in ('majority', 'combined'):
            self.nn_neg_.fit(X_neg)
            points_neg = self.nn_neg_.kneighbors(X_pos)[1]
            if self.selection_strategy_ == 'majority':
                samples_indices = self.random_state_.randint(
                    low=0,
                    high=len(points_neg.flatten()),
                    size=n_samples,
                )
                rows = np.floor_divide(samples_indices, points_neg.shape[1])
                cols = np.mod(samples_indices, points_neg.shape[1])
        return rows, cols, points_pos, points_neg

    def _make_geometric_samples(
        self: Self,
        X_init: FeatureArray,
        X: FeatureArray,
        y: Array,
        pos_class_label: str | int,
        n_samples: int,
    ) -> tuple[Array, Array, list[Array], IntArray, FloatArray]:
        """A support function that returns artificials samples, their neighbors, parents, and parent distances."""

        # Return zero new samples
        if n_samples == 0:
            return (
                np.array([], dtype=X.dtype).reshape(0, X.shape[1]),
                np.array([], dtype=y.dtype),
                [],
                np.empty((0, 2), dtype=np.intp),
                np.empty((0, 2)),
            )

        # Select positive class samples
        pos_indices = np.flatnonzero(y == pos_class_label)
        neg_indices = np.flatnonzero(y != pos_class_label)
        X_pos, X_neg = X[pos_indices], X[neg_indices]

        # Force minority strategy if no negative class samples are present
        self.selection_strategy_ = 'minority' if X.shape[0] == X_pos.shape[0] else self.selection_strategy

        # Select the seeds and their surface points
        rows, cols, points_pos, points_neg = self._select_neighbors(X_pos, X_neg, n_samples)

        # Case that the median std equals to zeros, where the unscaled encoding identifies the categories
        if self.categorical_features_.size and math.isclose(self.median_std_[pos_class_label], 0):
            X = self._encode_categorical(X_init, y)
            X_pos = X[np.flatnonzero(y == pos_class_label)]
            if self.selection_strategy_ in ('majority', 'combined'):
                X_neg = X[np.flatnonzero(y != pos_class_label)]

        # Generate new samples, within the range of the continuous features of the data when restricted
        low, high = _feature_range(X, self.continuous_features_.size)
        X_new = np.zeros((n_samples, X.shape[1]))
        parents = np.zeros((n_samples, 2), dtype=np.intp)
        parent_distances = np.zeros((n_samples, 2))
        all_neighbors = []
        for ind, (row, col) in enumerate(zip(rows, cols, strict=False)):
            # Define center point
            center = _dense(X_pos[[row]])[0]

            # Minority strategy
            if self.selection_strategy_ == 'minority':
                surface_point = _dense(X_pos[[points_pos[row, col]]])[0]
                surface_index = pos_indices[points_pos[row, col]]
                neighbors = _dense(X_pos[points_pos[row]])

            # Majority strategy
            elif self.selection_strategy_ == 'majority':
                surface_point = _dense(X_neg[[points_neg[row, col]]])[0]
                surface_index = neg_indices[points_neg[row, col]]
                neighbors = _dense(X_neg[points_neg[row]])

            # Combined strategy
            else:
                surface_point_pos = _dense(X_pos[[points_pos[row, col]]])[0]
                surface_point_neg = _dense(X_neg[[points_neg[row, 0]]])[0]
                radius_pos = norm(center - surface_point_pos)
                radius_neg = norm(center - surface_point_neg)
                surface_point, surface_index = (
                    (surface_point_neg, neg_indices[points_neg[row, 0]])
                    if radius_pos > radius_neg
                    else (surface_point_pos, pos_indices[points_pos[row, col]])
                )
                neighbors = np.vstack([_dense(X_pos[points_pos[row]]), _dense(X_neg[points_neg[row]])])

            if self.categorical_features_.size:
                all_neighbors.append(neighbors)

            # Append new sample - no categorical features
            X_new[ind] = make_geometric_sample(
                center,
                surface_point,
                self.truncation_factor,
                self.deformation_factor,
                self.random_state_,
            )
            if self.restrict_to_data:
                X_new[ind] = _restrict_to_data(X_new[ind], center, surface_point, low, high)
            parents[ind] = pos_indices[row], surface_index
            parent_distances[ind] = norm(X_new[ind] - center), norm(X_new[ind] - surface_point)

        # Create new samples for target variable
        y_new = np.array([pos_class_label] * n_samples)

        return X_new, y_new, all_neighbors, parents, parent_distances

    def _populate_categorical_features(
        self: Self,
        X_new: Array,
        y_new: Array,
        all_neighbors: list[Array],
    ) -> tuple[Array, Array]:
        """A support function that populates categorical features."""
        categories_size = (
            [self.continuous_features_.size] + [cat.size for cat in self.categorical_encoder_.categories_]
            if self.categorical_features_.size
            else None
        )
        for ind, neighbors in enumerate(all_neighbors):
            X_new[ind] = populate_categorical_features(
                X_new[ind],
                neighbors,
                categories_size,
                self.random_state_,
            )
        return X_new, y_new

    def _encode_categorical(
        self: Self,
        X: FeatureArray,
        y: Array,
        class_label: str | int | None = None,
    ) -> FeatureArray:
        """Encode categorical features, scaled by the median standard deviation of the class when one is given."""

        if not self.categorical_features_.size:
            return X

        # Encode continuous and categorical features
        X_continuous = check_array(X[:, self.continuous_features_], dtype=np.float64, accept_sparse=['csr', 'csc'])
        X_ohe_categorical = sparse.csr_matrix(
            self.categorical_encoder_.transform(_dense(X[:, self.categorical_features_])),
        )

        # Scale the one-hot entries so a category mismatch contributes the class median of the standard deviations
        if class_label is not None:
            X_class = X_continuous[np.flatnonzero(y == class_label)]
            var = mean_variance_axis(X_class, axis=0)[1] if sparse.issparse(X_class) else X_class.var(axis=0)
            self.median_std_[class_label] = np.median(np.sqrt(var))
            X_ohe_categorical.data = np.full_like(
                X_ohe_categorical.data,
                self.median_std_[class_label] / np.sqrt(2),
            )

        if sparse.issparse(X_continuous):
            return sparse.hstack([X_continuous, X_ohe_categorical], format='csr')
        return np.hstack([X_continuous, X_ohe_categorical.toarray()])

    def _decode_categorical(self: Self, X_init: FeatureArray, X_resampled: FeatureArray) -> FeatureArray:
        """Reverses the encoding of the categorical features."""

        if not self.categorical_features_.size:
            return X_resampled.astype(X_init.dtype)

        indices_reordered = np.argsort(
            np.hstack((self.continuous_features_, self.categorical_features_)),
        )
        X_categorical = self.categorical_encoder_.inverse_transform(X_resampled[:, self.continuous_features_.size :])
        X_continuous = X_resampled[:, : self.continuous_features_.size]
        if sparse.issparse(X_resampled):
            X_decoded = sparse.hstack([X_continuous, sparse.csr_array(X_categorical)], format='csr')
        else:
            X_decoded = np.hstack((X_continuous, X_categorical))
        return X_decoded[:, indices_reordered].astype(X_init.dtype)

    def _fit_resample(
        self: Self,
        X: FeatureArray,
        y: Array,
    ) -> tuple[FeatureArray, Array]:
        # Validation
        self._validate_categorical_features()._validate_estimators(X)

        # Preprocess categorical data
        X_init = X.copy()
        self.median_std_: dict[str | int, float] = {}
        X = self._encode_categorical(X, y)

        # Copy data
        X_resampled, y_resampled = X.copy(), y.copy()
        all_parents: list[IntArray] = [np.empty((0, 2), dtype=np.intp)]
        all_parent_distances: list[FloatArray] = [np.empty((0, 2))]

        # Resample
        for class_label, n_samples in self.sampling_strategy_.items():
            # Apply G-SMOTE mechanism
            X_new, y_new, all_neighbors, parents, parent_distances = self._make_geometric_samples(
                X_init,
                self._encode_categorical(X_init, y, class_label),
                y,
                class_label,
                n_samples,
            )

            # Apply SMOTE-NC mechanism
            X_new, y_new = self._populate_categorical_features(
                X_new,
                y_new,
                all_neighbors,
            )
            all_parents.append(parents)
            all_parent_distances.append(parent_distances)

            # Append new data
            X_resampled, y_resampled = (
                (
                    sparse.vstack((X_resampled, X_new), format='csr')
                    if sparse.issparse(X_resampled)
                    else np.vstack((X_resampled, X_new))
                ),
                np.hstack((y_resampled, y_new)),
            )

        # Record the parents of the synthetic samples
        self.parents_ = np.vstack(all_parents)
        self.parent_distances_ = np.vstack(all_parent_distances)

        # Reverse the encoding of the categorical features
        X_resampled = self._decode_categorical(X_init, X_resampled)

        # Return the sparse type and format of the input
        if sparse.issparse(X_init):
            X_resampled = type(X_init)(X_resampled)

        return X_resampled, y_resampled
