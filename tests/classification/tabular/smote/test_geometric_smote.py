"""Test the geometric_smote module."""

from collections import Counter

import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTENC
from imblearn.utils.estimator_checks import parametrize_with_checks as parametrize_with_imblearn_checks
from numpy.linalg import norm
from scipy import sparse
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils import check_random_state
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra.classification.tabular.smote import SELECTION_STRATEGIES, GeometricSMOTE, make_geometric_sample

RND_SEED = 0
RANDOM_STATE = check_random_state(RND_SEED)
CENTERS = [
    RANDOM_STATE.random_sample((2,)),
    2.6 * RANDOM_STATE.random_sample((4,)),
    3.2 * RANDOM_STATE.random_sample((10,)),
    -0.5 * RANDOM_STATE.random_sample((1,)),
]
SURFACE_POINTS = [
    RANDOM_STATE.random_sample((2,)),
    5.2 * RANDOM_STATE.random_sample((4,)),
    -3.5 * RANDOM_STATE.random_sample((10,)),
    -10.9 * RANDOM_STATE.random_sample((1,)),
]
TRUNCATION_FACTORS = [-1.0, -0.5, 0.0, 0.5, 1.0]
DEFORMATION_FACTORS = [0.0, 0.25, 0.5, 0.75, 1.0]
SPARSE_TYPES = [sparse.csr_matrix, sparse.csc_matrix, sparse.csr_array, sparse.csc_array]
CATEGORICAL_SELECTIONS = ['auto', ['c', 'd'], [2, 3], [False, False, True, True]]
UNRESTRICTED_X, UNRESTRICTED_Y = make_classification(
    n_samples=40,
    n_features=3,
    n_informative=2,
    n_redundant=0,
    weights=[0.8],
    random_state=RND_SEED,
)
UNRESTRICTED_SAMPLES = [
    [0.7768702163223221, 1.2827292592364965, 0.5947054138370036],
    [0.28461253885577154, 1.5442539913973437, 0.6125545509540979],
    [0.10644398010181844, 1.000230508704041, -0.00039087431556389385],
]


def create_heterogeneous_ordered_data_indices():
    """Create heterogeneous data with ordered features."""
    rng = np.random.RandomState(42)
    X = np.empty((30, 4), dtype=object)
    X[:, :2] = rng.randn(30, 2)
    X[:, 2] = rng.choice(['a', 'b', 'c'], size=30).astype(object)
    X[:, 3] = rng.randint(3, size=30)
    y = np.array([0] * 10 + [1] * 20)
    return X, y, [2, 3]


def create_heterogeneous_unordered_data_indices():
    """Create heterogeneous data with unordered features."""
    rng = np.random.RandomState(42)
    X = np.empty((30, 4), dtype=object)
    X[:, [1, 2]] = rng.randn(30, 2)
    X[:, 0] = rng.choice(['a', 'b', 'c'], size=30).astype(object)
    X[:, 3] = rng.randint(3, size=30)
    y = np.array([0] * 10 + [1] * 20)
    return X, y, [0, 3]


def create_heterogeneous_unordered_data_mask():
    """Create heterogeneous data with unordered features."""
    rng = np.random.RandomState(42)
    X = np.empty((30, 4), dtype=object)
    X[:, [1, 2]] = rng.randn(30, 2)
    X[:, 0] = rng.choice(['a', 'b', 'c'], size=30).astype(object)
    X[:, 3] = rng.randint(3, size=30)
    y = np.array([0] * 10 + [1] * 20)
    return X, y, [True, False, True]


def create_heterogeneous_multiclass_null_median_data():
    """Create heterogeneous three-class data whose minority class has constant numeric features."""
    rng = np.random.RandomState(42)
    X = np.empty((45, 4), dtype=object)
    X[:, :2] = rng.randn(45, 2)
    X[:, 2] = rng.choice(['a', 'b', 'c'], size=45).astype(object)
    X[:, 3] = rng.randint(3, size=45)
    y = np.array([0] * 10 + [1] * 15 + [2] * 20)
    X[y == 0, :2] = 1.0
    return X, y, [2, 3]


class RecordingNearestNeighbors(NearestNeighbors):
    """Nearest neighbors that record the data they are fitted on."""

    def fit(self, X, y=None):
        """Record the data and fit."""
        self.fitted_data_ = X.toarray() if sparse.issparse(X) else np.asarray(X, dtype=np.float64)
        return super().fit(X, y)


def create_sparse_data(sparse_type):
    """Create sparse data of the given sparse type."""
    rng = np.random.RandomState(42)
    X = np.empty((30, 4), dtype=np.float64)
    X[:, [1, 2]] = rng.randn(30, 2)
    X[:, 0] = rng.randint(3, size=30)
    X[:, 3] = rng.randint(3, size=30)
    y = np.array([0] * 10 + [1] * 20)
    X = sparse_type(X)
    return X, y, [0, 3]


def create_heterogeneous_dataframe():
    """Create heterogeneous data as a dataframe whose categorical columns c and d have the category dtype."""
    X, y, _ = create_heterogeneous_ordered_data_indices()
    X = pd.DataFrame(X, columns=['a', 'b', 'c', 'd']).astype({'a': float, 'b': float, 'c': 'category', 'd': 'category'})
    return X, y


@pytest.mark.parametrize(
    ('center', 'surface_point'),
    [
        (CENTERS[0], SURFACE_POINTS[0]),
        (CENTERS[1], SURFACE_POINTS[1]),
        (CENTERS[2], SURFACE_POINTS[2]),
        (CENTERS[3], SURFACE_POINTS[3]),
    ],
)
def test_make_geometric_sample_hypersphere(center, surface_point):
    """Test the generation of points inside a hypersphere."""
    point = make_geometric_sample(center, surface_point, 0.0, 0.0, RANDOM_STATE)
    rel_point = point - center
    rel_surface_point = surface_point - center
    np.testing.assert_array_less(0.0, norm(rel_surface_point) - norm(rel_point))


@pytest.mark.parametrize(
    ('surface_point', 'deformation_factor'),
    [
        (np.array([1.0, 0.0]), 0.0),
        (2.6 * np.array([0.0, 1.0]), 0.25),
        (3.2 * np.array([0.0, 1.0, 0.0, 0.0]), 0.50),
        (0.5 * np.array([0.0, 0.0, 1.0]), 0.75),
        (6.7 * np.array([0.0, 0.0, 1.0, 0.0, 0.0]), 1.0),
    ],
)
def test_make_geometric_sample_half_hypersphere(surface_point, deformation_factor):
    """Test the generation of points inside a hypersphere."""
    center = np.zeros(surface_point.shape)
    point = make_geometric_sample(center, surface_point, 1.0, deformation_factor, RANDOM_STATE)
    np.testing.assert_array_less(0.0, norm(surface_point) - norm(point))
    np.testing.assert_array_less(0.0, np.dot(point, surface_point))


@pytest.mark.parametrize(
    ('center', 'surface_point', 'truncation_factor'),
    [
        (center, surface_point, truncation_factor)
        for center, surface_point in zip(CENTERS, SURFACE_POINTS, strict=False)
        for truncation_factor in TRUNCATION_FACTORS
    ],
)
def test_make_geometric_sample_line_segment(center, surface_point, truncation_factor):
    """Test the generation of points on a line segment."""
    point = make_geometric_sample(center, surface_point, truncation_factor, 1.0, RANDOM_STATE)
    rel_point = point - center
    rel_surface_point = surface_point - center
    dot_product = np.dot(rel_point, rel_surface_point)
    norms_product = norm(rel_point) * norm(rel_surface_point)
    np.testing.assert_array_less(0.0, norm(rel_surface_point) - norm(rel_point))
    truncation_factor_min = 0.0
    dot_product = np.abs(dot_product) if truncation_factor == truncation_factor_min else (-1) * dot_product
    np.testing.assert_allclose(np.abs(dot_product) / norms_product, 1.0)


def test_default_init():
    """Test the intialization with default parameters."""
    gsmote = GeometricSMOTE()
    truncation_factor_default = 1.0
    deformation_factor_min = 0.0
    k_neighbors = 5
    assert gsmote.sampling_strategy == 'auto'
    assert gsmote.random_state is None
    assert gsmote.truncation_factor == truncation_factor_default
    assert gsmote.deformation_factor == deformation_factor_min
    assert gsmote.selection_strategy == "combined"
    assert gsmote.k_neighbors == k_neighbors
    assert gsmote.categorical_features is None


def test_fit():
    """Test fit method."""
    n_samples, weights = 200, [0.6, 0.4]
    X, y = make_classification(random_state=RND_SEED, n_samples=n_samples, weights=weights)
    gsmote = GeometricSMOTE(random_state=RANDOM_STATE).fit(X, y)
    assert gsmote.sampling_strategy_ == {1: 40}


@pytest.mark.parametrize(
    ('param', 'value'),
    [('selection_strategy', 'Minority'), ('truncation_factor', 5.0), ('deformation_factor', -0.5), ('k_neighbors', 0)],
)
def test_fit_resample_invalid_parameter(param, value):
    """Test that a value outside the declared constraints raises an error naming the parameter."""
    n_samples, weights = 200, [0.6, 0.4]
    X, y = make_classification(random_state=RND_SEED, n_samples=n_samples, weights=weights)
    gsmote = GeometricSMOTE(random_state=RANDOM_STATE).set_params(**{param: value})
    with pytest.raises(ValueError, match=f"The '{param}' parameter of GeometricSMOTE must be"):
        gsmote.fit_resample(X, y)


def test_fit_resample_non_numeric():
    """Test that non-numeric data without categorical features is rejected at validation."""
    X, y, _ = create_heterogeneous_ordered_data_indices()
    with pytest.raises(ValueError, match='could not convert string to float'):
        GeometricSMOTE(random_state=RANDOM_STATE).fit_resample(X, y)


@pytest.mark.parametrize('selection_strategy', ['combined', 'minority', 'majority'])
def test_nearest_neighbors(selection_strategy):
    """Test nearest neighbors object."""
    n_samples, weights = 200, [0.6, 0.4]
    X, y = make_classification(random_state=RND_SEED, n_samples=n_samples, weights=weights)
    gsmote = GeometricSMOTE(random_state=RANDOM_STATE, selection_strategy=selection_strategy)
    _ = gsmote.fit_resample(X, y)
    if selection_strategy in ("minority", "combined"):
        assert gsmote.nns_pos_.n_neighbors == gsmote.k_neighbors + 1
    if selection_strategy in ("majority", "combined"):
        assert gsmote.nn_neg_.n_neighbors == 1


@pytest.mark.parametrize(
    ('selection_strategy', 'truncation_factor', 'deformation_factor'),
    [
        (selection_strategy, truncation_factor, deformation_factor)
        for selection_strategy in set(SELECTION_STRATEGIES).difference(['majority'])
        for truncation_factor in TRUNCATION_FACTORS
        for deformation_factor in DEFORMATION_FACTORS
    ],
)
def test_binary_fit_resample(selection_strategy, truncation_factor, deformation_factor):
    """Test fit and sample for binary class case."""
    n_maj, n_min, step, min_coor, max_coor = 12, 5, 0.5, 0.0, 8.5
    X = np.repeat(np.arange(min_coor, max_coor, step), 2).reshape(-1, 2)
    y = np.concatenate([np.repeat(0, n_maj), np.repeat(1, n_min)])
    radius = np.sqrt(0.5) * step
    k_neighbors = 1
    gsmote = GeometricSMOTE(
        'auto',
        k_neighbors,
        truncation_factor,
        deformation_factor,
        selection_strategy,
        random_state=RANDOM_STATE,
    )
    X_resampled, y_resampled = gsmote.fit_resample(X, y)
    assert gsmote.sampling_strategy_ == {1: (n_maj - n_min)}
    assert y_resampled.sum() == n_maj
    np.testing.assert_array_less(X[n_maj - 1] - radius, X_resampled[n_maj + n_min])


@pytest.mark.parametrize(
    ('selection_strategy', 'truncation_factor', 'deformation_factor'),
    [
        (selection_strategy, truncation_factor, deformation_factor)
        for selection_strategy in SELECTION_STRATEGIES
        for truncation_factor in TRUNCATION_FACTORS
        for deformation_factor in DEFORMATION_FACTORS
    ],
)
def test_multiclass_fit_resample(selection_strategy, truncation_factor, deformation_factor):
    """Test fit and sample for multiclass case."""
    n_samples, weights = 100, [0.75, 0.15, 0.10]
    X, y = make_classification(
        random_state=RND_SEED,
        n_samples=n_samples,
        weights=weights,
        n_classes=3,
        n_informative=5,
    )
    k_neighbors, majority_label = 1, 0
    gsmote = GeometricSMOTE(
        'auto',
        k_neighbors,
        truncation_factor,
        deformation_factor,
        selection_strategy,
        random_state=RANDOM_STATE,
    )
    _, y_resampled = gsmote.fit_resample(X, y)
    assert majority_label not in gsmote.sampling_strategy_
    np.testing.assert_array_equal(np.unique(y), np.unique(y_resampled))
    assert len(set(Counter(y_resampled).values())) == 1


@pytest.mark.parametrize('selection_strategy', SELECTION_STRATEGIES)
def test_fit_resample_parents(selection_strategy):
    """Test that each synthetic sample records its seed of the same class and the distances to its two parents."""
    X, y = make_classification(random_state=RND_SEED, weights=[0.75, 0.15, 0.10], n_classes=3, n_informative=5)
    gsmote = GeometricSMOTE(selection_strategy=selection_strategy, random_state=RND_SEED)
    X_resampled, y_resampled = gsmote.fit_resample(X, y)
    X_new, y_new = X_resampled[len(X) :], y_resampled[len(X) :]
    assert gsmote.parents_.shape == gsmote.parent_distances_.shape == (len(X_new), 2)
    np.testing.assert_array_equal(y[gsmote.parents_[:, 0]], y_new)
    for parent in range(2):
        distances = norm(X_new - X[gsmote.parents_[:, parent]], axis=1)
        np.testing.assert_allclose(distances, gsmote.parent_distances_[:, parent])


def discrete_data():
    """Create data whose last feature takes few values, so that parents often share it."""
    X, y = make_classification(random_state=RND_SEED, weights=[0.75, 0.15, 0.10], n_classes=3, n_informative=5)
    X[:, -1] = np.round(X[:, -1])
    return X, y


@pytest.mark.parametrize('selection_strategy', SELECTION_STRATEGIES)
def test_fit_resample_restricted_to_data(selection_strategy):
    """Test that synthetic values keep the values their parents share and stay within the range of the data."""
    X, y = discrete_data()
    gsmote = GeometricSMOTE(selection_strategy=selection_strategy, random_state=RND_SEED)
    X_new = gsmote.fit_resample(X, y)[0][len(X) :]
    first, second = X[gsmote.parents_[:, 0]], X[gsmote.parents_[:, 1]]
    shared = first == second
    assert shared[:, -1].any()
    np.testing.assert_array_equal(X_new[shared], first[shared])
    assert np.all((X_new >= X.min(axis=0)) & (X_new <= X.max(axis=0)))


def test_fit_resample_unrestricted():
    """Test that `restrict_to_data=False` returns the samples of the hypersphere geometry of version 0.5.0."""
    gsmote = GeometricSMOTE(restrict_to_data=False, random_state=RND_SEED)
    X_resampled = gsmote.fit_resample(UNRESTRICTED_X, UNRESTRICTED_Y)[0]
    X_new = X_resampled[len(UNRESTRICTED_X) :]
    np.testing.assert_array_equal(X_new[: len(UNRESTRICTED_SAMPLES)], UNRESTRICTED_SAMPLES)
    assert np.any((X_new < UNRESTRICTED_X.min(axis=0)) | (X_new > UNRESTRICTED_X.max(axis=0)))


def test_fit_resample_restricted_with_categorical_features():
    """Test that the continuous features stay within the range of the data when categorical features are present."""
    X, y, categorical_features = create_heterogeneous_ordered_data_indices()
    X_resampled = GeometricSMOTE(categorical_features=categorical_features, random_state=RND_SEED).fit_resample(X, y)[0]
    continuous = X[:, :2].astype(float)
    X_new = X_resampled[len(X) :, :2].astype(float)
    assert np.all((X_new >= continuous.min(axis=0)) & (X_new <= continuous.max(axis=0)))


@pytest.mark.parametrize('sparse_type', SPARSE_TYPES)
def test_fit_resample_restricted_sparse(sparse_type):
    """Test that sparse input gives the restricted samples of dense input."""
    X, y = discrete_data()
    X_dense = GeometricSMOTE(random_state=RND_SEED).fit_resample(X, y)[0]
    X_sparse = GeometricSMOTE(random_state=RND_SEED).fit_resample(sparse_type(X), y)[0]
    np.testing.assert_allclose(X_sparse.toarray(), X_dense)


def test_wrong_categorical_indices():
    """Test error for indices out of range."""
    X, y, _ = create_heterogeneous_ordered_data_indices()
    categorical_features = [0, 10]
    gsmote = GeometricSMOTE(random_state=0, categorical_features=categorical_features)
    with pytest.raises(ValueError, match="indices are out of range"):
        gsmote.fit_resample(X, y)


@pytest.mark.parametrize(
    'data',
    [
        create_heterogeneous_ordered_data_indices(),
        create_heterogeneous_unordered_data_indices(),
        create_heterogeneous_unordered_data_mask(),
        *[create_sparse_data(sparse_type) for sparse_type in SPARSE_TYPES],
    ],
)
def test_categorical_features(data):
    """Test categorical features for various types of data."""
    X, y, categorical_features = data
    gsmote = GeometricSMOTE(random_state=0, categorical_features=categorical_features)
    categorical_features = np.array(categorical_features)
    if categorical_features.dtype == bool:
        categorical_features = np.flatnonzero(categorical_features)
    X_resampled, _ = gsmote.fit_resample(X, y)
    if sparse.issparse(X):
        X, X_resampled = X.toarray(), X_resampled.toarray()
    assert X_resampled.dtype == X.dtype
    for cat_idx in categorical_features:
        np.testing.assert_array_equal(X[: X.shape[0], cat_idx], X_resampled[: X.shape[0], cat_idx])
        assert set(X[:, cat_idx]) == set(X_resampled[:, cat_idx])
        assert X[:, cat_idx].dtype == X_resampled[:, cat_idx].dtype


def test_wrong_target_type():
    """Test error for wrong target type."""
    X, _, categorical_features = create_heterogeneous_unordered_data_indices()
    gsmote = GeometricSMOTE(categorical_features=categorical_features, random_state=RANDOM_STATE)
    with pytest.raises(ValueError, match='Unknown label type: continuous'):
        gsmote.fit_resample(X, y=np.linspace(0, 1, 30))
    with pytest.raises(ValueError, match=r'Multilabel and multioutput targets are not supported.'):
        gsmote.fit_resample(X, RANDOM_STATE.randint(2, size=(20, 3)))


def test_error_one_label():
    """Test error for one label."""
    X, _, categorical_features = create_heterogeneous_unordered_data_indices()
    y = np.zeros(30)
    gsmote = GeometricSMOTE(categorical_features=categorical_features, random_state=0)
    with pytest.raises(ValueError, match='needs to have more than 1 class'):
        gsmote.fit(X, y)


def test_pandas_fit_resample():
    """Tests fit and resample for pandas input."""
    X, y, categorical_features = create_heterogeneous_unordered_data_indices()
    gsmote = GeometricSMOTE(categorical_features=categorical_features, random_state=0)
    X_res, y_res = gsmote.fit_resample(X, y)
    X_pd = pd.DataFrame(X)
    X_res_pd, y_res_pd = gsmote.fit_resample(X_pd, y)
    np.testing.assert_array_equal(X_res_pd.to_numpy(), X_res)
    np.testing.assert_array_equal(y_res_pd, y_res)


def test_data_types_fit_resample():
    """Tests fit and resample preserves data type."""
    X, y = make_classification(
        n_samples=50,
        n_classes=3,
        n_informative=4,
        weights=[0.2, 0.3, 0.5],
        random_state=0,
    )
    X = X.astype(np.float32)
    y = y.astype(np.int32)
    gsmote = GeometricSMOTE(categorical_features=[1], random_state=0)
    X_res, y_res = gsmote.fit_resample(X, y)
    assert X.dtype == X_res.dtype
    assert y.dtype == y_res.dtype


@pytest.mark.parametrize("categorical_features", [[True, True, True], [0, 1, 2]])
def test_all_categorical_fit_resample(categorical_features):
    """Tests fit and resample error all categorical features."""
    X, y = make_classification(
        n_features=3,
        n_informative=1,
        n_redundant=1,
        n_repeated=0,
        n_clusters_per_class=1,
    )
    gsmote = GeometricSMOTE(categorical_features=categorical_features)
    err_msg = "GeometricSMOTE needs some numerical features.*Use imbalanced-learn's SMOTEN"
    with pytest.raises(ValueError, match=err_msg):
        gsmote.fit_resample(X, y)


def test_null_median_std_fit_resample():
    """Tests fit and resample categorical features null median."""
    X = np.array(
        [
            [1, 2, 1, 'A'],
            [2, 1, 2, 'A'],
            [1, 2, 3, 'B'],
            [1, 2, 4, 'C'],
            [1, 2, 5, 'C'],
        ],
        dtype='object',
    )
    y = np.array(['class_1', 'class_1', 'class_1', 'class_2', 'class_2'], dtype=object)
    gsmote = GeometricSMOTE(
        categorical_features=[3],
        k_neighbors=1,
        selection_strategy='minority',
        random_state=0,
    )
    X_res, _ = gsmote.fit_resample(X, y)
    assert X_res[-1, -1] == 'C'


def test_fit_resample_per_class_median():
    """Test that each resampled class uses the median standard deviation of its own numeric features."""
    X, y, categorical_features = create_heterogeneous_multiclass_null_median_data()
    gsmote = GeometricSMOTE(categorical_features=categorical_features, random_state=0)
    smotenc = SMOTENC(categorical_features=categorical_features, random_state=0)
    _, y_res = gsmote.fit_resample(X, y)
    smotenc.fit_resample(X, y)
    assert gsmote.median_std_ == pytest.approx(smotenc.median_std_)
    assert set(Counter(y_res).values()) == {20}


def test_fit_resample_smotenc_encoding():
    """Test that the scaled one-hot values agree with SMOTENC."""
    X, y, categorical_features = create_heterogeneous_ordered_data_indices()
    gsmote = GeometricSMOTE(
        k_neighbors=RecordingNearestNeighbors(n_neighbors=6),
        truncation_factor=1.0,
        deformation_factor=0.0,
        selection_strategy='minority',
        categorical_features=categorical_features,
        random_state=0,
    )
    smotenc = SMOTENC(
        k_neighbors=RecordingNearestNeighbors(n_neighbors=6),
        categorical_features=categorical_features,
        random_state=0,
    )
    gsmote.fit_resample(X, y)
    smotenc.fit_resample(X, y)
    np.testing.assert_allclose(gsmote.nns_pos_.fitted_data_, smotenc.nn_k_.fitted_data_)


@pytest.mark.parametrize('sparse_type', SPARSE_TYPES)
@pytest.mark.parametrize('categorical_features', [None, [0, 3]])
@pytest.mark.parametrize('selection_strategy', SELECTION_STRATEGIES)
def test_fit_resample_sparse(sparse_type, categorical_features, selection_strategy):
    """Test that sparse input gives the same sparse type and format, with the values of the dense result."""
    X, y, _ = create_sparse_data(sparse_type)
    gsmote = GeometricSMOTE(
        selection_strategy=selection_strategy,
        categorical_features=categorical_features,
        random_state=0,
    )
    X_res, y_res = clone(gsmote).fit_resample(X, y)
    X_res_dense, y_res_dense = clone(gsmote).fit_resample(X.toarray(), y)
    assert type(X_res) is sparse_type
    assert X_res.format == X.format
    np.testing.assert_allclose(X_res.toarray(), X_res_dense)
    np.testing.assert_array_equal(y_res, y_res_dense)


@pytest.mark.parametrize('categorical_features', CATEGORICAL_SELECTIONS)
def test_fit_resample_dataframe_categorical_features(categorical_features):
    """Test that detection, names, indices, and a mask select the same categorical columns of a dataframe."""
    X, y = create_heterogeneous_dataframe()
    gsmote = GeometricSMOTE(categorical_features=categorical_features, random_state=0)
    X_res, _ = gsmote.fit_resample(X, y)
    np.testing.assert_array_equal(gsmote.categorical_features_, [2, 3])
    for column in ('c', 'd'):
        assert set(X_res[column]) == set(X[column])
    X_res_indices, _ = GeometricSMOTE(categorical_features=[2, 3], random_state=0).fit_resample(X, y)
    pd.testing.assert_frame_equal(X_res, X_res_indices)


@pytest.mark.parametrize('categorical_features', ['auto', ['c', 'd']])
def test_fit_resample_categorical_features_without_dataframe(categorical_features):
    """Test that detection and names need a dataframe."""
    X, y = create_heterogeneous_dataframe()
    gsmote = GeometricSMOTE(categorical_features=categorical_features, random_state=0)
    with pytest.raises(ValueError, match='DataFrame'):
        gsmote.fit_resample(X.to_numpy(), y)


def test_fit_resample_unknown_categorical_name():
    """Test that an unknown column name is rejected."""
    X, y = create_heterogeneous_dataframe()
    gsmote = GeometricSMOTE(categorical_features=['c', 'z'], random_state=0)
    with pytest.raises(ValueError, match="'z'"):
        gsmote.fit_resample(X, y)


def test_fit_resample_categorical_encoder():
    """Test that the categorical encoder is a fitted clone of the given one."""
    X, y, categorical_features = create_heterogeneous_ordered_data_indices()
    encoder = OneHotEncoder(min_frequency=5, handle_unknown='infrequent_if_exist')
    gsmote = GeometricSMOTE(categorical_features=categorical_features, categorical_encoder=encoder, random_state=0)
    gsmote.fit_resample(X, y)
    assert gsmote.categorical_encoder_ is not encoder
    assert gsmote.categorical_encoder_.min_frequency == encoder.min_frequency
    assert hasattr(gsmote.categorical_encoder_, 'categories_')


def test_fit_resample_default_categorical_encoder():
    """Test that the default categorical encoder is a one-hot encoder."""
    X, y, categorical_features = create_heterogeneous_ordered_data_indices()
    gsmote = GeometricSMOTE(categorical_features=categorical_features, random_state=0)
    gsmote.fit_resample(X, y)
    assert isinstance(gsmote.categorical_encoder_, OneHotEncoder)


@parametrize_with_checks([GeometricSMOTE(random_state=RND_SEED)])
def test_sklearn_checks(estimator, check):
    """Test that the estimator passes the checks of scikit-learn."""
    check(estimator)


@parametrize_with_imblearn_checks([GeometricSMOTE(random_state=RND_SEED)])
def test_imblearn_checks(estimator, check):
    """Test that the sampler passes the checks of imbalanced-learn."""
    check(estimator)
