"""Test the _cluster module."""

from collections import Counter, OrderedDict
from copy import deepcopy
from warnings import catch_warnings, simplefilter

import numpy as np
import pytest
from imblearn.over_sampling import SMOTE, SMOTENC, SVMSMOTE, BorderlineSMOTE, RandomOverSampler
from imblearn.pipeline import make_pipeline
from imblearn.utils.estimator_checks import parametrize_with_checks as parametrize_with_imblearn_checks
from scipy import sparse
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.exceptions import FitFailedWarning
from sklearn.feature_selection import SelectKBest
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import InvalidParameterError
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra.classification.tabular.clover import (
    SOM,
    SOMO,
    ClusterOverSampler,
    DensityDistributor,
    GeometricSOMO,
    KMeansSMOTE,
    clone_modify,
    extract_inter_data,
    extract_intra_data,
    generate_in_cluster,
    modify_nn,
)
from imblearn_extra.classification.tabular.smote import GeometricSMOTE

RANDOM_STATE = 1
X, y = make_classification(
    random_state=RANDOM_STATE,
    n_classes=3,
    n_samples=5000,
    n_features=10,
    n_clusters_per_class=2,
    weights=[0.2, 0.5, 0.3],
    n_informative=5,
)
COUNTS = Counter(y)
X_bin, y_bin = make_classification(random_state=RANDOM_STATE, n_samples=2000, weights=[0.8, 0.2], flip_y=0)
X_bal, y_bal = make_classification(random_state=RANDOM_STATE, n_samples=200, weights=[0.5, 0.5], flip_y=0)
X_small, y_small = make_classification(random_state=RANDOM_STATE, n_samples=300, weights=[0.8, 0.2])
NEIGHBORS_SAMPLERS = [
    KMeansSMOTE(random_state=RANDOM_STATE),
    SOMO(som_estimator=SOM(2, 2), distribution_ratio=0.5, random_state=RANDOM_STATE),
    GeometricSOMO(som_estimator=SOM(2, 2), random_state=RANDOM_STATE),
]
N_COMPONENTS = 2
CATEGORIES = np.array(['A', 'B', 'C'], dtype=object)
X_mixed = np.hstack(
    [CATEGORIES[check_random_state(RANDOM_STATE).randint(3, size=(X_bin.shape[0], 1))], X_bin[:, :2].astype(object)],
)
CATEGORICAL_TRANSFORMER = ColumnTransformer(
    [('categories', OneHotEncoder(sparse_output=False), [0])],
    remainder='passthrough',
)
CLUSTERER = KMeans(n_clusters=5, n_init=1, random_state=RANDOM_STATE)
OVERSAMPLERS = [
    RandomOverSampler(random_state=RANDOM_STATE),
    SMOTE(random_state=RANDOM_STATE),
    BorderlineSMOTE(random_state=RANDOM_STATE),
    SVMSMOTE(random_state=RANDOM_STATE),
]
CLUSTER_OVERSAMPLERS = [
    ClusterOverSampler(RandomOverSampler(random_state=RANDOM_STATE), clusterer=CLUSTERER, random_state=RANDOM_STATE),
    ClusterOverSampler(SMOTE(random_state=RANDOM_STATE), clusterer=CLUSTERER, random_state=RANDOM_STATE),
    ClusterOverSampler(BorderlineSMOTE(random_state=RANDOM_STATE), clusterer=CLUSTERER, random_state=RANDOM_STATE),
    ClusterOverSampler(SVMSMOTE(random_state=RANDOM_STATE), clusterer=CLUSTERER, random_state=RANDOM_STATE),
    KMeansSMOTE(random_state=RANDOM_STATE),
    SOMO(random_state=RANDOM_STATE),
    GeometricSOMO(random_state=RANDOM_STATE),
]
CHECKED_OVERSAMPLER = ClusterOverSampler(
    SMOTE(random_state=RANDOM_STATE),
    KMeans(n_clusters=2, random_state=RANDOM_STATE),
    random_state=RANDOM_STATE,
)
SPARSE_TYPES = [sparse.csr_matrix, sparse.csc_matrix, sparse.csr_array, sparse.csc_array]
SPARSE_OVERSAMPLERS = [sampler for sampler in CLUSTER_OVERSAMPLERS if not isinstance(sampler, SOMO | GeometricSOMO)]
DENSE_OVERSAMPLERS = [
    *[sampler for sampler in CLUSTER_OVERSAMPLERS if isinstance(sampler, SOMO | GeometricSOMO)],
    ClusterOverSampler(SMOTE(random_state=RANDOM_STATE), clusterer=SOM(random_state=RANDOM_STATE)),
]
TRANSFORMERS = [PCA(n_components=N_COMPONENTS, random_state=RANDOM_STATE), SelectKBest(k=N_COMPONENTS)]
MIXED_OVERSAMPLERS = [
    SMOTENC([0], random_state=RANDOM_STATE),
    GeometricSMOTE(categorical_features=[0], random_state=RANDOM_STATE),
]


def _set_params(sampler, **params):
    """Return a clone of the sampler with the parameters set under its own names."""
    sampler = clone(sampler)
    if type(sampler) is ClusterOverSampler:
        return sampler.set_params(**params)
    if 'clusterer' in params:
        clusterer = params.pop('clusterer')
        if isinstance(sampler, KMeansSMOTE):
            params['kmeans_estimator'] = clusterer
        else:
            params['som_estimator'] = SOM(n_columns=clusterer.n_clusters, n_rows=1, random_state=RANDOM_STATE)
    if 'distributor' in params:
        distributor = params.pop('distributor')
        if not isinstance(sampler, SOMO):
            params['imbalance_ratio_threshold'] = distributor.filtering_threshold
            params['distances_exponent'] = distributor.distances_exponent
    return sampler.set_params(**params)


def test_modify_nn_object():
    """Test modification of nearest neighbors.

    Object case.
    """
    n_neighbors = 3
    assert modify_nn(NearestNeighbors(n_neighbors=5), 3).n_neighbors == n_neighbors
    assert modify_nn(NearestNeighbors(n_neighbors=3), 3).n_neighbors == n_neighbors
    assert modify_nn(NearestNeighbors(n_neighbors=3), 5).n_neighbors == n_neighbors


def test_modify_nn_int():
    """Test modification of nearest neighbors.

    Integer case.
    """
    n_neighbors = 2
    assert modify_nn(5, 3) == n_neighbors
    assert modify_nn(3, 3) == n_neighbors
    assert modify_nn(2, 5) == n_neighbors


def test_clone_modify_ros():
    """Test cloning and modification of oversampler.

    Random oversampler case.
    """
    cloned_oversampler = clone_modify(OVERSAMPLERS[0], None, None)
    assert isinstance(cloned_oversampler, RandomOverSampler)


@pytest.mark.parametrize(
    'oversampler',
    [ovs for ovs in OVERSAMPLERS if not isinstance(ovs, RandomOverSampler)],
)
def test_clone_modify_single_min_sample(oversampler):
    """Test cloning and modification of oversampler.

    One minority class sample case.
    """
    class_label = 1
    y_in_cluster = np.array([0, 0, 0, 0, 1, 2, 2, 2])
    cloned_oversampler = clone_modify(oversampler, class_label, y_in_cluster)
    assert isinstance(cloned_oversampler, RandomOverSampler)


@pytest.mark.parametrize(
    'oversampler',
    [ovs for ovs in OVERSAMPLERS if not isinstance(ovs, RandomOverSampler)],
)
def test_clone_modify_neighbors(oversampler):
    """Test cloning and modification of oversampler.

    Neighbors based oversamplers case.
    """
    class_label = 2
    y_in_cluster = np.array([0, 0, 0, 0, 1, 2, 2, 2])
    n_minority_samples = Counter(y_in_cluster)[class_label]
    cloned_oversampler = clone_modify(oversampler, class_label, y_in_cluster)
    assert isinstance(cloned_oversampler, oversampler.__class__)
    if hasattr(cloned_oversampler, 'k_neighbors'):
        assert cloned_oversampler.k_neighbors == n_minority_samples - 1
    if hasattr(cloned_oversampler, 'm_neighbors'):
        assert cloned_oversampler.m_neighbors in (y_in_cluster.size - 1, 'deprecated')
    if hasattr(cloned_oversampler, 'n_neighbors'):
        assert cloned_oversampler.n_neighbors in (n_minority_samples - 1, 'deprecated')


def test_extract_intra_data():
    """Test extraction of in the clusters data.

    Multiclass case.
    """
    X = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]).reshape(-1, 1)
    y = np.array([0, 0, 0, 0, 1, 2, 2, 2, 0])
    cluster_labels = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    intra_counts = {(1, 1): 4, (1, 2): 2, (2, 2): 0}
    clusters_data = extract_intra_data(X, y, cluster_labels, intra_counts)
    cluster_sampling_strategies, Xs, ys = zip(*clusters_data, strict=True)
    assert cluster_sampling_strategies == ({1: 4}, {2: 2})
    assert [X.tolist() for X in Xs] == [[[4.0], [5.0]], [[4.0], [6.0]]]
    assert [y.tolist() for y in ys] == [[0, 1], [0, 2]]


def test_extract_inter_data():
    """Test extraction of between clusters data.

    Multiclass case.
    """
    X = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).reshape(-1, 1)
    y = np.array([1, 0, 0, 0, 1, 2, 2, 2, 0, 0, 1, 0])
    cluster_labels = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 2])
    inter_counts = {
        ((0, 1), (1, 1)): 2,
        ((1, 1), (2, 1)): 2,
        ((1, 2), (2, 2)): 3,
    }
    random_state = check_random_state(RANDOM_STATE)
    clusters_data = extract_inter_data(X, y, cluster_labels, inter_counts, random_state)
    cluster_sampling_strategies, Xs, ys = zip(*clusters_data, strict=True)
    assert cluster_sampling_strategies == (
        {1: 1},
        {1: 1},
        {1: 1},
        {1: 1},
        {2: 1},
        {2: 1},
        {2: 1},
    )
    assert [X.tolist() for X in Xs] == 2 * [[[1.0], [5.0], [2.0], [3.0], [4.0]]] + 2 * [
        [[5.0], [11.0], [4.0], [9.0], [10.0], [12.0]],
    ] + 2 * [[[6.0], [8.0], [4.0], [9.0], [10.0], [12.0]]] + [[[6.0], [7.0], [4.0], [9.0], [10.0], [12.0]]]
    assert [y.tolist() for y in ys] == 2 * [[1, 1, 0, 0, 0]] + 2 * [[1, 1, 0, 0, 0, 0]] + 3 * [[2, 2, 0, 0, 0, 0]]


@pytest.mark.parametrize('oversampler', OVERSAMPLERS)
def test_generate_in_cluster(oversampler):
    """Test generation in the clusters samples.

    Multiclass case.
    """
    oversampler = clone(oversampler)

    X_in_cluster = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).reshape(-1, 1)
    y_in_cluster = np.array([0, 0, 0, 0, 1, 2, 2, 2])

    # First class
    cluster_sampling_strategy = {1: 5}
    (class_label,) = cluster_sampling_strategy
    X_new, y_new = generate_in_cluster(oversampler, None, cluster_sampling_strategy, X_in_cluster, y_in_cluster)
    assert len(X_new) == len(y_new) <= cluster_sampling_strategy[1]
    np.testing.assert_array_equal(np.unique(X_new), np.array([5.0]))
    assert Counter(y_new)[class_label] == cluster_sampling_strategy[1]

    # Second class
    cluster_sampling_strategy = {2: 3}
    (class_label,) = cluster_sampling_strategy
    X_new, y_new = generate_in_cluster(oversampler, None, cluster_sampling_strategy, X_in_cluster, y_in_cluster)
    assert len(X_new) == len(y_new) <= cluster_sampling_strategy[2]
    assert Counter(y_new)[class_label] <= cluster_sampling_strategy[2]


@pytest.mark.parametrize('oversampler', CLUSTER_OVERSAMPLERS)
def test_fit(oversampler):
    """Test fit method.

    Multiclass case.
    """
    oversampler = clone(oversampler).fit(X, y)
    y_count = Counter(y)
    assert hasattr(oversampler, 'sampling_strategy_')
    assert hasattr(oversampler, 'oversampler_')
    assert hasattr(oversampler, 'clusterer_')
    assert hasattr(oversampler, 'distributor_')
    assert hasattr(oversampler, 'random_state_')
    assert oversampler.sampling_strategy_ == OrderedDict({0: y_count[1] - y_count[0], 2: y_count[1] - y_count[2]})


@pytest.mark.parametrize('oversampler', CLUSTER_OVERSAMPLERS)
def test_fit_resample(oversampler):
    """Test fit and resample method.

    Multiclass case.
    """
    oversampler = clone(oversampler)
    oversampler.fit_resample(X, y)
    assert hasattr(oversampler, 'sampling_strategy_')
    assert hasattr(oversampler, 'oversampler_')
    assert hasattr(oversampler, 'clusterer_')
    assert hasattr(oversampler, 'distributor_')
    assert hasattr(oversampler, 'random_state_')
    assert hasattr(oversampler.distributor_, 'intra_distribution_')
    assert hasattr(oversampler.distributor_, 'inter_distribution_')


@pytest.mark.parametrize(
    ("X", "y", "oversampler"),
    [
        (
            np.array([(0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0), (4.0, 4.0)]),
            np.array([0, 0, 1, 1, 1]),
            ClusterOverSampler(oversampler=SMOTE(k_neighbors=5, random_state=RANDOM_STATE)),
        ),
        (
            np.array([(0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0), (4.0, 4.0)]),
            np.array([0, 0, 1, 1, 1]),
            ClusterOverSampler(
                oversampler=SMOTE(k_neighbors=5, random_state=RANDOM_STATE),
                clusterer=CLUSTERER.set_params(n_clusters=3),
                random_state=RANDOM_STATE,
            ),
        ),
    ],
)
def test_fit_resample_intra_corner_cases(X, y, oversampler):
    """Test fit and resample method.

    Corner cases.
    """
    X_res, y_res = oversampler.fit_resample(X, y)
    y_count = Counter(y_res)
    assert y_count[0] == y_count[1]
    assert X.item(0, 0) <= X_res.item(-1, 0) <= X.item(1, 0)
    assert X.item(0, 1) <= X_res.item(-1, 1) <= X.item(1, 1)


@pytest.mark.parametrize('oversampler', CLUSTER_OVERSAMPLERS)
def test_raise_error_fit_resample(oversampler):
    """Test raise of error.

    No samples are generated case.
    """
    oversampler = _set_params(
        oversampler,
        clusterer=clone(CLUSTERER).set_params(n_clusters=2),
        distributor=DensityDistributor(filtering_threshold=0.1),
    )
    with pytest.raises(
        ValueError,
        match=r'No samples were generated. Try to modify the parameters of the clusterer or distributor.',
    ):
        oversampler.fit_resample(X, y)


@pytest.mark.parametrize('oversampler', CLUSTER_OVERSAMPLERS)
def test_display_warning_fit_resample(oversampler):
    """Test display warning.

    No samples are generated case.
    """
    oversampler = _set_params(
        oversampler,
        clusterer=clone(CLUSTERER).set_params(n_clusters=2),
        distributor=DensityDistributor(filtering_threshold=0.1),
        raise_error=False,
    )
    with pytest.warns(
        FitFailedWarning,
        match='No samples were generated. Try to modify the parameters of the clusterer or distributor.',
    ):
        oversampler.fit_resample(X, y)


@pytest.mark.parametrize('oversampler', CLUSTER_OVERSAMPLERS)
def test_two_majority_classes(oversampler):
    """Test fit and resample method.

    Two majority classes case.
    """
    oversampler = clone(oversampler)

    label_mapper = {
        0: 13,
        1: 1,
        2: 5,
        3: 7,
        4: 3,
        5: 10,
        6: 6,
        7: 8,
        8: 9,
        9: 11,
        10: 4,
    }

    X, y = make_classification(
        n_samples=19 * len(label_mapper),
        n_classes=len(label_mapper),
        n_informative=30,
        n_features=145,
        random_state=42,
    )

    y = np.array([label_mapper[i] for i in y])

    oversampler.fit_resample(X, y)


@pytest.mark.parametrize('sampler', CLUSTER_OVERSAMPLERS)
@pytest.mark.parametrize(
    ('sampling_strategy', 'targets'),
    [
        ('minority', {0: max(COUNTS.values())}),
        ({0: 1500}, {0: 1500}),
        ({0: 1200, 2: 2000}, {0: 1200, 2: 2000}),
    ],
)
def test_fit_resample_partial_sampling_strategy(sampler, sampling_strategy, targets):
    """Test that only the classes of the sampling strategy grow, to the exact counts."""
    _, y_res = _set_params(sampler, sampling_strategy=sampling_strategy).fit_resample(X, y)
    assert Counter(y_res) == {**COUNTS, **targets}


@pytest.mark.parametrize('sampler', CLUSTER_OVERSAMPLERS)
def test_fit_resample_exact_counts(sampler):
    """Test that every class reaches exactly the majority count."""
    _, y_res = clone(sampler).fit_resample(X, y)
    assert set(Counter(y_res).values()) == {max(COUNTS.values())}


@pytest.mark.parametrize('sampler', CLUSTER_OVERSAMPLERS)
def test_fit_resample_balanced_input(sampler):
    """Test that balanced input is returned unchanged."""
    X_res, y_res = clone(sampler).fit_resample(X_bal, y_bal)
    np.testing.assert_array_equal(X_res, X_bal)
    np.testing.assert_array_equal(y_res, y_bal)


@pytest.mark.parametrize('sampler', CLUSTER_OVERSAMPLERS)
def test_fit_resample_float_sampling_strategy(sampler):
    """Test that a float strategy brings the minority class to the exact ratio on binary data."""
    _, y_res = _set_params(sampler, sampling_strategy=0.5).fit_resample(X_bin, y_bin)
    assert Counter(y_res) == {0: 1600, 1: 800}


@pytest.mark.parametrize('sampler', CLUSTER_OVERSAMPLERS)
def test_grid_search_sampling_strategy(sampler):
    """Test that a grid search over the sampling strategy fits every candidate."""
    pipeline = make_pipeline(clone(sampler), DecisionTreeClassifier(random_state=RANDOM_STATE))
    param_name = f'{pipeline.steps[0][0]}__sampling_strategy'
    search = GridSearchCV(pipeline, {param_name: ['auto', 0.5]}, cv=2, error_score='raise').fit(X_bin, y_bin)
    assert [params[param_name] for params in search.cv_results_['params']] == ['auto', 0.5]


@pytest.mark.parametrize(('sampling_strategy', 'targets'), [(None, {0: 1600, 1: 800}), ('auto', {0: 1600, 1: 1600})])
def test_fit_resample_inner_sampling_strategy(sampling_strategy, targets):
    """Test that the oversampler's strategy is used unless the wrapper sets one."""
    sampler = ClusterOverSampler(
        SMOTE(sampling_strategy=0.5, random_state=RANDOM_STATE),
        clusterer=CLUSTERER,
        random_state=RANDOM_STATE,
        sampling_strategy=sampling_strategy,
    )
    _, y_res = sampler.fit_resample(X_bin, y_bin)
    assert Counter(y_res) == targets


def test_fit_resample_unseeded_inner_estimators():
    """Test that the sampler's random state alone makes the output reproducible."""
    sampler = ClusterOverSampler(SMOTE(), KMeans(4, n_init='auto'), random_state=0)
    X_res1, y_res1 = clone(sampler).fit_resample(X, y)
    X_res2, y_res2 = clone(sampler).fit_resample(X, y)
    np.testing.assert_array_equal(X_res1, X_res2)
    np.testing.assert_array_equal(y_res1, y_res2)


def test_fit_resample_without_clusterer():
    """Test that no clusterer gives the resampled targets, the original samples, and the shape of the oversampler."""
    X_res_im, y_res_im = SMOTE(random_state=5).fit_resample(X, y)
    X_res_cl, y_res_cl = ClusterOverSampler(SMOTE(random_state=5), clusterer=None).fit_resample(X, y)
    np.testing.assert_array_equal(y_res_cl, y_res_im)
    np.testing.assert_array_equal(X_res_cl[: len(X)], X)
    assert X_res_cl.shape == X_res_im.shape


def test_fit_resample_independent_cluster_streams(monkeypatch):
    """Test that every cluster job draws from its own random stream."""
    first_draws = []
    fit_resample = SMOTE._fit_resample

    def _recording_fit_resample(self, X, y):
        """Record the first draw of the oversampler's random state."""
        first_draws.append(check_random_state(deepcopy(self.random_state)).randint(np.iinfo(np.int32).max))
        return fit_resample(self, X, y)

    monkeypatch.setattr(SMOTE, '_fit_resample', _recording_fit_resample)
    KMeansSMOTE(kmeans_estimator=4, random_state=0).fit_resample(X, y)
    assert len(first_draws) > 1
    assert len(set(first_draws)) == len(first_draws)


def test_generate_in_cluster_random_state():
    """Test that the seed passed to the cluster job decides its draws, whatever the oversampler's seed."""
    X_in_cluster = np.arange(10.0).reshape(-1, 1)
    y_in_cluster = np.array([0] * 7 + [1] * 3)
    outputs = [
        generate_in_cluster(SMOTE(k_neighbors=2, random_state=state), None, {1: 4}, X_in_cluster, y_in_cluster, seed)[0]
        for state, seed in [(0, 5), (1, 5), (0, 6)]
    ]
    np.testing.assert_array_equal(outputs[0], outputs[1])
    assert not np.array_equal(outputs[0], outputs[2])


@pytest.mark.parametrize('sampler', CLUSTER_OVERSAMPLERS)
def test_fit_resample_n_jobs(sampler):
    """Test that the output does not depend on the number of jobs."""
    X_res1, y_res1 = clone(sampler).set_params(n_jobs=1).fit_resample(X, y)
    X_res2, y_res2 = clone(sampler).set_params(n_jobs=2).fit_resample(X, y)
    np.testing.assert_array_equal(X_res1, X_res2)
    np.testing.assert_array_equal(y_res1, y_res2)


@pytest.mark.parametrize('sampler', SPARSE_OVERSAMPLERS)
@pytest.mark.parametrize('sparse_type', SPARSE_TYPES)
def test_fit_resample_sparse(sampler, sparse_type):
    """Test that sparse input gives balanced classes in the same sparse type and format."""
    X_sparse = sparse_type(X_bin)
    X_res, y_res = clone(sampler).fit_resample(X_sparse, y_bin)
    assert type(X_res) is sparse_type
    assert X_res.format == X_sparse.format
    assert Counter(y_res) == {0: 1600, 1: 1600}


@pytest.mark.parametrize('sampler', DENSE_OVERSAMPLERS)
def test_fit_resample_sparse_rejected(sampler):
    """Test that a sampler without sparse support rejects sparse input, naming itself."""
    with pytest.raises(TypeError, match=f'{type(sampler).__name__} needs dense input'):
        clone(sampler).fit_resample(sparse.csr_matrix(X_bin), y_bin)


@pytest.mark.parametrize('oversampler', MIXED_OVERSAMPLERS)
def test_fit_resample_mixed(oversampler):
    """Test that mixed data is clustered in the transformer's space and resampled in the original one."""
    sampler = ClusterOverSampler(
        oversampler,
        clusterer=CLUSTERER,
        transformer=CATEGORICAL_TRANSFORMER,
        random_state=RANDOM_STATE,
    )
    X_res, y_res = sampler.fit_resample(X_mixed, y_bin)
    assert X_res.shape[1] == X_mixed.shape[1]
    assert np.array_equal(X_res[: X_mixed.shape[0]], X_mixed)
    assert set(X_res[:, 0]) <= set(CATEGORIES)
    assert Counter(y_res) == {0: 1600, 1: 1600}


@pytest.mark.parametrize('transformer', TRANSFORMERS)
def test_fit_resample_transformer(transformer):
    """Test that the clusterer works in the transformer's space, fitted with the targets."""
    sampler = ClusterOverSampler(
        SMOTE(random_state=RANDOM_STATE),
        clusterer=CLUSTERER,
        transformer=transformer,
        random_state=RANDOM_STATE,
    )
    X_res, _ = sampler.fit_resample(X_bin, y_bin)
    assert sampler.clusterer_.n_features_in_ == N_COMPONENTS
    assert X_res.shape[1] == X_bin.shape[1]
    assert np.array_equal(X_res[: X_bin.shape[0]], X_bin)


def test_fit_resample_strings_rejected():
    """Test that strings are rejected when the oversampler does not accept them."""
    sampler = ClusterOverSampler(
        SMOTE(random_state=RANDOM_STATE),
        clusterer=CLUSTERER,
        transformer=CATEGORICAL_TRANSFORMER,
    )
    with pytest.raises(ValueError, match='could not convert string to float'):
        sampler.fit_resample(X_mixed, y_bin)


def test_distributor_without_fit_rejected():
    """Test that a distributor without `fit` is rejected, naming the missing method."""
    sampler = ClusterOverSampler(SMOTE(random_state=RANDOM_STATE), clusterer=CLUSTERER, distributor=object())
    with pytest.raises(InvalidParameterError, match='fit'):
        sampler.fit_resample(X, y)


def test_fit_resample_pipeline():
    """Test that a pipeline generates in the space of its transformer, returned transformed, without a warning."""
    scaler, smote = StandardScaler(), SMOTE(random_state=RANDOM_STATE)
    sampler = ClusterOverSampler(make_pipeline(scaler, smote), clusterer=CLUSTERER, random_state=RANDOM_STATE)
    with catch_warnings():
        simplefilter('error', FutureWarning)
        X_res, y_res = sampler.fit_resample(X_bin, y_bin)
    np.testing.assert_allclose(X_res[: X_bin.shape[0]], StandardScaler().fit_transform(X_bin))
    assert len(set(Counter(y_res).values())) == 1
    assert isinstance(sampler.oversampler_, SMOTE)
    assert hasattr(sampler.pipeline_transformer_.steps[0][1], 'mean_')
    assert not hasattr(scaler, 'mean_')


@pytest.mark.parametrize('sampler', NEIGHBORS_SAMPLERS)
@pytest.mark.parametrize('k_neighbors', [1, 3, 5])
def test_fit_resample_neighbors_object(sampler, k_neighbors):
    """Test that a neighbors object, which counts the point itself, gives the output of the integer one below it."""
    X_int, y_int = clone(sampler).set_params(k_neighbors=k_neighbors).fit_resample(X_small, y_small)
    neighbors = NearestNeighbors(n_neighbors=k_neighbors + 1)
    X_object, y_object = clone(sampler).set_params(k_neighbors=neighbors).fit_resample(X_small, y_small)
    np.testing.assert_array_equal(X_object, X_int)
    np.testing.assert_array_equal(y_object, y_int)


@pytest.mark.parametrize('sampler', [KMeansSMOTE(), SOMO(), GeometricSOMO()])
def test_ready_made_samplers_are_siblings(sampler):
    """Test that the samplers with fixed inner estimators do not derive from the one that takes them."""
    assert not isinstance(sampler, ClusterOverSampler)
    assert not {'oversampler', 'clusterer', 'distributor', 'transformer'} & set(sampler.get_params(deep=False))


@parametrize_with_checks([CHECKED_OVERSAMPLER])
def test_sklearn_checks(estimator, check):
    """Test that the estimator passes the checks of scikit-learn."""
    check(estimator)


@parametrize_with_imblearn_checks([CHECKED_OVERSAMPLER])
def test_imblearn_checks(estimator, check):
    """Test that the sampler passes the checks of imbalanced-learn."""
    check(estimator)
