"""Run the estimator checks of scikit-learn and imbalanced-learn on every public estimator."""

import importlib
import inspect

from imblearn.over_sampling import SMOTE
from imblearn.utils.estimator_checks import parametrize_with_checks as parametrize_with_imblearn_checks
from sklearn.base import BaseEstimator
from sklearn.cluster import KMeans
from sklearn.utils.estimator_checks import parametrize_with_checks

PUBLIC_MODULES = [
    'imblearn_extra.gsmote',
    'imblearn_extra.clover.over_sampling',
    'imblearn_extra.clover.clusterer',
    'imblearn_extra.clover.distribution',
]
REQUIRED_PARAMS = {
    'ClusterOverSampler': {'oversampler': SMOTE(random_state=0), 'clusterer': KMeans(n_clusters=2, random_state=0)},
}
PANDAS_SPARSE_REASON = (
    'imbalanced-learn runs this check on every sampler that accepts dataframes, ignoring the sparse tag, while the '
    'self-organizing map needs dense data.'
)
EXPECTED_FAILED_CHECKS = {
    'SOMO': {'check_samplers_pandas_sparse': PANDAS_SPARSE_REASON},
    'GeometricSOMO': {'check_samplers_pandas_sparse': PANDAS_SPARSE_REASON},
    'SOM': {
        'check_clustering': (
            'The check sets n_clusters to match three blobs, which a map cannot do: its units split the blobs and '
            'the adjusted Rand score stays below the threshold.'
        ),
    },
}


def _public_estimators():
    """Return an instance of every public estimator of the package."""
    estimators = []
    for module_name in PUBLIC_MODULES:
        module = importlib.import_module(module_name)
        for name in module.__all__:
            obj = getattr(module, name)
            if inspect.isclass(obj) and issubclass(obj, BaseEstimator) and not inspect.isabstract(obj):
                estimator = obj(**REQUIRED_PARAMS.get(name, {}))
                if 'random_state' in estimator.get_params():
                    estimator.set_params(random_state=0)
                estimators.append(estimator)
    return estimators


def _expected_failed_checks(estimator):
    """Return the checks expected to fail for the estimator, with their reasons."""
    return EXPECTED_FAILED_CHECKS.get(type(estimator).__name__, {})


@parametrize_with_checks(_public_estimators(), expected_failed_checks=_expected_failed_checks)
def test_estimator_sklearn_checks(estimator, check):
    """Test that the estimator passes the checks of scikit-learn."""
    check(estimator)


@parametrize_with_imblearn_checks(_public_estimators(), expected_failed_checks=_expected_failed_checks)
def test_estimator_imblearn_checks(estimator, check):
    """Test that the estimator passes the checks of imbalanced-learn."""
    check(estimator)
