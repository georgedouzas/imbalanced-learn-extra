"""Combine any oversampler with any clusterer and distributor."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from typing import ClassVar, Self

from imblearn.over_sampling.base import BaseOverSampler
from imblearn.pipeline import Pipeline
from sklearn.base import ClusterMixin, TransformerMixin, clone
from sklearn.utils import get_tags
from sklearn.utils._param_validation import HasMethods

from ...._types import (
    Array,
    FeatureArray,
    RandomStateLike,
    SamplingStrategy,
)
from ._base import BaseClusterOverSampler, BaseDistributor
from ._distribution import DensityDistributor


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
