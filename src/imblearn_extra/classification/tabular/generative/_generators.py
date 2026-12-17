"""Implement the generative models that the generative oversampler draws synthetic samples from."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from abc import ABCMeta, abstractmethod
from numbers import Integral, Real
from typing import ClassVar, Self

import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.multioutput import MultiOutputRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import Tags, check_random_state, get_tags
from sklearn.utils._param_validation import HasMethods, Interval
from sklearn.utils.validation import check_is_fitted, validate_data

from ...._types import Array, FeatureLike, FloatArray, IntArray, RandomStateLike, TargetLike
from ....utils import SEED_BOUND

MIN_BATCH_SIZE = 16
BATCH_FRACTION = 20
ADAM_BETAS = (0.5, 0.999)
MIN_HIDDEN_UNITS = 64
ADAM_EPSILON = 1e-8
FLOW_EPSILON = 1e-3


def _sigmoid(values: FloatArray) -> FloatArray:
    """Return the logistic function of the values, without overflow."""
    return np.exp(-np.logaddexp(0.0, -values))


def _glorot(n_inputs: int, n_outputs: int, random_state: np.random.RandomState) -> list[FloatArray]:
    """Return the weights, drawn with Glorot uniform initialization, and the zero biases of a dense layer."""
    limit = np.sqrt(6.0 / (n_inputs + n_outputs))
    return [random_state.uniform(-limit, limit, size=(n_inputs, n_outputs)), np.zeros(n_outputs)]


def _forward(coefs: list[FloatArray], inputs: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the hidden activations and the output logits of a network with one hidden layer of ReLU units."""
    hidden = np.maximum(inputs @ coefs[0] + coefs[1], 0.0)
    return hidden, hidden @ coefs[2] + coefs[3]


def _backward(
    coefs: list[FloatArray],
    inputs: FloatArray,
    hidden: FloatArray,
    grad_logits: FloatArray,
) -> tuple[list[FloatArray], FloatArray]:
    """Return the gradients of the coefficients and of the inputs, given the gradient of the output logits."""
    grad_hidden = (grad_logits @ coefs[2].T) * (hidden > 0)
    grads = [inputs.T @ grad_hidden, grad_hidden.sum(axis=0), hidden.T @ grad_logits, grad_logits.sum(axis=0)]
    return grads, grad_hidden @ coefs[0].T


def _logistic_loss(logits: FloatArray, target: float) -> tuple[float, FloatArray]:
    """Return the mean binary cross-entropy of the logits against a constant target, and its gradient."""
    loss = float(np.mean(np.logaddexp(0.0, logits) - target * logits))
    return loss, (_sigmoid(logits) - target) / logits.shape[0]


def _node_bounds(tree: DecisionTreeClassifier, n_features: int) -> tuple[FloatArray, FloatArray]:
    """Return the lower and upper bound of every feature in every node of a fitted decision tree."""
    structure = tree.tree_
    lower = np.full((structure.node_count, n_features), -np.inf)
    upper = np.full((structure.node_count, n_features), np.inf)
    for node in range(structure.node_count):
        left, right = structure.children_left[node], structure.children_right[node]
        if left < 0:
            continue
        feature, threshold = structure.feature[node], structure.threshold[node]
        for child in (left, right):
            lower[child], upper[child] = lower[node], upper[node]
        upper[left, feature] = min(upper[node, feature], threshold)
        lower[right, feature] = max(lower[node, feature], threshold)
    return lower, upper


def _node_parents(tree: DecisionTreeClassifier) -> IntArray:
    """Return the parent of every node of a fitted decision tree, with -1 for the root."""
    structure = tree.tree_
    parents = np.full(structure.node_count, -1)
    for children in (structure.children_left, structure.children_right):
        internal = children >= 0
        parents[children[internal]] = np.flatnonzero(internal)
    return parents


def _draw_within_leaves(
    forest: RandomForestClassifier,
    X: FloatArray,
    n_samples: int,
    random_state: np.random.RandomState,
) -> FloatArray:
    """Draw rows whose features come independently from the real rows of a leaf of a random tree of the forest."""
    leaves = forest.apply(X)
    rows = random_state.randint(X.shape[0], size=n_samples)
    trees = random_state.randint(leaves.shape[1], size=n_samples)
    samples = np.empty((n_samples, X.shape[1]))
    for tree in np.unique(trees):
        drawn = np.flatnonzero(trees == tree)
        order = np.argsort(leaves[:, tree], kind='stable')
        sorted_leaves = leaves[order, tree]
        drawn_leaves = leaves[rows[drawn], tree]
        start = np.searchsorted(sorted_leaves, drawn_leaves, side='left')
        count = np.searchsorted(sorted_leaves, drawn_leaves, side='right') - start
        members = start[:, None] + (random_state.random_sample((drawn.size, X.shape[1])) * count[:, None]).astype(int)
        samples[drawn] = X[order[members], np.arange(X.shape[1])]
    return samples


class BaseGenerator(BaseEstimator, metaclass=ABCMeta):
    """Validate the input and hold the random state of a generator of synthetic samples.

    A subclass implements `_fit` and `_sample`.
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {'random_state': ['random_state']}

    @abstractmethod
    def __init__(self: Self, random_state: RandomStateLike) -> None:
        self.random_state = random_state

    @abstractmethod
    def _fit(self: Self, X: FloatArray, y: Array | None, random_state: np.random.RandomState) -> None:
        """Fit the model to the validated data, where the classes are given only when the generator requires them."""

    @abstractmethod
    def _sample(self: Self, n_samples: int, y: object = None) -> FloatArray:
        """Return samples of the fitted model, of a class when the generator is conditional."""

    def fit(self: Self, X: FeatureLike, y: TargetLike | None = None) -> Self:
        """Fit the generator.

        Args:
            X:
                The input data.

            y:
                Ignored.

        Returns:
            The fitted generator.
        """
        self._validate_params()
        random_state = check_random_state(self.random_state)
        if get_tags(self).target_tags.required:
            X, y_valid = validate_data(self, X, y, dtype=np.float64)
            self._fit(X, y_valid, random_state)
        else:
            self._fit(validate_data(self, X, dtype=np.float64), None, random_state)
        self.random_state_ = random_state
        return self

    def sample(self: Self, n_samples: int) -> FloatArray:
        """Generate samples.

        Args:
            n_samples:
                The number of samples.

        Returns:
            The samples, on the scale of the input.
        """
        check_is_fitted(self)
        return self._sample(n_samples)


class ConditionalGAN(BaseGenerator):
    """Conditional generative adversarial network, a generator of samples of a given class.

    The conditional GAN of Douzas and Bacao (Expert Systems with Applications, 2018) trains a generator against a
    discriminator, both conditioned on the class label. The generator maps noise and a class to a sample, and the
    discriminator tells the real samples of the class from the generated ones. Both networks have one hidden layer
    of ReLU units and a sigmoid output, and are trained with the logistic losses of the GAN, the generator with the
    non-saturating loss, by Adam, with one discriminator update per generator update. Adam uses a first moment decay
    of 0.5, not the 0.9 of the paper, since the networks oscillate with 0.9 on small data. The class enters both
    networks one-hot, so the binary label of the paper extends to any number of classes. The features are min-max
    scaled to [0, 1] at fit, to match the sigmoid output, and scaled back at sampling.

    The paper tuned the noise dimension and the hidden units per dataset, and found 2000 to 10000 epochs with batches of
    1/20 to 1/100 of the samples best. The defaults scale with the data, and are worth tuning.

    Args:
        noise_dim:
            The dimension of the noise. If `None`, the number of features.

        generator_hidden_units:
            The number of hidden units of the generator. If `None`, twice the number of features plus classes, and at
            least 64.

        discriminator_hidden_units:
            The number of hidden units of the discriminator. If `None`, twice the number of features plus classes, and
            at least 64.

        n_epochs:
            The number of passes over the data.

        batch_size:
            The number of samples per update. If `None`, a twentieth of the samples, and at least 16 or all of them.

        learning_rate:
            The learning rate of Adam.

        random_state:
            Control the initialization, the batches, the noise, and the sampling.

    Attributes:
        classes_ (numpy.ndarray):
            The class labels.

        data_min_ (numpy.ndarray):
            The minimum of each feature.

        data_range_ (numpy.ndarray):
            The range of each feature, one for a constant feature.

        generator_coefs_ (list[numpy.ndarray]):
            The weights and biases of the hidden and the output layer of the generator.

        discriminator_coefs_ (list[numpy.ndarray]):
            The weights and biases of the hidden and the output layer of the discriminator.

        discriminator_loss_ (numpy.ndarray):
            The mean loss of the discriminator per epoch.

        generator_loss_ (numpy.ndarray):
            The mean loss of the generator per epoch.

        random_state_ (numpy.random.RandomState):
            The random number generator of the sampling.

        n_features_in_ (int):
            The number of features of the input.

    Examples:
        >>> import numpy as np
        >>> from imblearn_extra.classification.tabular.generative import ConditionalGAN
        >>> rng = np.random.RandomState(0)
        >>> X = np.vstack([rng.normal(0, 1, (100, 2)), rng.normal(6, 1, (100, 2))])
        >>> y = np.repeat([0, 1], 100)
        >>> cgan = ConditionalGAN(n_epochs=200, random_state=0).fit(X, y)
        >>> cgan.sample(5, 1).shape
        (5, 2)
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseGenerator._parameter_constraints,
        'noise_dim': [Interval(Integral, 1, None, closed='left'), None],
        'generator_hidden_units': [Interval(Integral, 1, None, closed='left'), None],
        'discriminator_hidden_units': [Interval(Integral, 1, None, closed='left'), None],
        'n_epochs': [Interval(Integral, 1, None, closed='left')],
        'batch_size': [Interval(Integral, 1, None, closed='left'), None],
        'learning_rate': [Interval(Real, 0, None, closed='neither')],
    }

    def __init__(
        self: Self,
        noise_dim: int | None = None,
        generator_hidden_units: int | None = None,
        discriminator_hidden_units: int | None = None,
        n_epochs: int = 1000,
        batch_size: int | None = None,
        learning_rate: float = 0.0002,
        random_state: RandomStateLike = None,
    ) -> None:
        super().__init__(random_state=random_state)
        self.noise_dim = noise_dim
        self.generator_hidden_units = generator_hidden_units
        self.discriminator_hidden_units = discriminator_hidden_units
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate

    def __sklearn_tags__(self: Self) -> Tags:
        """Declare that the classes are required."""
        tags = super().__sklearn_tags__()
        tags.target_tags.required = True
        return tags

    def _generate(self: Self, noise: FloatArray, labels: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return the generator input, its hidden activations, and the generated samples on the [0, 1] scale."""
        inputs = np.hstack([noise, labels])
        hidden, logits = _forward(self.generator_coefs_, inputs)
        return inputs, hidden, _sigmoid(logits)

    def _initialize(
        self: Self,
        n_features: int,
        random_state: np.random.RandomState,
    ) -> tuple[list[list[FloatArray]], list[list[FloatArray]]]:
        """Draw the coefficients of both networks, and return the zero moments of Adam of each network."""
        n_classes = self.classes_.size
        default_units = max(MIN_HIDDEN_UNITS, 2 * (n_features + n_classes))
        noise_dim = n_features if self.noise_dim is None else self.noise_dim
        g_units = default_units if self.generator_hidden_units is None else self.generator_hidden_units
        d_units = default_units if self.discriminator_hidden_units is None else self.discriminator_hidden_units
        self.generator_coefs_ = [
            *_glorot(noise_dim + n_classes, g_units, random_state),
            *_glorot(g_units, n_features, random_state),
        ]
        self.discriminator_coefs_ = [
            *_glorot(n_features + n_classes, d_units, random_state),
            *_glorot(d_units, 1, random_state),
        ]
        g_moments = [[np.zeros_like(coef), np.zeros_like(coef)] for coef in self.generator_coefs_]
        d_moments = [[np.zeros_like(coef), np.zeros_like(coef)] for coef in self.discriminator_coefs_]
        return g_moments, d_moments

    def _adam(
        self: Self,
        coefs: list[FloatArray],
        grads: list[FloatArray],
        moments: list[list[FloatArray]],
        step: int,
    ) -> None:
        """Update the coefficients in place by one step of Adam."""
        beta1, beta2 = ADAM_BETAS
        for coef, grad, moment in zip(coefs, grads, moments, strict=True):
            moment[0] = beta1 * moment[0] + (1 - beta1) * grad
            moment[1] = beta2 * moment[1] + (1 - beta2) * grad**2
            corrected_first = moment[0] / (1 - beta1**step)
            corrected_second = moment[1] / (1 - beta2**step)
            coef[...] -= self.learning_rate * corrected_first / (np.sqrt(corrected_second) + ADAM_EPSILON)

    def _discriminator_step(
        self: Self,
        X: FloatArray,
        labels: FloatArray,
        noise: FloatArray,
        moments: list[list[FloatArray]],
        step: int,
    ) -> float:
        """Update the discriminator to tell the batch from the samples of the noise, and return its loss."""
        _, _, fake = self._generate(noise, labels)
        inputs = np.vstack([np.hstack([X, labels]), np.hstack([fake, labels])])
        hidden, logits = _forward(self.discriminator_coefs_, inputs)
        real_loss, real_grad = _logistic_loss(logits[: X.shape[0]], 1.0)
        fake_loss, fake_grad = _logistic_loss(logits[X.shape[0] :], 0.0)
        grads, _ = _backward(self.discriminator_coefs_, inputs, hidden, np.vstack([real_grad, fake_grad]))
        self._adam(self.discriminator_coefs_, grads, moments, step)
        return real_loss + fake_loss

    def _generator_step(
        self: Self,
        labels: FloatArray,
        noise: FloatArray,
        moments: list[list[FloatArray]],
        step: int,
    ) -> float:
        """Update the generator so that the discriminator takes its samples for real ones, and return its loss."""
        inputs, hidden, fake = self._generate(noise, labels)
        fake_inputs = np.hstack([fake, labels])
        d_hidden, d_logits = _forward(self.discriminator_coefs_, fake_inputs)
        loss, grad = _logistic_loss(d_logits, 1.0)
        _, grad_inputs = _backward(self.discriminator_coefs_, fake_inputs, d_hidden, grad)
        grad_logits = grad_inputs[:, : fake.shape[1]] * fake * (1.0 - fake)
        grads, _ = _backward(self.generator_coefs_, inputs, hidden, grad_logits)
        self._adam(self.generator_coefs_, grads, moments, step)
        return loss

    def _fit(self: Self, X: FloatArray, y: Array | None, random_state: np.random.RandomState) -> None:
        """Train the generator against the discriminator on the scaled samples and their one-hot classes."""
        n_samples, n_features = X.shape
        self.classes_, codes = np.unique(np.asarray(y), return_inverse=True)
        labels = np.eye(self.classes_.size)[codes]
        self.data_min_ = X.min(axis=0)
        data_range = X.max(axis=0) - self.data_min_
        self.data_range_ = np.where(data_range > 0, data_range, 1.0)
        X_scaled = (X - self.data_min_) / self.data_range_
        g_moments, d_moments = self._initialize(n_features, random_state)
        noise_dim = self.generator_coefs_[0].shape[0] - self.classes_.size
        batch_size = self.batch_size or min(n_samples, max(MIN_BATCH_SIZE, n_samples // BATCH_FRACTION))
        step = 0
        self.discriminator_loss_, self.generator_loss_ = np.zeros(self.n_epochs), np.zeros(self.n_epochs)
        for epoch in range(self.n_epochs):
            order = random_state.permutation(n_samples)
            batches = [order[start : start + batch_size] for start in range(0, n_samples, batch_size)]
            for batch in batches:
                step += 1
                noise = random_state.uniform(-1.0, 1.0, size=(batch.size, noise_dim))
                d_loss = self._discriminator_step(X_scaled[batch], labels[batch], noise, d_moments, step)
                g_loss = self._generator_step(labels[batch], noise, g_moments, step)
                self.discriminator_loss_[epoch] += d_loss / len(batches)
                self.generator_loss_[epoch] += g_loss / len(batches)

    def _sample(self: Self, n_samples: int, y: object = None) -> FloatArray:
        """Return samples of a class from uniform noise."""
        labels = np.zeros((n_samples, self.classes_.size))
        labels[:, np.flatnonzero(self.classes_ == y)[0]] = 1.0
        noise_dim = self.generator_coefs_[0].shape[0] - self.classes_.size
        noise = self.random_state_.uniform(-1.0, 1.0, size=(n_samples, noise_dim))
        _, _, samples = self._generate(noise, labels)
        return samples * self.data_range_ + self.data_min_

    def fit(self: Self, X: FeatureLike, y: TargetLike) -> Self:  # type: ignore[override]  # y is required
        """Train the generator against the discriminator on the samples and their classes.

        Args:
            X:
                The input data.

            y:
                The class labels.

        Returns:
            The fitted generator.
        """
        return super().fit(X, y)

    def sample(self: Self, n_samples: int, y: object) -> FloatArray:  # type: ignore[override]  # y is required
        """Generate samples of a class.

        Args:
            n_samples:
                The number of samples.

            y:
                The class label of the samples.

        Returns:
            The samples, on the scale of the input.

        Raises:
            ValueError: If the class is not among the classes of the fit.
        """
        check_is_fitted(self)
        if y not in self.classes_:
            error_msg = f'The class {y!r} is not among the classes of the fit, {self.classes_.tolist()}.'
            raise ValueError(error_msg)
        return self._sample(n_samples, y)


class ForestFlow(BaseGenerator):
    """Forest flow, a generator that learns a flow from noise to the data with tree ensembles.

    ForestFlow, or Forest-Diffusion (Jolicoeur-Martineau, Fatras, Kachman, AISTATS 2024), scales the features to
    [-1, 1] and pairs each sample, duplicated `duplicate_K` times, with Gaussian noise. At each of `n_t` noise levels
    `t`, a regressor learns the velocity `x - noise` from the interpolation `t * x + (1 - t) * noise`. Sampling starts
    from noise and follows the learned velocities with Euler steps, then scales back and clips to the range of the
    data. A regressor without multi-output support is fitted per feature.

    The cost is `n_t` regressor fits, times the features for a single-output regressor, on `duplicate_K` times the
    samples.

    Args:
        regressor:
            The regressor of the velocity. If `None`, a gradient boosting regressor with a learning rate of 0.3 and a
            maximum depth of 7, as in the paper.

        n_t:
            The number of noise levels and of Euler steps.

        duplicate_K:
            The number of noise draws per sample.

        random_state:
            Control the noise and the regressors.

    Attributes:
        regressors_ (list[object]):
            The fitted regressor of each noise level.

        data_min_ (numpy.ndarray):
            The minimum of each feature.

        data_max_ (numpy.ndarray):
            The maximum of each feature.

        random_state_ (numpy.random.RandomState):
            The random number generator of the sampling.

        n_features_in_ (int):
            The number of features of the input.

    Examples:
        >>> import numpy as np
        >>> from sklearn.linear_model import LinearRegression
        >>> from imblearn_extra.classification.tabular.generative import ForestFlow
        >>> X = np.random.RandomState(0).normal(size=(50, 2))
        >>> flow = ForestFlow(LinearRegression(), n_t=10, duplicate_K=5, random_state=0).fit(X)
        >>> flow.sample(4).shape
        (4, 2)
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseGenerator._parameter_constraints,
        'regressor': [HasMethods(['fit', 'predict']), None],
        'n_t': [Interval(Integral, 2, None, closed='left')],
        'duplicate_K': [Interval(Integral, 1, None, closed='left')],
    }

    def __init__(
        self: Self,
        regressor: object | None = None,
        n_t: int = 50,
        duplicate_K: int = 100,
        random_state: RandomStateLike = None,
    ) -> None:
        super().__init__(random_state=random_state)
        self.regressor = regressor
        self.n_t = n_t
        self.duplicate_K = duplicate_K

    def _fit(self: Self, X: FloatArray, y: Array | None, random_state: np.random.RandomState) -> None:
        """Fit a regressor of the velocity at each noise level."""
        self.data_min_, self.data_max_ = X.min(axis=0), X.max(axis=0)
        data_range = np.where(self.data_max_ > self.data_min_, self.data_max_ - self.data_min_, 1.0)
        X_scaled = 2.0 * (X - self.data_min_) / data_range - 1.0
        targets = np.tile(X_scaled, (self.duplicate_K, 1))
        noise = random_state.normal(size=targets.shape)
        velocity = targets - noise
        regressor = (
            HistGradientBoostingRegressor(learning_rate=0.3, max_depth=7)
            if self.regressor is None
            else clone(self.regressor)
        )
        if not get_tags(regressor).target_tags.multi_output:
            regressor = MultiOutputRegressor(regressor)
        self.regressors_ = []
        for level in np.linspace(FLOW_EPSILON, 1.0, self.n_t):
            fitted = clone(regressor)
            fitted.set_params(
                **{
                    name: random_state.randint(SEED_BOUND)
                    for name in fitted.get_params()
                    if name.endswith('random_state')
                },
            )
            self.regressors_.append(fitted.fit(level * targets + (1.0 - level) * noise, velocity))

    def _sample(self: Self, n_samples: int, y: object = None) -> FloatArray:
        """Return samples that follow the learned flow from noise, within the range of the input."""
        samples = self.random_state_.normal(size=(n_samples, self.n_features_in_))
        step = 1.0 / (self.n_t - 1)
        for level in range(self.n_t - 1):
            samples = samples + step * np.asarray(self.regressors_[level].predict(samples)).reshape(samples.shape)
        data_range = self.data_max_ - self.data_min_
        return np.clip((samples + 1.0) / 2.0 * data_range + self.data_min_, self.data_min_, self.data_max_)


class AdversarialRandomForest(BaseGenerator):
    """Adversarial random forest, a generator from the leaves of a forest that cannot tell real from synthetic rows.

    The adversarial random forest of Watson, Blesch, Kapar, and Wright (AISTATS 2023) starts from synthetic rows whose
    features are shuffled independently, and fits a random forest that separates them from the real rows. While its
    out-of-bag accuracy is above `0.5 + delta`, it draws new synthetic rows, each from a random leaf of a random
    tree, with every feature taken independently from the real rows of the leaf, and fits a new forest. It keeps the
    forest before the last one. Each leaf then gets the share of the real rows it holds, and a normal distribution
    per feature, with the mean and deviation of its real rows, truncated to the bounds of the leaf within the range
    of the data. Sampling draws a leaf of a random tree by its share and each feature from its distribution. A leaf
    with fewer than `min_samples_leaf` real rows is replaced by its nearest ancestor with enough, so that no leaf
    copies a single real row.

    Args:
        n_estimators:
            The number of trees of each forest.

        min_samples_leaf:
            The minimum number of samples of a leaf in the forest, and of real rows of a leaf in the density.

        delta:
            The tolerance of the out-of-bag accuracy above one half.

        max_iter:
            The maximum number of adversarial rounds.

        early_stop:
            Whether to stop when the accuracy rises from one round to the next.

        random_state:
            Control the forests, the synthetic rows, and the sampling.

    Attributes:
        forest_ (sklearn.ensemble.RandomForestClassifier):
            The forest whose leaves define the density.

        accuracies_ (list[float]):
            The out-of-bag accuracy of each forest.

        leaf_weights_ (numpy.ndarray):
            The probability of each leaf, over the leaves of all trees.

        leaf_mean_ (numpy.ndarray):
            The mean of each feature in each leaf.

        leaf_scale_ (numpy.ndarray):
            The standard deviation of each feature in each leaf.

        leaf_lower_ (numpy.ndarray):
            The lower bound of each feature in each leaf.

        leaf_upper_ (numpy.ndarray):
            The upper bound of each feature in each leaf.

        random_state_ (numpy.random.RandomState):
            The random number generator of the sampling.

        n_features_in_ (int):
            The number of features of the input.

    Examples:
        >>> import numpy as np
        >>> from imblearn_extra.classification.tabular.generative import AdversarialRandomForest
        >>> X = np.random.RandomState(0).normal(size=(100, 2))
        >>> arf = AdversarialRandomForest(n_estimators=10, random_state=0).fit(X)
        >>> arf.sample(4).shape
        (4, 2)
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseGenerator._parameter_constraints,
        'n_estimators': [Interval(Integral, 1, None, closed='left')],
        'min_samples_leaf': [Interval(Integral, 1, None, closed='left')],
        'delta': [Interval(Real, 0, 0.5, closed='both')],
        'max_iter': [Interval(Integral, 0, None, closed='left')],
        'early_stop': ['boolean'],
    }

    def __init__(
        self: Self,
        n_estimators: int = 30,
        min_samples_leaf: int = 5,
        delta: float = 0.0,
        max_iter: int = 10,
        early_stop: bool = True,
        random_state: RandomStateLike = None,
    ) -> None:
        super().__init__(random_state=random_state)
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.delta = delta
        self.max_iter = max_iter
        self.early_stop = early_stop

    def _discriminate(
        self: Self,
        X: FloatArray,
        X_synthetic: FloatArray,
        random_state: np.random.RandomState,
    ) -> RandomForestClassifier:
        """Return a forest fitted to separate the real rows from the synthetic ones."""
        forest = RandomForestClassifier(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            oob_score=True,
            random_state=random_state.randint(SEED_BOUND),
        )
        return forest.fit(np.vstack([X, X_synthetic]), np.repeat([0, 1], [X.shape[0], X_synthetic.shape[0]]))

    def _fit(self: Self, X: FloatArray, y: Array | None, random_state: np.random.RandomState) -> None:
        """Train the forest adversarially and estimate the density of its leaves."""
        X_synthetic = np.column_stack([random_state.permutation(column) for column in X.T])
        forest = self._discriminate(X, X_synthetic, random_state)
        self.accuracies_ = [float(forest.oob_score_)]
        for _ in range(self.max_iter):
            if self.accuracies_[-1] <= 0.5 + self.delta:
                break
            X_synthetic = _draw_within_leaves(forest, X, X.shape[0], random_state)
            next_forest = self._discriminate(X, X_synthetic, random_state)
            self.accuracies_.append(float(next_forest.oob_score_))
            converged = self.accuracies_[-1] <= 0.5 + self.delta
            plateau = self.early_stop and self.accuracies_[-1] > self.accuracies_[-2]
            if converged or plateau:
                break
            forest = next_forest
        self.forest_ = forest
        self._estimate_density(X)

    def _estimate_density(self: Self, X: FloatArray) -> None:
        """Estimate the share and the truncated normal of each leaf from the real rows."""
        weights, means, scales, lowers, uppers = [], [], [], [], []
        indicator, offsets = self.forest_.decision_path(X)
        indicator = indicator.tocsc()
        for index, tree in enumerate(self.forest_.estimators_):
            membership = indicator[:, offsets[index] : offsets[index + 1]]
            counts = np.asarray(membership.sum(axis=0)).ravel()
            parents = _node_parents(tree)
            nodes = tree.apply(X)
            while np.any(small := (counts[nodes] < self.min_samples_leaf) & (parents[nodes] >= 0)):
                nodes[small] = parents[nodes[small]]
            lower, upper = _node_bounds(tree, X.shape[1])
            for node, count in zip(*np.unique(nodes, return_counts=True), strict=True):
                members = X[membership[:, node].nonzero()[0]]
                weights.append(count / X.shape[0] / self.n_estimators)
                means.append(members.mean(axis=0))
                scales.append(members.std(axis=0))
                lowers.append(np.maximum(lower[node], X.min(axis=0)))
                uppers.append(np.minimum(upper[node], X.max(axis=0)))
        self.leaf_weights_ = np.array(weights) / np.sum(weights)
        self.leaf_mean_, self.leaf_scale_ = np.array(means), np.array(scales)
        self.leaf_lower_, self.leaf_upper_ = np.array(lowers), np.array(uppers)

    def _sample(self: Self, n_samples: int, y: object = None) -> FloatArray:
        """Return samples from the leaves of the forest."""
        leaves = self.random_state_.choice(self.leaf_weights_.size, size=n_samples, p=self.leaf_weights_)
        mean, scale = self.leaf_mean_[leaves], self.leaf_scale_[leaves]
        constant = scale == 0
        safe_scale = np.where(constant, 1.0, scale)
        lower = np.where(constant, -1.0, (self.leaf_lower_[leaves] - mean) / safe_scale)
        upper = np.where(constant, 1.0, (self.leaf_upper_[leaves] - mean) / safe_scale)
        draws = stats.truncnorm.rvs(lower, upper, random_state=self.random_state_, size=mean.shape)
        return np.where(constant, mean, mean + safe_scale * draws)
