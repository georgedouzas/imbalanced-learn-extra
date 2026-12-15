[scikit-learn]: <http://scikit-learn.org/stable/>
[imbalanced-learn]: <http://imbalanced-learn.org/stable/>
[SOMO]: <https://www.sciencedirect.com/science/article/abs/pii/S0957417417302324>
[KMeans-SMOTE]: <https://www.sciencedirect.com/science/article/abs/pii/S0020025518304997>
[G-SOMO]: <https://www.sciencedirect.com/science/article/abs/pii/S095741742100662X>
[black badge]: <https://img.shields.io/badge/%20style-black-000000.svg>
[black]: <https://github.com/psf/black>
[pydocstringformatter badge]: <https://img.shields.io/badge/%20formatter-pydocstringformatter-fedcba.svg>
[pydocstringformatter]: <https://github.com/DanielNoord/pydocstringformatter>
[ruff badge]: <https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/charliermarsh/ruff/main/assets/badge/v1.json>
[ruff]: <https://github.com/charliermarsh/ruff>
[mypy badge]: <http://www.mypy-lang.org/static/mypy_badge.svg>
[mypy]: <http://mypy-lang.org>
[properdocs badge]: <https://img.shields.io/badge/docs-properdocs-blue.svg?style=flat>
[properdocs]: <https://properdocs.org>
[pip-audit badge]: <https://img.shields.io/badge/security-pip--audit-green>
[pip-audit]: <https://github.com/pypa/pip-audit>
[bandit badge]: <https://img.shields.io/badge/security-bandit-yellow>
[bandit]: <https://github.com/PyCQA/bandit>
[pytest badge]: <https://img.shields.io/badge/tests-pytest-blue>
[pytest]: <https://github.com/pytest-dev/pytest>
[coverage badge]: <https://img.shields.io/badge/coverage-pytest--cov-blue>
[coverage]: <https://github.com/nedbat/coveragepy>
[interrogate badge]: <https://img.shields.io/badge/docstring-interrogate-blue>
[interrogate]: <https://github.com/econchick/interrogate>
[pre-commit badge]: <https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit>
[pre-commit]: <https://github.com/pre-commit/pre-commit>
[nox badge]: <https://img.shields.io/badge/%F0%9F%A6%8A-Nox-D85E00.svg>
[nox]: <https://github.com/wntrblm/nox>
[version badge]: <https://img.shields.io/pypi/v/imbalanced-learn-extra.svg>
[pythonversion badge]: <https://img.shields.io/pypi/pyversions/imbalanced-learn-extra.svg>
[downloads badge]: <https://img.shields.io/pypi/dd/imbalanced-learn-extra>
[discussions]: <https://github.com/georgedouzas/imbalanced-learn-extra/discussions>
[discussions badge]: <https://img.shields.io/github/discussions/georgedouzas/imbalanced-learn-extra>
[ci]: <https://github.com/georgedouzas/imbalanced-learn-extra/actions?query=workflow>
[ci badge]: <https://github.com/georgedouzas/imbalanced-learn-extra/actions/workflows/ci.yml/badge.svg?branch=main>
[doc]: <https://github.com/georgedouzas/imbalanced-learn-extra/actions?query=workflow>
[doc badge]: <https://github.com/georgedouzas/imbalanced-learn-extra/actions/workflows/doc.yml/badge.svg?branch=main>

# imbalanced-learn-extra

[![ci][ci badge]][ci] [![doc][doc badge]][doc]

| Category          | Tools    |
| ------------------| -------- |
| **Development**   | [![black][black badge]][black] [![ruff][ruff badge]][ruff] [![mypy][mypy badge]][mypy] [![pydocstringformatter][pydocstringformatter badge]][pydocstringformatter] |
| **Testing**       | [![pytest][pytest badge]][pytest] [![coverage][coverage badge]][coverage] [![interrogate][interrogate badge]][interrogate] |
| **Security**      | [![pip-audit][pip-audit badge]][pip-audit] [![bandit][bandit badge]][bandit] |
| **Automation**    | [![nox][nox badge]][nox] [![pre-commit][pre-commit badge]][pre-commit] |
| **Package**       | ![version][version badge] ![pythonversion][pythonversion badge] ![downloads][downloads badge] |
| **Documentation** | [![properdocs][properdocs badge]][properdocs]|
| **Communication** | [![discussions][discussions badge]][discussions] |

## Introduction

`imbalanced-learn-extra` is a Python package that extends [imbalanced-learn]. It implements algorithms that are not included in
[imbalanced-learn] due to their novelty or lower citation number. The current version includes the following:

- A general interface for clustering-based oversampling algorithms.

- The Geometric SMOTE algorithm. It is a geometrically enhanced drop-in replacement for SMOTE, that handles numerical as well as
categorical features.

- Simplicial SMOTE and its borderline and ADASYN variants, which generate samples inside the simplices of the minority
  neighborhood graph instead of only on its edges.

- Generative oversampling with `GenerativeOverSampler`, which draws the samples of each class from a generative model,
  with a conditional GAN, ForestFlow, and adversarial random forests, the overlap class, and a memorization check.

- Curated oversampling with `CuratedOverSampler`, which keeps only the synthetic samples of any oversampler that an
  estimator trained on the real data assigns to their class confidently, after Curated LLM.

- LLM tabular oversampling with `LLMTabularOverSampler`, which prompts a caller-supplied LLM with class-balanced rows
  written as CSV, with categorical values mapped to unique tokens, and keeps the generated rows that pass a schema
  validation, after EPIC.

- Text oversampling with `TextOverSampler`, which asks a pluggable generator, such as `PromptGenerator` with a
  caller-supplied LLM, for new texts of a class and keeps only those its filters accept.

- Prompt optimization with `TextualGradientOptimizer`, which rewrites the prompt of an LLM generator from the recall of
  its class on held-out real data, after TextGrad, for both text and tabular LLM oversampling.

- Oversampling of text in the embedding space of a frozen encoder with `EmbeddingOverSampler`, and the experimental
  `InterpolationGenerator`, which decodes synthetic embeddings to text for `TextOverSampler`.

- Regression oversampling with `RegressionOverSampler`, which converts any oversampler into one that oversamples the rare
  values of a continuous target.

## Installation

For user installation, `imbalanced-learn-extra` is currently available on the PyPi's repository, and you can
install it via `pip`:

```bash
pip install imbalanced-learn-extra
```

Development installation requires to clone the repository and then use [PDM](https://github.com/pdm-project/pdm) to install the
project as well as the main and development dependencies. PDM installs through
[uv](https://github.com/astral-sh/uv), so both must be installed:

```bash
git clone https://github.com/georgedouzas/imbalanced-learn-extra.git
cd imbalanced-learn-extra
pdm install
```

SOM clusterer requires optional dependencies:

```bash
pip install imbalanced-learn-extra[som]
```

## Usage

All the classes included in `imbalanced-learn-extra` follow the [imbalanced-learn] API using the functionality of the base
oversampler. Using [scikit-learn] convention, the data are represented as follows:

- Input data `X`: 2D array-like or sparse matrices, or a 1D sequence of strings for the text samplers.
- Targets `y`: 1D array-like.

The oversamplers implement a `fit` method to learn from `X` and `y`:

```python
oversampler.fit(X, y)
```

They also implement a `fit_resample` method to resample `X` and `y`:

```python
X_resampled, y_resampled = clustering_based_oversampler.fit_resample(X, y)
```

Oversampling is not always the right tool for imbalanced data. For strong classifiers, tuning the decision threshold
often works as well and keeps the predicted probabilities calibrated. The section
[When to oversample](https://georgedouzas.github.io/imbalanced-learn-extra/overview/user_guide/#when-to-oversample) of
the user guide says when to use the samplers of this package and when to tune the threshold instead.

## Citing `imbalanced-learn-extra`

If you use `imbalanced-learn-extra` in your work, please cite its software paper:

- Douzas, G., Bacao, F. (2026). imbalanced-learn-extra: A Python Package for Novel Oversampling Algorithms. Journal of
  Open Research Software, 14(1), 1. <https://doi.org/10.5334/jors.459>

```bibtex
@article{douzas2026imbalanced,
  title   = {imbalanced-learn-extra: A Python Package for Novel Oversampling Algorithms},
  author  = {Douzas, Georgios and Bacao, Fernando},
  journal = {Journal of Open Research Software},
  volume  = {14},
  number  = {1},
  pages   = {1},
  year    = {2026},
  doi     = {10.5334/jors.459}
}
```

If you use a specific algorithm, please also cite its paper.

Publications using clustering-based oversampling:

- [G. Douzas, F. Bacao, "Self-Organizing Map Oversampling (SOMO) for imbalanced data set learning", Expert Systems with
    Applications, vol. 82, pp. 40-52, 2017.][SOMO]
- [G. Douzas, F. Bacao, F. Last, "Improving imbalanced learning through a heuristic oversampling method based on k-means and
    SMOTE", Information Sciences, vol. 465, pp. 1-20, 2018.][KMeans-SMOTE]
- [G. Douzas, F. Bacao, F. Last, "G-SOMO: An oversampling approach based on self-organized maps and geometric SMOTE", Expert
    Systems with Applications, vol. 183,115230, 2021.][G-SOMO]

Publications using Geometric-SMOTE:

- Douzas, G., Bacao, B. (2019). Geometric SMOTE: a geometrically enhanced
  drop-in replacement for SMOTE. Information Sciences, 501, 118-135.
  <https://doi.org/10.1016/j.ins.2019.06.007>

- Fonseca, J., Douzas, G., Bacao, F. (2021). Increasing the Effectiveness of
  Active Learning: Introducing Artificial Data Generation in Active Learning
  for Land Use/Land Cover Classification. Remote Sensing, 13(13), 2619.
  <https://doi.org/10.3390/rs13132619>

- Douzas, G., Bacao, F., Fonseca, J., Khudinyan, M. (2019). Imbalanced
  Learning in Land Cover Classification: Improving Minority Classes’
  Prediction Accuracy Using the Geometric SMOTE Algorithm. Remote Sensing,
  11(24), 3040. <https://doi.org/10.3390/rs11243040>

- Camacho, L., Douzas, G., Bacao, F. (2022). Geometric SMOTE for regression.
  Expert Systems with Applications, 193, 116387.
  <https://doi.org/10.1016/j.eswa.2021.116387>

Publication of the conditional GAN oversampler:

- Douzas, G., Bacao, F. (2018). Effective data generation for imbalanced learning using conditional generative
  adversarial networks. Expert Systems with Applications, 91, 464-471.
  <https://doi.org/10.1016/j.eswa.2017.09.030>

Publication of Simplicial SMOTE:

- Kachan, O., Savchenko, A., Gusev, G. (2025). Simplicial SMOTE: Oversampling Solution to the Imbalanced Learning
  Problem. Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining.
  <https://doi.org/10.1145/3690624.3709268>

## User Support

If you encounter a bug, have a question, or would like to request a new feature, you can get support through the project’s GitHub
issue tracker.

- **Report a bug:** Open a [new issue](https://github.com/georgedouzas/imbalanced-learn-extra/issues/new)
  and describe the problem, including steps to reproduce it and your environment details.
- **Request a feature:** Open a [new issue](https://github.com/georgedouzas/imbalanced-learn-extra/issues/new)
  describing the functionality you’d like to see added.
- **Ask a question or request help:** Use the [Q&A discussion board](https://github.com/georgedouzas/imbalanced-learn-extra/discussions)
  for general usage questions or clarifications.

Before opening a new issue, please check the [existing issues](https://github.com/georgedouzas/imbalanced-learn-extra/issues)
to see if your question or problem has already been addressed.

## Spec-driven development

The project's engineering constitution lives in `openspec/constitution.md` and binds all work. The
project uses [OpenSpec](https://github.com/Fission-AI/OpenSpec) for spec-driven development: run
`openspec init` once to add the workflow, and `openspec/config.yaml` already names the constitution
as binding.
