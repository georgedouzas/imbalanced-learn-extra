"""Benchmark the LLM tabular oversampler against SMOTENC and random oversampling on two of EPIC's datasets.

Usage: python run.py <OpenML data home> <cache directory>

The LLM is Claude Haiku reached through the Claude Code CLI (`claude -p`). Every response is cached in the cache
directory, so a rerun makes no call.
"""

import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from joblib import Memory, Parallel, delayed
from sklearn.compose import make_column_transformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from imblearn_extra.classification.tabular.llm import LLMTabularOverSampler

SEEDS = [0, 1, 2]
N_MAJORITY, N_MINORITY = 300, 20
N_TEST_MAJORITY, N_TEST_MINORITY = 2000, 200
MAX_MISSING = 0.3
N_ROWS = 30
TEMPLATE = (
    'Below are rows of a tabular dataset, written as CSV in sets. Each set starts with the header and holds rows of '
    'every class, grouped by class, which is the first column. Codes of three letters or digits stand for categories. '
    f'Continue after the last header with one new set of {N_ROWS} new, realistic rows, grouped by class like the sets '
    'above, with the same columns, codes, and number formats. Return only the CSV rows.\n\n{examples}'
)
DATASETS = {'Sick': (38, 'sick'), 'Income': (1590, '>50K')}
METHODS = ['No oversampling', 'Random oversampling', 'SMOTENC', 'EPIC']


def claude(prompt):
    """Ask Claude Haiku through the Claude Code CLI and return its answer."""
    for _ in range(3):
        result = subprocess.run(
            ['claude', '-p', '--model', 'haiku', prompt],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
            cwd='/tmp',
        )
        if result.returncode == 0:
            return result.stdout
    return ''


def llm(prompt, n_samples):
    """Return the answer as one response."""
    answer = claude_cached(prompt)
    return [answer] if answer.strip() else []


def load(data_id, minority, data_home):
    """Return the features and the binary target, with mostly-missing columns dropped and the rest imputed."""
    X, y = fetch_openml(data_id=data_id, as_frame=True, return_X_y=True, data_home=data_home)
    X = X.loc[:, X.isna().mean() <= MAX_MISSING]
    for column in X.columns:
        if isinstance(X[column].dtype, pd.CategoricalDtype):
            X[column] = X[column].cat.remove_unused_categories()
            X[column] = X[column].fillna(X[column].mode()[0])
        else:
            X[column] = X[column].fillna(X[column].median())
    X = X.loc[:, X.nunique() > 1]
    return X, (y.astype(str) == minority).astype(int).rename('target')


def split(X, y, seed):
    """Draw a small imbalanced training set and a larger test set."""
    rng = np.random.RandomState(seed)
    majority, minority = rng.permutation(np.flatnonzero(y == 0)), rng.permutation(np.flatnonzero(y == 1))
    train = np.concatenate([majority[:N_MAJORITY], minority[:N_MINORITY]])
    test = np.concatenate(
        [majority[N_MAJORITY : N_MAJORITY + N_TEST_MAJORITY], minority[N_MINORITY : N_MINORITY + N_TEST_MINORITY]],
    )
    return X.iloc[train].reset_index(drop=True), y.iloc[train], X.iloc[test], y.iloc[test]


def classifiers(X):
    """Return a gradient boosting model on native categories and a one-hot logistic regression."""
    categorical = [column for column in X.columns if isinstance(X[column].dtype, pd.CategoricalDtype)]
    numeric = [column for column in X.columns if column not in categorical]
    encoder = make_column_transformer(
        (OneHotEncoder(handle_unknown='ignore'), categorical),
        (StandardScaler(), numeric),
    )
    return {
        'Gradient boosting': HistGradientBoostingClassifier(categorical_features='from_dtype', random_state=0),
        'Logistic regression': make_pipeline(encoder, LogisticRegression(max_iter=2000)),
    }


def resample(method, X, y, seed):
    """Return the training data oversampled by the method."""
    if method == 'No oversampling':
        return X, y, 0
    if method == 'Random oversampling':
        return (*RandomOverSampler(random_state=seed).fit_resample(X, y), 0)
    if method == 'SMOTENC':
        categorical = [isinstance(X[column].dtype, pd.CategoricalDtype) for column in X.columns]
        if not any(categorical):
            from imblearn.over_sampling import SMOTE  # noqa: PLC0415

            return (*SMOTE(random_state=seed).fit_resample(X, y), 0)
        return (*SMOTENC(categorical, random_state=seed).fit_resample(X, y), 0)
    sampler = LLMTabularOverSampler(llm, template=TEMPLATE, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        X_res, y_res = sampler.fit_resample(X, y)
    return X_res, y_res, sampler.n_calls_


def run(name, X, y, seed, method):
    """Return the scores of every classifier for one dataset, seed, and method."""
    X_train, y_train, X_test, y_test = split(X, y, seed)
    X_res, y_res, n_calls = resample(method, X_train, y_train, seed)
    rows = []
    for classifier_name, classifier in classifiers(X_train).items():
        predictions = classifier.fit(X_res, y_res).predict(X_test)
        rows.append(
            {
                'dataset': name,
                'seed': seed,
                'method': method,
                'classifier': classifier_name,
                'balanced_accuracy': balanced_accuracy_score(y_test, predictions),
                'minority_f1': f1_score(y_test, predictions),
                'synthetic': len(y_res) - len(y_train),
                'n_calls': n_calls,
            },
        )
    return rows


claude_cached = claude

if __name__ == '__main__':
    data_home, cache = sys.argv[1], sys.argv[2]
    claude_cached = Memory(cache, verbose=0).cache(claude)
    data = {name: load(data_id, minority, data_home) for name, (data_id, minority) in DATASETS.items()}
    jobs = [(name, seed, method) for name in data for seed in SEEDS for method in METHODS]
    results = Parallel(n_jobs=len(data) * len(SEEDS), backend='threading')(
        delayed(run)(name, *data[name], seed, method) for name, seed, method in jobs
    )
    frame = pd.DataFrame([row for rows in results for row in rows])
    frame.to_csv(Path(__file__).parent / 'results.csv', index=False)
    summary = frame.groupby(['dataset', 'method'], sort=False)[['balanced_accuracy', 'minority_f1']].agg(
        ['mean', 'std']
    )
    print(summary.round(3).to_string())
    by_classifier = frame.groupby(['dataset', 'classifier', 'method'], sort=False)['balanced_accuracy'].mean()
    print(by_classifier.round(3).to_string())
    print(frame.groupby(['dataset', 'method'], sort=False)[['synthetic', 'n_calls']].mean().to_string())
