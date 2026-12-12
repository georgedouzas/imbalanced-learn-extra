"""Benchmark text oversampling on two public imbalanced text datasets.

Usage: python run.py <path to SMSSpamCollection> <cache directory>

The LLM is Claude Haiku reached through the Claude Code CLI (`claude -p`). Every response is cached in the cache
directory, so a rerun makes no call.
"""

import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import make_pipeline
from joblib import Parallel, delayed
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score

from imblearn_extra.text.generation import PromptGenerator, TextOverSampler

SEEDS = [0, 1, 2]
N_MAJORITY, N_MINORITY = 300, 15
N_TEST_MAJORITY, N_TEST_MINORITY = 1000, 100
INSTRUCTION = '\n\nReturn exactly {n_samples} texts, one per line, with no numbering, no quotes, and no other words.'


def llm(prompt, n_samples):
    """Ask Claude Haiku through the Claude Code CLI and return one text per line."""
    for _ in range(3):
        result = subprocess.run(
            ['claude', '-p', '--model', 'haiku', prompt + INSTRUCTION.format(n_samples=n_samples)],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
            cwd='/tmp',
        )
        if result.returncode == 0:
            lines = [line.strip().lstrip('-*0123456789. ').strip() for line in result.stdout.splitlines()]
            return [line for line in lines if line][:n_samples]
    return []


def load_sms(path):
    """Return the SMS Spam Collection texts and labels."""
    data = pd.read_csv(path, sep='\t', header=None, names=['label', 'text'], quoting=3)
    return data['text'].to_numpy(dtype=object), data['label'].to_numpy(dtype=object)


def load_newsgroups():
    """Return the texts of two newsgroups, labelled by topic."""
    data = fetch_20newsgroups(subset='all', categories=['rec.autos', 'sci.med'], remove=('headers', 'footers', 'quotes'))
    texts = np.array([' '.join(text.split()[:120]) for text in data.data], dtype=object)
    labels = np.array(['car', 'medicine'], dtype=object)[data.target]
    keep = np.array([len(text.split()) >= 5 for text in texts])
    return texts[keep], labels[keep]


def split(texts, labels, majority, minority, seed):
    """Draw an imbalanced training set and a held-out test set."""
    rng = np.random.RandomState(seed)
    majority_index = rng.permutation(np.flatnonzero(labels == majority))
    minority_index = rng.permutation(np.flatnonzero(labels == minority))
    train = np.concatenate([majority_index[:N_MAJORITY], minority_index[:N_MINORITY]])
    test = np.concatenate(
        [
            majority_index[N_MAJORITY : N_MAJORITY + N_TEST_MAJORITY],
            minority_index[N_MINORITY : N_MINORITY + N_TEST_MINORITY],
        ],
    )
    return texts[train], labels[train], texts[test], labels[test]


class TfidfEmbedder:
    """Embed texts with a TF-IDF vectorizer fitted on the training texts."""

    def __init__(self, texts):
        self.vectorizer = TfidfVectorizer(sublinear_tf=True).fit(texts)

    def __call__(self, texts):
        """Return the dense embeddings."""
        return self.vectorizer.transform(texts).toarray()


def evaluate(name, dataset, minority, seed, X_train, y_train, X_test, y_test, memory):
    """Fit a classifier after the named oversampling and score it on the test set."""
    classifier = make_pipeline(TfidfVectorizer(sublinear_tf=True), LogisticRegression(max_iter=1000))
    sampler_texts, sampler_labels, n_synthetic, rejected = X_train, y_train, 0, {}
    if name == 'Random oversampling':
        index, _ = RandomOverSampler(random_state=seed).fit_resample(np.arange(len(X_train)).reshape(-1, 1), y_train)
        sampler_texts, sampler_labels = X_train[index.ravel()], y_train[index.ravel()]
    elif name.startswith('Text oversampling'):
        sampler = TextOverSampler(
            PromptGenerator(llm, batch_size=20, memory=memory),
            TfidfEmbedder(X_train),
            filters=None if name.endswith('filters') else [],
            random_state=seed,
        )
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            sampler_texts, sampler_labels = sampler.fit_resample(X_train, y_train)
        n_synthetic = len(sampler_texts) - len(X_train)
        rejected = pd.Series([record['reason'] for record in sampler.history_]).value_counts().to_dict()
    classifier.fit(list(sampler_texts), sampler_labels)
    y_pred = classifier.predict(list(X_test))
    return {
        'dataset': dataset,
        'seed': seed,
        'method': name,
        'balanced_accuracy': balanced_accuracy_score(y_test, y_pred),
        'minority_f1': f1_score(y_test, y_pred, pos_label=minority),
        'synthetic': n_synthetic,
        'rejected': rejected,
    }


def run_dataset(dataset, texts, labels, majority, minority, seed, memory):
    """Score every method on one split."""
    X_train, y_train, X_test, y_test = split(texts, labels, majority, minority, seed)
    methods = ['No oversampling', 'Random oversampling', 'Text oversampling with filters', 'Text oversampling']
    return [evaluate(name, dataset, minority, seed, X_train, y_train, X_test, y_test, memory) for name in methods]


def main(sms_path, cache):
    """Run the benchmark and write the results."""
    datasets = [
        ('SMS Spam Collection', *load_sms(sms_path), 'ham', 'spam'),
        ('20 Newsgroups, autos vs medicine', *load_newsgroups(), 'car', 'medicine'),
    ]
    rows = Parallel(n_jobs=len(datasets) * len(SEEDS), backend='threading')(
        delayed(run_dataset)(name, texts, labels, majority, minority, seed, cache)
        for name, texts, labels, majority, minority in datasets
        for seed in SEEDS
    )
    results = pd.DataFrame([row for split_rows in rows for row in split_rows])
    output = Path(__file__).parent
    results.to_csv(output / 'results.csv', index=False)
    summary = (
        results.groupby(['dataset', 'method'], sort=False)[['balanced_accuracy', 'minority_f1', 'synthetic']]
        .agg(['mean', 'std'])
        .round(3)
    )
    print(summary.to_string())


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
