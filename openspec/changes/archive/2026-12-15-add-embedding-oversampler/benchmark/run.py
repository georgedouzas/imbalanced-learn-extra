"""Benchmark oversampling in embedding space, with embedding output and with decoding to text.

Usage: python run.py <path to SMSSpamCollection> <cache directory>

Every oversampler balances the classes, 75 texts each. The frozen encoder is LSA, a TF-IDF vectorizer followed by a 100-dimensional truncated SVD, fitted on the training
texts. The LLM is Claude Haiku reached through the Claude Code CLI (`claude -p`). Every response is cached in the cache
directory, so a rerun makes no call.
"""

import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from joblib import Memory, Parallel, delayed
from sklearn.datasets import fetch_20newsgroups
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from imblearn_extra.classification.text.embedding import (
    EmbeddingOverSampler,
    InterpolationGenerator,
    InterpolationPromptDecoder,
)
from imblearn_extra.classification.text.generation import PromptGenerator, TextOverSampler

SEEDS = [0, 1, 2]
N_MAJORITY, N_MINORITY = 75, 15
N_TEST_MAJORITY, N_TEST_MINORITY = 1000, 100
N_COMPONENTS = 100
MAX_CALLS = 250
INSTRUCTION = '\n\nReturn exactly {n_samples} texts, one per line, with no numbering, no quotes, and no other words.'
EMBEDDING_METHODS = ['No oversampling', 'SMOTE on TF-IDF', 'SMOTE on LSA embeddings']
TEXT_METHODS = ['No oversampling, texts', 'PromptGenerator', 'InterpolationGenerator']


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
    """Return one text per line of the answer."""
    lines = [
        line.strip().lstrip('-*0123456789. ').strip()
        for line in claude_cached(prompt + INSTRUCTION.format(n_samples=n_samples)).splitlines()
    ]
    return [line for line in lines if line][:n_samples]


def whole_llm(prompt, n_samples):
    """Return the answer as one response."""
    answer = claude_cached(prompt).strip()
    return [answer] if answer else []


def load_sms(path):
    """Return the SMS Spam Collection texts and labels."""
    data = pd.read_csv(path, sep='\t', header=None, names=['label', 'text'], quoting=3)
    return data['text'].to_numpy(dtype=object), data['label'].to_numpy(dtype=object)


def load_newsgroups():
    """Return the texts of two newsgroups, labelled by topic."""
    data = fetch_20newsgroups(
        subset='all',
        categories=['rec.autos', 'sci.med'],
        remove=('headers', 'footers', 'quotes'),
    )
    texts = np.array([' '.join(text.split()[:120]) for text in data.data], dtype=object)
    labels = np.array(['car', 'medicine'], dtype=object)[data.target]
    keep = np.array([len(text.split()) >= 5 for text in texts])  # noqa: PLR2004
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


class LsaEmbedder:
    """Embed texts with TF-IDF followed by a truncated SVD, fitted on the training texts and then frozen."""

    def __init__(self, texts, seed):
        self.model = make_pipeline(
            TfidfVectorizer(sublinear_tf=True),
            TruncatedSVD(N_COMPONENTS, random_state=seed),
        ).fit(texts)

    def __call__(self, texts):
        """Return the embeddings."""
        return self.model.transform(list(texts))


def scores(y_test, y_pred, minority):
    """Return the balanced accuracy and the minority F1."""
    return balanced_accuracy_score(y_test, y_pred), f1_score(y_test, y_pred, pos_label=minority)


def embedding_run(method, X_train, y_train, X_test, y_test, minority, seed):
    """Score a logistic regression on embeddings or TF-IDF features after the named oversampling."""
    embedder = LsaEmbedder(X_train, seed)
    if method == 'SMOTE on TF-IDF':
        vectorizer = TfidfVectorizer(sublinear_tf=True).fit(X_train)
        features, labels = SMOTE(random_state=seed).fit_resample(vectorizer.transform(X_train), y_train)
        y_pred = LogisticRegression(max_iter=1000).fit(features, labels).predict(vectorizer.transform(X_test))
        return (*scores(y_test, y_pred, minority), 0, 0, len(labels) - len(y_train))
    if method == 'SMOTE on LSA embeddings':
        features, labels = EmbeddingOverSampler(embedder, SMOTE(), random_state=seed).fit_resample(X_train, y_train)
    else:
        features, labels = embedder(X_train), y_train
    y_pred = LogisticRegression(max_iter=1000).fit(features, labels).predict(embedder(X_test))
    return (*scores(y_test, y_pred, minority), 0, 0, len(labels) - len(y_train))


def text_run(method, X_train, y_train, X_test, y_test, minority, seed, memory):
    """Score a TF-IDF logistic regression after the named text oversampling."""
    texts, labels, n_calls, n_rejected, n_synthetic = X_train, y_train, 0, 0, 0
    if method != 'No oversampling, texts':
        embedder = LsaEmbedder(X_train, seed)
        if method == 'PromptGenerator':
            generator = PromptGenerator(llm, batch_size=20, memory=memory, max_calls=MAX_CALLS)
        else:
            decoder = InterpolationPromptDecoder(whole_llm, memory=memory, max_calls=MAX_CALLS)
            generator = InterpolationGenerator(embedder, decoder)
        sampler = TextOverSampler(generator, embedder, filters=[], random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            texts, labels = sampler.fit_resample(X_train, y_train)
        fitted = sampler.generators_[minority]
        n_calls = fitted.n_calls_ if method == 'PromptGenerator' else fitted.decoder.n_calls_
        n_rejected = getattr(fitted, 'n_rejected_', 0)
        n_synthetic = len(texts) - len(X_train)
    classifier = make_pipeline(TfidfVectorizer(sublinear_tf=True), LogisticRegression(max_iter=1000))
    y_pred = classifier.fit(list(texts), labels).predict(list(X_test))
    return (*scores(y_test, y_pred, minority), n_calls, n_rejected, n_synthetic)


def run(dataset, texts, labels, majority, minority, seed, method, memory):
    """Return the scores of one dataset, seed, and method."""
    X_train, y_train, X_test, y_test = split(texts, labels, majority, minority, seed)
    if method in EMBEDDING_METHODS:
        result = embedding_run(method, X_train, y_train, X_test, y_test, minority, seed)
    else:
        result = text_run(method, X_train, y_train, X_test, y_test, minority, seed, memory)
    balanced_accuracy, minority_f1, n_calls, n_rejected, n_synthetic = result
    return {
        'dataset': dataset,
        'seed': seed,
        'method': method,
        'balanced_accuracy': balanced_accuracy,
        'minority_f1': minority_f1,
        'n_calls': n_calls,
        'n_rejected': n_rejected,
        'synthetic': n_synthetic,
    }


claude_cached = claude

if __name__ == '__main__':
    sms_path, cache = sys.argv[1], sys.argv[2]
    claude_cached = Memory(cache, verbose=0).cache(claude)
    datasets = {
        'SMS Spam Collection': (*load_sms(sms_path), 'ham', 'spam'),
        '20 Newsgroups, autos vs medicine': (*load_newsgroups(), 'car', 'medicine'),
    }
    jobs = [(name, seed, method) for name in datasets for seed in SEEDS for method in EMBEDDING_METHODS + TEXT_METHODS]
    rows = Parallel(n_jobs=8, backend='threading')(
        delayed(run)(name, *datasets[name], seed, method, cache) for name, seed, method in jobs
    )
    frame = pd.DataFrame(rows)
    frame.to_csv(__file__.replace('run.py', 'results.csv'), index=False)
    summary = frame.groupby(['dataset', 'method'], sort=False)[['balanced_accuracy', 'minority_f1']].agg(['mean', 'std'])
    print(summary.round(3).to_string())  # noqa: T201
    print(frame.groupby(['dataset', 'method'], sort=False)[['synthetic', 'n_calls', 'n_rejected']].mean().to_string())  # noqa: T201
