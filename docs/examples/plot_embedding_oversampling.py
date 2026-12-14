"""# Oversampling in embedding space.

This example oversamples a small set of movie reviews in the embedding space of a frozen encoder. `EmbeddingOverSampler`
returns synthetic embeddings for a classifier head, and the experimental `InterpolationGenerator` decodes synthetic
embeddings to new reviews for `TextOverSampler`.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# Licence: MIT

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline

from imblearn_extra.classification.text.embedding import (
    EmbeddingOverSampler,
    InterpolationGenerator,
    InterpolationPromptDecoder,
)
from imblearn_extra.classification.text.generation import TextOverSampler

RANDOM_STATE = 0
POSITIVE = [
    'a great film with a moving story',
    'the acting is superb and the music is lovely',
    'a delightful and funny movie for the whole family',
    'beautiful photography and a clever plot',
    'one of the best films of the year',
    'the cast is brilliant and the script is sharp',
    'a warm and charming story that works',
    'an excellent movie with a strong ending',
    'the director delivers a fresh and exciting film',
    'smart dialogue and a wonderful lead performance',
    'a touching drama with great acting',
    'the plot is clever and the pacing is perfect',
]
NEGATIVE = [
    'a dull film with a weak story',
    'the acting is wooden and the script is poor',
    'a boring movie that drags on',
    'the plot makes no sense at all',
    'a predictable script and flat characters',
    'the jokes fall flat and the ending is silly',
]
TEXTS = POSITIVE + NEGATIVE
LABELS = np.array([1] * len(POSITIVE) + [0] * len(NEGATIVE))

# %%
# ## A frozen encoder
#
# A language model encoder would embed the reviews in practice. So that this page builds offline, the encoder is LSA,
# a TF-IDF vectorizer followed by a truncated SVD, fitted once on the reviews and then frozen.

encoder = make_pipeline(TfidfVectorizer(), TruncatedSVD(n_components=8, random_state=RANDOM_STATE)).fit(TEXTS)


def embedder(texts):
    """Return the embeddings of the texts."""
    return encoder.transform(list(texts))


# %%
# ## Embedding output
#
# `EmbeddingOverSampler` embeds the reviews and runs SMOTE on the embeddings. The synthetic embeddings of the negative
# class lie on the segments between negative reviews.

sampler = EmbeddingOverSampler(embedder, SMOTE(k_neighbors=3), random_state=RANDOM_STATE)
embeddings, labels = sampler.fit_resample(TEXTS, LABELS)
print(Counter(labels.tolist()))
synthetic = embeddings[len(TEXTS) :]
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(*embeddings[: len(POSITIVE), :2].T, c='tab:blue', label='positive')
ax.scatter(*embeddings[len(POSITIVE) : len(TEXTS), :2].T, c='tab:red', label='negative')
ax.scatter(*synthetic[:, :2].T, c='tab:red', marker='x', label='synthetic negative')
ax.set_xlabel('first component')
ax.set_ylabel('second component')
ax.legend()

# %%
# ## Decoding to text
#
# `InterpolationGenerator` finds the parents of each synthetic point and their weights, and its decoder writes a review
# blending the parents. `InterpolationPromptDecoder` asks an LLM for that review. The callable below stands in for the
# model: it reads the parents and their weights from the prompt and joins the start of the heavier parent to the end of
# the other. A decoded review is kept only when its embedding is no farther from its point than the farthest parent,
# and the default novelty filter of the sampler then drops near duplicates of real or accepted reviews.


def llm(prompt, n_samples):
    """Join the start of the heavier parent to the end of the lighter one."""
    parents = [line.split(') ', 1) for line in prompt.splitlines() if line.startswith('- (weight ')]
    weights = [float(weight.removeprefix('- (weight ')) for weight, _ in parents]
    order = np.argsort(weights)[::-1]
    heavy, light = (parents[index][1].split() for index in order[:2])
    cut = round(len(heavy) * weights[order[0]])
    return [' '.join(heavy[:cut] + light[cut:])]


generator = InterpolationGenerator(embedder, InterpolationPromptDecoder(llm), SMOTE(k_neighbors=3))
text_sampler = TextOverSampler(generator, embedder, random_state=RANDOM_STATE)
texts, labels = text_sampler.fit_resample(TEXTS, LABELS)
fitted = text_sampler.generators_[0]
print(f'{fitted.n_decoded_} decoded, {fitted.n_rejected_} dropped by the distance check')
for text in texts[len(TEXTS) :]:
    print(text)
