"""# Text oversampling.

This example oversamples the minority class of a small set of movie reviews with `TextOverSampler`. The texts are
written by `PromptGenerator`, which prompts an LLM with real reviews of the class, and a candidate is kept only when the
novelty filter finds it is not a near duplicate of a review.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# Licence: MIT

from collections import Counter

import numpy as np
import pandas as pd
from imblearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from imblearn_extra.classification.generative.llm import TextualGradientOptimizer
from imblearn_extra.classification.generative.text import PromptGenerator, TextOverSampler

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
LABELS = [1] * len(POSITIVE) + [0] * len(NEGATIVE)


# %%
# ## The LLM and the embedder
#
# The sampler reaches an LLM only through a callable that takes a prompt and a number of samples and returns a list of
# strings. So that this page builds without network access, the callable below stands in for a model: it reads the
# example reviews from the prompt and recombines their parts. With a real provider, the callable wraps its client,
# for example:
#
# ```python
# from anthropic import Anthropic
#
# client = Anthropic()
#
# def llm(prompt, n_samples):
#     message = client.messages.create(
#         model='claude-haiku-5-5',
#         max_tokens=1024,
#         messages=[{'role': 'user', 'content': f'{prompt}\n\nReturn one text per line, nothing else.'}],
#     )
#     return [line.strip('- ').strip() for line in message.content[0].text.splitlines() if line.strip()][:n_samples]
# ```
#
# The embedder is a callable that returns one row per text. Here it is a TF-IDF vectorizer fitted on the real reviews.


def llm(prompt, n_samples):
    """Write reviews by joining the start of one example to the end of another, at random cut points."""
    examples = [line.removeprefix('- ').split() for line in prompt.splitlines() if line.startswith('- ')]
    rng = np.random.default_rng(sum(map(ord, prompt)))
    reviews = []
    for _ in range(n_samples):
        first, second = (examples[index] for index in rng.choice(len(examples), size=2))
        reviews.append(' '.join(first[: rng.integers(1, len(first))] + second[rng.integers(1, len(second)) :]))
    return reviews


vectorizer = TfidfVectorizer().fit(TEXTS)


def embedder(texts):
    """Embed the reviews with TF-IDF."""
    return vectorizer.transform(texts).toarray()


# %%
# ## Oversampling
#
# The sampler fits the generator on the real reviews and asks it, round after round, for the reviews each class still
# misses, until the classes are balanced.

sampler = TextOverSampler(PromptGenerator(llm), embedder, random_state=RANDOM_STATE)
texts_resampled, labels_resampled = sampler.fit_resample(TEXTS, LABELS)
print(sorted(Counter(labels_resampled).items()))

# %%
# The synthetic reviews follow the real ones.

print('\n'.join(texts_resampled[len(TEXTS) :]))

# %%
# ## What the filters rejected
#
# Every candidate is recorded in `history_`, with the filter that rejected it. The default novelty filter rejects
# near duplicates of the real reviews and of the reviews already accepted.

history = pd.DataFrame(sampler.history_)
print(history.groupby(['round', 'accepted', 'reason'], dropna=False).size().to_string())

# %%
# ## Prompt optimization
#
# With `validation_size`, the sampler holds out real reviews of each class from the generator and, after each round,
# sends the generator a feedback with the recall of the class on them by a proxy classifier. `PromptGenerator` passes
# it to its `prompt_optimizer`, which rewrites the best prompt so far. `TextualGradientOptimizer` asks its own `llm`
# for a critique of the prompt and then for the rewritten prompt. The critic below stands in for that model, and
# returns each response whole. With two held-out reviews and a TF-IDF proxy, the scores here show only the mechanics,
# the prompts tried and the score of each; on real data the recall separates the prompts.


def critic(prompt, n_samples):
    """Critique the prompt, or rewrite it to ask for short reviews."""
    if 'Do not write the new prompt' in prompt:
        return ['The held-out reviews are short and plain, so ask for short reviews.']
    return ['Write {n_samples} short reviews of the class {label}, in the style of these:\n{examples}']


generator = PromptGenerator(
    llm,
    batch_size=2,
    prompt_optimizer=TextualGradientOptimizer(critic),
    n_iterations=2,
)
sampler = TextOverSampler(generator, embedder, validation_size=0.3, random_state=RANDOM_STATE)
texts_resampled, labels_resampled = sampler.fit_resample(TEXTS, LABELS)
fitted = sampler.generators_[0]
history = pd.DataFrame(fitted.history_)
history['prompt'] = history['prompt'].str.split('\n').str[0]
print(history.to_string())
print(f'\nChosen prompt:\n{fitted.prompt_}')

# %%
# ## Use in a pipeline
#
# `TextOverSampler` takes raw texts, so it comes before the vectorizer of an imbalanced-learn pipeline. The scores
# compare it with no oversampling. On a data set this small they only show the mechanics; the user guide discusses
# when generated texts help.

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
pipelines = {
    'No oversampling': make_pipeline(TfidfVectorizer(), LogisticRegression()),
    'Text oversampling': make_pipeline(
        TextOverSampler(PromptGenerator(llm), embedder, random_state=RANDOM_STATE),
        TfidfVectorizer(),
        LogisticRegression(),
    ),
}
scores = {
    name: cross_val_score(pipeline, TEXTS, LABELS, cv=cv, scoring='balanced_accuracy').mean()
    for name, pipeline in pipelines.items()
}
print(pd.Series(scores, name='Balanced accuracy').to_string())
