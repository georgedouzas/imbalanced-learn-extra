"""# LLM tabular oversampling.

This example shows the prompts the LLM tabular oversampler writes, how it validates the rows the LLM returns, and the
rows it adds to a mixed-type DataFrame. A fake LLM stands in for a real model, so the example runs offline.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# Licence: MIT

import csv
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from imblearn_extra.classification.generative.llm import LLMTabularOverSampler

RANDOM_STATE = 0
RNG = np.random.RandomState(RANDOM_STATE)

# %%
# ## Mixed-type data
#
# A churn table with an integer, a float, and a categorical column. The customers who churn are older, pay more, and
# are less often members.

n_majority, n_minority = 200, 12
X = pd.DataFrame(
    {
        'age': np.concatenate([RNG.randint(18, 50, n_majority), RNG.randint(45, 80, n_minority)]),
        'monthly_charge': np.round(
            np.concatenate([RNG.normal(40, 8, n_majority), RNG.normal(70, 8, n_minority)]),
            2,
        ),
        'member': pd.Categorical(
            np.concatenate(
                [RNG.choice(['yes', 'no'], n_majority, p=[0.7, 0.3]), RNG.choice(['yes', 'no'], n_minority)],
            ),
        ),
    },
)
y = pd.Series([0] * n_majority + [1] * n_minority, name='churn')
print(Counter(y.tolist()))

# %%
# ## A fake LLM
#
# A real model continues the sets of rows with new rows of every class. The fake one reads the rows of the prompt and
# writes a new row near each, with the same tokens, and also one row with an unknown token and one with an age out of
# range, to show the validation.


prompts = []


def llm(prompt, n_samples):
    """Record the prompt, and write a new row near each of its rows and two invalid rows."""
    prompts.append(prompt)
    lines = prompt.splitlines()
    header = lines[-1]
    rows = [row for row in csv.reader(lines) if row and ','.join(row) != header]
    new_rows = []
    for label, age, charge, member in rows:
        new_age = int(age) + RNG.randint(-3, 4)
        new_charge = float(charge) + RNG.normal(0, 3)
        new_rows.append(f'{label},{new_age},{new_charge:.2f},{member}')
    label, _, charge, member = rows[0]
    new_rows += [f'{label},40,{charge},ZZZ', f'{label},140,{charge},{member}']
    return ['\n'.join(new_rows)]


# %%
# ## The prompt
#
# Each prompt holds sets of rows, each set the header followed by three rows of each class, grouped by class, and ends
# with the header alone. Categories and classes are written as tokens of three letters and digits.

sampler = LLMTabularOverSampler(llm, n_sets=2, n_examples_per_class=3, random_state=RANDOM_STATE)
X_resampled, y_resampled = sampler.fit_resample(X, y)
print(prompts[0])
print(sampler.tokens_[0], sampler.tokens_[3])

# %%
# ## Validation
#
# Rows with an unknown token or a value out of range are dropped, and so are rows of the majority class, which needs
# none. Each round records its dropped lines with the reason.

reasons = Counter(reason for entry in sampler.history_ for _, reason in entry['dropped'])
print(pd.Series(reasons).to_string())
print(f'{len(sampler.history_)} rounds, {sampler.n_calls_} LLM calls')

# %%
# ## The resampled data
#
# The output is a DataFrame with the dtypes of the input, the original rows first.

print(X_resampled.dtypes.to_string())
print(Counter(y_resampled.tolist()))
generated = X_resampled.iloc[len(X) :]
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(X['age'][y == 0], X['monthly_charge'][y == 0], s=8, c='lightgray', label='majority')
ax.scatter(generated['age'], generated['monthly_charge'], s=10, c='tab:orange', alpha=0.5, label='generated minority')
ax.scatter(X['age'][y == 1], X['monthly_charge'][y == 1], s=20, c='tab:blue', label='minority')
ax.set_xlabel('age')
ax.set_ylabel('monthly charge')
ax.legend(loc='upper left')
