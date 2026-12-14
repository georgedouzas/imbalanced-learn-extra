## Context

The shared runtime in the top-level `utils.py`, added by `add-text-oversampling`, holds the LLM protocol, the budget,
and the `memory` caching. `add-prompt-optimization` adds the prompt optimizer interface and
`TextualGradientOptimizer` in the top-level `_prompt_optimization.py`.

EPIC (arXiv 2404.12404v4) builds each prompt from sets of rows. A set is the CSV header, with the class as the first
column, followed by `n` rows of every class, grouped by class. The prompt holds several sets, no row twice, and ends
with the header alone as a trigger. There is no instruction text: the model continues the pattern. Rows of every
class are generated together, which the paper found to capture the features of each class better than asking for one
class. The values of each categorical variable, the class included, are mapped to distinct random three-character
strings of uppercase letters and digits, and column names are kept. Generated rows with a categorical value not in
the data are discarded.

## Goals / Non-Goals

**Goals:**

- A faithful EPIC implementation behind the imbalanced-learn contract, for mixed-type data.

**Non-Goals:**

- Fine-tuned generators such as GReaT or LITO.
- Missing values. Input with missing values is rejected, and generated rows with an empty value are dropped.

## Decisions

- Input is a DataFrame or an array. Column names come from the DataFrame, or are `x0`, `x1`, and so on. A column is
  categorical when its dtype is categorical, object, string, or boolean, or, for arrays, when a value is not a
  number. Otherwise it is numeric, and integer when all its values are integral.
- Numeric values are written with the fewest decimals, at most six, that write every observed value of the column
  exactly, so the model sees the format of the data.
- The prompt template has the single field `{examples}`, and defaults to `{examples}`, which is EPIC's prompt.
  A caller may add a description of the data around it, and a prompt optimizer may rewrite the text around it.
- A round is one LLM call. Generated rows of a class still short of its target are kept up to the target. The rest
  are dropped with a reason. The rounds stop when the targets are met, after `max_rounds`, or when the call budget is
  spent, with a warning when a target is not met.
- Rows that fail validation are dropped, not repaired, since repair would invent values the model did not write.
  An integer column accepts only integral values, so `64.0` is kept and `64.5` dropped.
- Numeric values must lie within the observed range widened on each side by `range_tolerance` times the range.
- With a `prompt_optimizer` and a `validation_size`, a share of the real rows of each oversampled class is held out
  and never shown to the model. After each round, a class-balanced `HistGradientBoostingClassifier` is trained on the
  other real rows and the rows kept so far, and its recall on the held-out rows of the oversampled classes scores the
  prompt that wrote the round. The feedback, as `format_feedback` takes it, holds the misclassified held-out rows and
  the dropped rows with their reasons. The best-scoring prompt is kept, as in `PromptGenerator`.
- `TextualGradientOptimizer` asks to keep the placeholders it finds in the prompt, rather than a fixed list, so the
  same optimizer rewrites text and tabular templates.
- The optional curation of `add-curated-oversampler` can wrap this sampler, so no extra filter is built in.

## Measured Results

The benchmark in `benchmark/results.md`, with Claude Haiku and 20 minority rows, found EPIC best by balanced accuracy on
Income, 0.726 against 0.680 for random oversampling and 0.657 for SMOTENC, and level with random oversampling on Sick,
0.873 against 0.883. Its minority F1 was the lowest of the oversamplers on both, since its rows raise recall at a cost
in precision. Each run took 19 calls for 280 rows.

## Risks / Trade-offs

- Rows are sent to the caller's model provider. The user guide states this privacy cost once.
- The context window bounds the number of examples, through `n_sets` and `n_examples_per_class`.
- Only about one generated row in each class count serves a binary problem's minority, since every class is
  generated. This is EPIC's trade of calls for quality.
