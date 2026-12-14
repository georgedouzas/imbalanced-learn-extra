## Context

The paper computes the training dynamics with checkpoints of an XGBoost model on the real data and applies them to
LLM-generated rows. The library needs the same filter for any wrapped sampler, including `GeometricSMOTE`,
`ClusterOverSampler`, and the samplers of imbalanced-learn.

## Goals / Non-Goals

**Goals:**

- One meta-sampler that works with any oversampler following the imbalanced-learn contract.
- Checkpoints obtained without retraining, from staged predictions.

**Non-Goals:**

- Cleaning the original data. Undersampling cleaners such as `EditedNearestNeighbours` already do that.

## Decisions

- Checkpoints come from `staged_predict_proba` when the estimator has it, and otherwise from `partial_fit` epochs. An
  estimator with neither raises a named error that says which methods are needed.
- The candidates are told apart from the originals by their position, since imbalanced-learn oversamplers append the
  synthetic samples after the original ones. A test pins this behavior for every supported sampler.
- Default thresholds follow the paper's code, which keeps the easy samples: a confidence of at least 0.8 and an
  aleatoric uncertainty of at most 0.2.
- An estimator without staged predictions is trained for ten epochs of `partial_fit`, with a copy after each epoch as
  a checkpoint.
- The `random_state` of the wrapped oversampler is set from the sampler's in every round, since a fixed seed would
  draw the same candidates in every round.
- The candidates are kept as `candidates_` with their scores, so the kept and the discarded samples can be plotted.
- A sampler that does not append, such as one that also removes samples, is rejected with a named error.

## Risks / Trade-offs

- Strict thresholds discard the borderline samples that Borderline-SMOTE exists to create. The thresholds are
  parameters and the documentation shows this trade-off.
- Filtering multiplies the cost by the number of rounds. `max_rounds` bounds it.
