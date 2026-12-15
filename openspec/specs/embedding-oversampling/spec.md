# embedding-oversampling Specification

## Purpose

Oversample texts in the embedding space of a frozen encoder, and decode synthetic embeddings back to text through an LLM.

## Requirements

### Requirement: Oversampling in embedding space

`EmbeddingOverSampler` SHALL embed `X` with `embedder`, resample the embeddings with `oversampler`, and SHALL return
the original and synthetic embeddings with their labels.

#### Scenario: Embedding output

- **WHEN** `EmbeddingOverSampler(embedder=embed, oversampler=SMOTE()).fit_resample(texts, y)` runs
- **THEN** it returns a two-dimensional array of embeddings with the classes balanced

### Requirement: Decoding to text as a generator

`InterpolationGenerator` SHALL embed the real texts with its `embedder` in `fit`, and SHALL sample texts for
`TextOverSampler` by resampling those embeddings with `oversampler`, decoding each synthetic embedding of the class
with `decoder`, and keeping a decoded text only when the distance of its embedding to the target point is at
most `max_decode_distance`.

#### Scenario: Off-target decodings are dropped

- **WHEN** a decoded text embeds far from its target point
- **THEN** the text is not returned to the sampler and is counted in the generator's `n_rejected_`

#### Scenario: Used inside the text sampler

- **WHEN** `TextOverSampler(generator=InterpolationGenerator(oversampler=SMOTE(), decoder=decode), embedder=embed)`
  runs on imbalanced texts
- **THEN** it returns the original texts followed by decoded texts that passed the sampler's filters

### Requirement: Interpolation-prompting decoder

`InterpolationPromptDecoder` SHALL prompt a caller-supplied `llm` with the parent texts of a synthetic point and their
interpolation weights, and ask for one text combining them in those proportions.

#### Scenario: Parents are passed to the decoder

- **WHEN** the inner oversampler is SMOTE and a synthetic point lies 30 percent of the way from parent a to parent b
- **THEN** the prompt holds both parent texts and the weights 0.7 and 0.3
