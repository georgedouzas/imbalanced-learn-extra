## ADDED Requirements

### Requirement: Oversampling in embedding space

`EmbeddingOverSampler` SHALL embed `X` with `embedder`, resample the embeddings with `oversampler`, and with
`output='embedding'` SHALL return the original and synthetic embeddings with their labels.

#### Scenario: Embedding output

- **WHEN** `EmbeddingOverSampler(embedder=embed, oversampler=SMOTE(), output='embedding').fit_resample(texts, y)` runs
- **THEN** it returns a two-dimensional array of embeddings with the classes balanced

### Requirement: Decoding to text

With `output='text'` the sampler SHALL decode every synthetic embedding with `decoder` and SHALL keep a decoded text
only when the distance of its embedding to the target point is at most `max_decode_distance`, and SHALL return the
original texts followed by the kept decoded texts.

#### Scenario: Off-target decodings are dropped

- **WHEN** a decoded text embeds far from its target point
- **THEN** the text is dropped and counted in `n_rejected_`

### Requirement: Interpolation-prompting decoder

The library SHALL provide a decoder that prompts a caller-supplied generator with the parent texts of a synthetic point
and their interpolation weights, and asks for one text combining them in those proportions.

#### Scenario: Parents are passed to the decoder

- **WHEN** the inner oversampler is SMOTE and a synthetic point lies 30 percent of the way from parent a to parent b
- **THEN** the prompt holds both parent texts and the weights 0.7 and 0.3
