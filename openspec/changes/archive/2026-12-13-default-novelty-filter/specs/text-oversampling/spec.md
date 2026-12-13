## MODIFIED Requirements

### Requirement: Filtering of generated texts

With the default filters, the sampler SHALL accept a candidate only when its maximum cosine similarity to the real
texts and to the accepted texts is below the duplicate threshold. With `FidelityFilter` among the filters, it SHALL
accept a candidate only when the proxy classifier assigns it the target class with probability at least the fidelity
threshold, and with `SupportFilter`, only when its distance to the real texts of the class is within the support
quantile of their within-class distances. An empty `filters` list SHALL accept every candidate.

#### Scenario: Copies of real texts are rejected

- **WHEN** the generator returns a real text verbatim
- **THEN** the text is rejected by the novelty filter and recorded in `history_` with that reason

#### Scenario: Off-label texts are rejected

- **WHEN** the filters include `FidelityFilter` and the generator returns a text the proxy classifier assigns to
  another class
- **THEN** the text is rejected by the fidelity filter

#### Scenario: Off-label texts are kept by default

- **WHEN** the filters are left to their default and the generator returns a new text the proxy classifier would
  assign to another class
- **THEN** the text is accepted
