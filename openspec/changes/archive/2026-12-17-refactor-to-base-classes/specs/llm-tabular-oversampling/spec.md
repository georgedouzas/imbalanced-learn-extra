# Spec Delta

## ADDED Requirements

### Requirement: Warning on an unmet strategy

When the rounds or the call budget run out before the sampling strategy is met, `LLMTabularOverSampler` SHALL return the
rows it kept and SHALL warn with the number of rows reached and asked for per class.

#### Scenario: Rounds run out

- **WHEN** the LLM returns only malformed rows for a class that needs 10 rows and `max_rounds=2`
- **THEN** the original rows are returned, and a warning reports 0 of 10 rows for that class
