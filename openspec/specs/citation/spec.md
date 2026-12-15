# citation Specification

## Purpose

Tell users how to cite the package, from the README and a machine-readable citation file.

## Requirements

### Requirement: Main citation in the README

The README's "Citing `imbalanced-learn-extra`" section SHALL open with the JORS software paper, G. Douzas and F. Bacao,
"imbalanced-learn-extra: A Python Package for Novel Oversampling Algorithms", Journal of Open Research Software,
14(1), 1, 2026, DOI 10.5334/jors.459, as a formatted reference and a BibTeX entry, and SHALL list the method papers
after it.

#### Scenario: Citing the package

- **WHEN** a user reads the "Citing" section of the README or the documentation home page
- **THEN** the first reference is the JORS paper, with its DOI and a BibTeX entry, followed by the method papers

### Requirement: Citation file

The repository SHALL have a valid `CITATION.cff` at its root, describing the software, with the JORS paper as
`preferred-citation`.

#### Scenario: Cite this repository

- **WHEN** `cffconvert --validate` runs on `CITATION.cff`
- **THEN** it passes, and the preferred citation has the DOI 10.5334/jors.459
