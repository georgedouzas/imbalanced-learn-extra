## Why

The package now has its own peer-reviewed software paper: G. Douzas and F. Bacao, "imbalanced-learn-extra: A Python
Package for Novel Oversampling Algorithms", Journal of Open Research Software, 14(1), 1, 2026,
<https://doi.org/10.5334/jors.459>. The README's "Citing" section lists only the papers of the methods, so users who
cite the package have no single reference to use, and GitHub shows no "Cite this repository" entry.

## What Changes

- Make the JORS paper the main citation: the README's "Citing `imbalanced-learn-extra`" section opens with it, as a
  formatted reference and a BibTeX entry, before the method papers, which stay as citations for the algorithms used.
- Add a `CITATION.cff` at the repository root with the software metadata and the JORS paper as `preferred-citation`, so
  GitHub's "Cite this repository" and reference managers export it.
- The documentation home page includes the README, so it shows the same section.

## Capabilities

### New Capabilities

- `citation`: how the package is cited, in the README and in the citation file.

### Modified Capabilities

## Impact

- `README.md` and a new `CITATION.cff`. No code changes.
