## Context

The README's "Citing" section lists the method papers: SOMO, KMeans-SMOTE, G-SOMO, Geometric SMOTE, and two
applications. `docs/index.md` includes the README, so the documentation shows the same text. The repository has no
`CITATION.cff`.

## Goals / Non-Goals

**Goals:**

- One main reference for the package, the JORS software paper, wherever a user looks for how to cite it.

**Non-Goals:**

- Removing the method papers. Users of an algorithm should still cite its paper.
- Citations in the API reference or in docstrings.

## Decisions

- **The JORS paper first, the method papers after.** The software paper describes the package as a whole, so it is the
  citation for using the package. The method papers stay under it, for the algorithms a user applies.
- **BibTeX in the README.** The journal page gives no BibTeX export, and BibTeX is what most users paste. The entry uses
  the article fields: authors, title, journal, volume 14, number 1, article 1, year 2026, and the DOI.
- **`CITATION.cff` with `preferred-citation`.** It is the format GitHub reads for "Cite this repository". The file
  describes the software and points `preferred-citation` to the article, so the exported citation is the paper, not
  the repository.
- **No version-specific Zenodo DOI.** The paper lists the Zenodo DOI of version 0.2.9 only, which would go stale with
  every release.

## Risks / Trade-offs

- [The CFF file drifts from the README] → Both hold the same DOI, and the CFF file is validated with `cffconvert`.
