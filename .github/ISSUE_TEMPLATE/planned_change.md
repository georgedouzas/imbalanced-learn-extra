---
name: Planned change
about: A planned change of the library, written as an OpenSpec change and kept here until it is worked on
title: ''
labels: enhancement
assignees: ''
---

<!--
Planned changes are OpenSpec changes kept as issues until they are worked on. A change written in
openspec/changes/<name>/ is posted with python openspec/scripts/change_issues.py post openspec/changes/<name> --title "<title>".
To write one here by hand, replace <name> below with a kebab-case change name, keep every file between its file and end
markers, and add spec deltas the same way, each in its own block such as specs/<capability>/spec.md. Then
python openspec/scripts/change_issues.py port <issue number> writes openspec/changes/<name>/ from the issue, its
metadata file included. Use a plain title that says what the change does.
-->

**OpenSpec change** `<name>` · **0 of 0 tasks done**

> To work on it, run `python openspec/scripts/change_issues.py port <this issue number>`, which writes `openspec/changes/<name>/`, then apply it, archive it, and close this issue. Long changes continue in the comments, in order.

<!-- file: proposal.md -->
## Why

## What Changes

## Capabilities

## Impact
<!-- end: proposal.md -->

<!-- file: tasks.md -->
## 1. Work

- [ ] 1.1
<!-- end: tasks.md -->

<details>
<summary>Design</summary>

<!-- file: design.md -->
## Context

## Decisions
<!-- end: design.md -->

</details>
