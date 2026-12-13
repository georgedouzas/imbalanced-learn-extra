## Context

0.4.0 groups the package by data type, then algorithm family. `add-regression-oversampling` adds regression only
through a meta-estimator that wraps any oversampler, so the existing samplers stay classification samplers and the
regression estimator spans every data type.

## Goals / Non-Goals

**Goals:**

- One axis per level: task, data type, algorithm family.

**Non-Goals:**

- The regression package itself, which `add-regression-oversampling` adds.
- Changing any sampler.

## Decisions

- **Task first.** It is the first choice a user makes, and it separates estimators whose targets differ. The data type
  stays the second level, since the samplers of one task still differ by the data they take.
- **Data-agnostic estimators in the task surface.** An estimator that works on any data type, such as
  `RegressionOverSampler`, is re-exported from the task's `__init__` instead of a data-type subpackage.
- **No import between tasks.** A regression estimator works with classification samplers through their interface,
  not by importing them, so the tasks stay independent.
- **No deprecation**, as for the restructure of 0.3.0, since the package is before 1.0.

## Risks / Trade-offs

- [Every user import breaks again] → The user guide's migration table maps each 0.4.0 path to the new one.
