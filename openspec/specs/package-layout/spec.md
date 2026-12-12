# package-layout Specification

## Purpose

TBD - created by archiving change restructure-by-data-type. Update Purpose after archive.

## Requirements

### Requirement: Import surface by data type

The package SHALL group its public names by data type and then by algorithm family, each family subpackage exposing
one flat surface. Every current name of `clover` SHALL be importable from `imblearn_extra.tabular.clover`, and every
current name of `gsmote` from `imblearn_extra.tabular.smote`.

#### Scenario: Family surfaces

- **WHEN** a user runs `from imblearn_extra.tabular.clover import KMeansSMOTE, SOM, DensityDistributor` and
  `from imblearn_extra.tabular.smote import GeometricSMOTE`
- **THEN** the imports succeed without a warning, and each class behaves as before the move

### Requirement: Flat shared modules

Modules shared by more than one data type, such as the type aliases, SHALL be private modules at the top level of the
package, and no `core` subpackage SHALL exist. A data-type subpackage SHALL NOT import another, and a family
subpackage SHALL import a sibling family only through its public surface and without a cycle.

#### Scenario: Imports stay inside the data type

- **WHEN** the imports of `imblearn_extra.tabular` are listed
- **THEN** none of them reaches another data-type subpackage, `clover` reaches `smote` only through
  `imblearn_extra.tabular.smote`, `smote` does not import `clover`, and the type aliases come from
  `imblearn_extra._types`

### Requirement: Old paths removed

The import paths of 0.3.0 under `imblearn_extra.clover` and `imblearn_extra.gsmote` SHALL no longer exist.

#### Scenario: Old path fails

- **WHEN** a user runs `from imblearn_extra.clover.over_sampling import KMeansSMOTE`
- **THEN** a `ModuleNotFoundError` is raised
