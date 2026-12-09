# som-clustering Specification

## Purpose

Clustering with a self-organizing map and the adjacency of its units.

## Requirements

### Requirement: Adjacency matches the map geometry

`SOM` SHALL report two units as neighbors exactly when their Euclidean distance in MiniSom's coordinates of the grid is
one unit, for rectangular and hexagonal topologies and any grid shape.

#### Scenario: Non-square rectangular grid

- **WHEN** a `SOM` with a 3 by 6 rectangular grid is fitted
- **THEN** it reports the 27 adjacent pairs of that grid

#### Scenario: Hexagonal grid

- **WHEN** a `SOM` with a 3 by 6 hexagonal grid is fitted
- **THEN** it reports the 37 adjacent pairs of that grid and no other pair
