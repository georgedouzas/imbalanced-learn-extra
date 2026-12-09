## Why

`SOM` reports which clusters are adjacent, and `SOMO` and `GeometricSOMO` generate inter-cluster samples only between
adjacent clusters. The adjacency is wrong on every grid that is not a square rectangular one. Compared with MiniSom's
own Euclidean coordinates of the units:

| Topology | Grid | True pairs | Reported | Missing | Spurious |
|---|---|---|---|---|---|
| rectangular | 4x4 | 24 | 24 | 0 | 0 |
| rectangular | 3x6 | 27 | 15 | 12 | 0 |
| hexagonal | 4x4 | 33 | 33 | 9 | 9 |
| hexagonal | 3x6 | 37 | 21 | 22 | 6 |

The winner coordinates are passed as column and row but bounds-checked as row and column, and the hexagonal offsets
do not match MiniSom's layout (`clover/clusterer/_som.py:30-63` and `:143-152`).

## What Changes

- Derive the neighbors of each unit from `MiniSom.get_euclidean_coordinates()`, as the units at unit distance, instead
  of hand-written offsets.

## Capabilities

### New Capabilities

- `som-clustering`: clustering with a self-organizing map and the adjacency of its units.

### Modified Capabilities

## Impact

- `src/imblearn_extra/clover/clusterer/_som.py`. Inter-cluster samples of `SOMO` and `GeometricSOMO` change on
  non-square and hexagonal grids. The changelog records it.
