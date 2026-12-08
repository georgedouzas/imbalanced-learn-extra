## Context

MiniSom exposes the coordinates of its units, including the offset rows of the hexagonal topology.

## Decisions

- Neighbors are units whose coordinate distance is within a tolerance of 1, so the geometry has one source, MiniSom.
- Tests compare with a brute-force distance computation over several grid shapes.
