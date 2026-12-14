## Decisions

- The default stays `restrict_to_data=True`: it removes values no real sample can have, and the held-out evidence is
  mixed rather than against it.
- The guide states the direction of each effect and the benchmark behind it, not a rule, and recommends tuning
  `restrict_to_data` alongside the other parameters.
- The benchmark is described in the guide, not shipped as an example, since it takes close to an hour.
