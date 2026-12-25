# Roadmap

The simulation is built in small, verifiable phases. Each phase ends with passing
tests and a commit; feature phases are developed on their own branch and merged
through a pull request.

- [x] Phase 0 - Foundation: tooling (NumPy, pytest, ruff), project layout, model
      constants and CI.
- [x] Phase 1 - Lattice: spin lattice (ordered and random init), total energy and
      magnetization, with tests.
- [x] Phase 2 - Metropolis dynamics: single-spin updates and full sweeps with the
      Metropolis acceptance rule, with tests.
- [ ] Phase 3 - Observables: energy, magnetization, specific heat and
      susceptibility with equilibration and sampling.
- [ ] Phase 4 - Temperature sweep: run across a temperature range and locate the
      critical point.
- [ ] Phase 5 - Visualization: plots of the observables vs temperature and lattice
      snapshots / animation.
- [ ] Phase 6 - Performance: vectorized checkerboard updates with a benchmark.
- [ ] Phase 7 - Polish: CLI, reproducible runs, documentation and a README gallery.
