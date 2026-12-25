# ising-model

[![CI](https://github.com/VladimirRamirez07/ising-model/actions/workflows/ci.yml/badge.svg)](https://github.com/VladimirRamirez07/ising-model/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue.svg)

A 2D Ising model Monte Carlo simulation of magnetic phase transitions, written
from scratch in Python with NumPy. It reproduces the spontaneous ordering of a
lattice of spins below a critical temperature, and recovers that critical
temperature from the simulation.

Built incrementally with a clean software development lifecycle: every feature
landed as its own tested pull request with continuous integration, documented
phase by phase. It is the third in a series of computational-science projects
(after a ray tracer and a CHIP-8 emulator), moving into statistical physics.

## About the model

The Ising model represents a magnet as a grid of spins, each +1 or -1, that
prefer to align with their neighbors. At low temperature the spins order and the
material is magnetized; above a critical temperature thermal noise wins and the
magnetization vanishes. The 2D square lattice has an exact critical temperature,
T_c = 2 / ln(1 + sqrt(2)) ~= 2.269 (in units of J / k_B), which this simulation
reproduces with the Metropolis Monte Carlo method.

## Results

Observables versus temperature: the magnetization collapses at T_c, while the
specific heat and susceptibility peak there, the signature of a phase transition.

![Observables vs temperature](docs/images/observables.png)

Lattice snapshots: ordered domains at low temperature, fractal critical clusters
near T_c, and full disorder at high temperature.

![Lattice snapshots](docs/images/lattice-snapshots.png)

## Features

- Spin lattice with energy (periodic boundary conditions) and magnetization.
- Metropolis Monte Carlo dynamics (single-spin and a vectorized checkerboard
  sweep that is about 20-30x faster).
- Thermodynamic observables: energy, magnetization, specific heat and
  susceptibility, from equilibrated sampling.
- Temperature scans that locate the critical point from observable peaks.
- Matplotlib figures of the observables and lattice snapshots.
- A configurable, reproducible command-line interface.
- Unit-tested throughout, with continuous integration.

## Requirements

- Python 3.10 or newer

## Getting started

    pip install -e ".[dev]"

Run a temperature scan and save the figures (on Windows, use `py` in place of
`python`):

    python -m ising --snapshots

Options:

| Flag | Default | Description |
| --- | --- | --- |
| `--size` | `16` | lattice side length L |
| `--tmin` / `--tmax` | `1.5` / `3.5` | temperature range |
| `--steps` | `21` | number of temperatures |
| `--equilibration` | `500` | equilibration sweeps |
| `--measurement` | `800` | measurement sweeps |
| `--seed` | none | random seed for reproducible runs |
| `--output` | `results` | output directory for figures |
| `--snapshots` | off | also save lattice snapshots |

## Performance

The single-spin update is a Python loop; the checkerboard update applies the
Metropolis rule to a whole sublattice at once with NumPy, since each color's
neighbors are all the opposite color. Benchmark it:

    python -m ising.benchmark

On a 32x32 lattice this is roughly 20-30x faster than the single-spin sweep.

## Project structure

    src/ising/constants.py    model constants (including the exact T_c)
    src/ising/lattice.py      spin lattice, energy and magnetization
    src/ising/metropolis.py   single-spin and checkerboard Monte Carlo sweeps
    src/ising/observables.py  specific heat, susceptibility and a simulate() run
    src/ising/scan.py         temperature scans and critical-point estimation
    src/ising/plots.py        Matplotlib figures
    src/ising/benchmark.py    single-spin vs checkerboard timing
    src/ising/cli.py          command-line interface

## Testing and CI

    pytest           # run the test suite
    ruff check .     # lint
    ruff format .    # format

Every push and pull request runs linting, format checks and the test suite
through GitHub Actions.

## License

MIT. See `LICENSE`.
