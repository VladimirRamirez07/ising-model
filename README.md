# ising-model

A 2D Ising model Monte Carlo simulation of magnetic phase transitions, written in
Python with NumPy. Built incrementally with a clean software development
lifecycle: tested increments, continuous integration and a documented roadmap.

This is the third in a series of computational-science projects (after a ray
tracer and a CHIP-8 emulator), moving into statistical physics: simulating how a
lattice of magnetic spins spontaneously orders below a critical temperature.

## About the model

The Ising model represents a magnet as a grid of spins, each pointing up or down,
that prefer to align with their neighbors. At low temperature the spins order and
the material is magnetized; above a critical temperature thermal noise wins and
the magnetization vanishes. The 2D square lattice has an exact critical
temperature, T_c = 2 / ln(1 + sqrt(2)) ~= 2.269 (in units of J / k_B), which this
simulation reproduces with a Metropolis Monte Carlo method.

## Status

Phase 0 - Foundation. Tooling (NumPy, pytest, ruff), project structure, the model
constants and CI are in place.

## Requirements

- Python 3.10 or newer

## Getting started

    pip install -e ".[dev]"
    python -m ising          # prints the model's critical temperature

Other tasks:

    pytest                   # run the test suite
    ruff check .             # lint
    ruff format .            # format

## Roadmap

See `docs/ROADMAP.md`.

## License

MIT. See `LICENSE`.
