"""Metropolis Monte Carlo dynamics for the 2D Ising model.

A single update picks a random spin, computes the energy change of flipping it,
and accepts the flip with probability min(1, exp(-dE / (k_B T))). A sweep is one
such attempt per spin, which is the natural unit of simulation time.
"""

from __future__ import annotations

import math

import numpy as np

from .constants import K_B, J
from .lattice import Lattice


def delta_energy(lattice: Lattice, i: int, j: int) -> float:
    """Energy change from flipping the spin at (i, j), with periodic boundaries.

    Flipping s changes the energy by dE = 2 J s * (sum of the four neighbors).
    """
    s = lattice.spins
    size = lattice.size
    neighbor_sum = (
        int(s[(i - 1) % size, j])
        + int(s[(i + 1) % size, j])
        + int(s[i, (j - 1) % size])
        + int(s[i, (j + 1) % size])
    )
    return 2.0 * J * int(s[i, j]) * neighbor_sum


def metropolis_step(lattice: Lattice, temperature: float, rng: np.random.Generator) -> bool:
    """Attempt one single-spin update at a random site. Returns True if the spin
    was flipped."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    size = lattice.size
    i = int(rng.integers(size))
    j = int(rng.integers(size))
    dE = delta_energy(lattice, i, j)
    if dE <= 0 or rng.random() < math.exp(-dE / (K_B * temperature)):
        lattice.spins[i, j] = -lattice.spins[i, j]
        return True
    return False


def sweep(lattice: Lattice, temperature: float, rng: np.random.Generator) -> int:
    """Perform one sweep: one attempted update per spin. Returns the number of
    accepted flips."""
    flips = 0
    for _ in range(lattice.count):
        if metropolis_step(lattice, temperature, rng):
            flips += 1
    return flips
