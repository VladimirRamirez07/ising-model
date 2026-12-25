"""The spin lattice: a square 2D grid of +1/-1 spins, with the observables that
describe its state (total energy under periodic boundary conditions, and total
magnetization)."""

from __future__ import annotations

import numpy as np

from .constants import J


class Lattice:
    """A square lattice of Ising spins, each +1 or -1."""

    def __init__(self, spins: np.ndarray) -> None:
        spins = np.asarray(spins, dtype=np.int8)
        if spins.ndim != 2 or spins.shape[0] != spins.shape[1]:
            raise ValueError(f"spins must be a square 2D array, got shape {spins.shape}")
        if not np.all(np.abs(spins) == 1):
            raise ValueError("every spin must be +1 or -1")
        self.spins = spins

    @property
    def size(self) -> int:
        """The side length L of the L x L lattice."""
        return self.spins.shape[0]

    @property
    def count(self) -> int:
        """The total number of spins, L * L."""
        return self.spins.size

    def energy(self) -> float:
        """Total energy E = -J * sum over nearest-neighbor pairs of s_i * s_j,
        with periodic boundary conditions. Each bond is counted once."""
        s = self.spins.astype(np.int64)
        right = np.roll(s, -1, axis=1)
        down = np.roll(s, -1, axis=0)
        return float(-J * np.sum(s * (right + down)))

    def magnetization(self) -> int:
        """Total magnetization M = sum of all spins."""
        return int(self.spins.sum())


def ordered(size: int, value: int = 1) -> Lattice:
    """A fully aligned lattice (all spins equal to value, default +1)."""
    if value not in (-1, 1):
        raise ValueError("value must be +1 or -1")
    return Lattice(np.full((size, size), value, dtype=np.int8))


def random(size: int, rng: np.random.Generator) -> Lattice:
    """A lattice with each spin independently +1 or -1 with equal probability."""
    spins = rng.choice(np.array([-1, 1], dtype=np.int8), size=(size, size))
    return Lattice(spins)
