"""Benchmark the single-spin sweep against the vectorized checkerboard sweep."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from .lattice import random
from .metropolis import checkerboard_sweep, sweep


def _time_sweeps(
    sweeper: Callable[[object, float, np.random.Generator], object],
    size: int,
    temperature: float,
    n_sweeps: int,
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    lattice = random(size, rng)
    start = time.perf_counter()
    for _ in range(n_sweeps):
        sweeper(lattice, temperature, rng)
    return time.perf_counter() - start


def main() -> None:
    size = 32
    temperature = 2.3
    n_sweeps = 50
    naive = _time_sweeps(sweep, size, temperature, n_sweeps, seed=0)
    vector = _time_sweeps(checkerboard_sweep, size, temperature, n_sweeps, seed=0)
    print(f"Lattice {size}x{size}, {n_sweeps} sweeps:")
    print(f"  single-spin : {naive:.3f} s")
    print(f"  checkerboard: {vector:.3f} s")
    if vector > 0:
        print(f"  speedup     : {naive / vector:.1f}x")


if __name__ == "__main__":
    main()
