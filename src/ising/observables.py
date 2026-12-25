"""Thermodynamic observables measured from a Monte Carlo run.

After letting the lattice equilibrate, energy and magnetization are sampled once
per sweep. Their averages give the energy and magnetization per spin, and their
fluctuations give the specific heat and the magnetic susceptibility, which peak
near the critical temperature.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .constants import K_B
from .lattice import ordered, random
from .metropolis import checkerboard_sweep


def specific_heat(energies: np.ndarray, temperature: float, n_spins: int) -> float:
    """Specific heat per spin, C = Var(E) / (k_B T^2 N)."""
    variance = float(np.var(energies))
    return variance / (K_B * temperature**2 * n_spins)


def susceptibility(magnetizations: np.ndarray, temperature: float, n_spins: int) -> float:
    """Magnetic susceptibility per spin, chi = Var(M) / (k_B T N)."""
    variance = float(np.var(magnetizations))
    return variance / (K_B * temperature * n_spins)


@dataclass(frozen=True)
class Measurement:
    """The observables measured at a single temperature."""

    temperature: float
    size: int
    energy_per_spin: float
    magnetization_per_spin: float
    specific_heat: float
    susceptibility: float


def simulate(
    size: int,
    temperature: float,
    rng: np.random.Generator,
    *,
    equilibration_sweeps: int = 1000,
    measurement_sweeps: int = 2000,
    start: str = "random",
    sweeper: Callable[[object, float, np.random.Generator], object] = checkerboard_sweep,
) -> Measurement:
    """Run the Metropolis simulation at one temperature and return its observables.

    The lattice is equilibrated for `equilibration_sweeps`, then energy and the
    absolute magnetization are sampled once per sweep for `measurement_sweeps`.
    """
    if start == "random":
        lattice = random(size, rng)
    elif start == "ordered":
        lattice = ordered(size)
    else:
        raise ValueError("start must be 'random' or 'ordered'")

    for _ in range(equilibration_sweeps):
        sweeper(lattice, temperature, rng)

    energies = np.empty(measurement_sweeps)
    magnetizations = np.empty(measurement_sweeps)
    for step in range(measurement_sweeps):
        sweeper(lattice, temperature, rng)
        energies[step] = lattice.energy()
        magnetizations[step] = abs(lattice.magnetization())

    n = lattice.count
    return Measurement(
        temperature=temperature,
        size=size,
        energy_per_spin=float(energies.mean()) / n,
        magnetization_per_spin=float(magnetizations.mean()) / n,
        specific_heat=specific_heat(energies, temperature, n),
        susceptibility=susceptibility(magnetizations, temperature, n),
    )
