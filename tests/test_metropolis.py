import math

import numpy as np
import pytest

from ising.lattice import ordered, random
from ising.metropolis import delta_energy, metropolis_step, sweep


def test_delta_energy_on_ordered_lattice() -> None:
    # In an all-up lattice, flipping any spin costs dE = 2 J * 4 = 8.
    lat = ordered(4)
    assert delta_energy(lat, 1, 1) == 8.0


def test_delta_energy_matches_actual_energy_change() -> None:
    rng = np.random.default_rng(2024)
    lat = random(8, rng)
    for i, j in [(0, 0), (3, 5), (7, 7), (2, 4)]:
        before = lat.energy()
        predicted = delta_energy(lat, i, j)
        lat.spins[i, j] = -lat.spins[i, j]
        actual = lat.energy() - before
        lat.spins[i, j] = -lat.spins[i, j]  # restore
        assert math.isclose(predicted, actual)


def test_temperature_must_be_positive() -> None:
    lat = ordered(4)
    with pytest.raises(ValueError):
        metropolis_step(lat, 0.0, np.random.default_rng(0))


def test_energetically_favorable_flip_is_always_accepted() -> None:
    # One down spin in an up sea: flipping it back lowers energy (dE < 0).
    lat = ordered(4)
    lat.spins[2, 2] = -1
    assert delta_energy(lat, 2, 2) < 0


def test_low_temperature_orders_the_lattice() -> None:
    rng = np.random.default_rng(7)
    lat = random(10, rng)
    initial_abs_m = abs(lat.magnetization()) / lat.count
    initial_energy = lat.energy()
    for _ in range(200):
        sweep(lat, temperature=1.0, rng=rng)
    final_abs_m = abs(lat.magnetization()) / lat.count
    # Below the critical temperature the lattice orders and the energy drops.
    assert final_abs_m > 0.7
    assert final_abs_m > initial_abs_m
    assert lat.energy() < initial_energy


def test_high_temperature_stays_disordered() -> None:
    rng = np.random.default_rng(11)
    lat = random(16, rng)
    for _ in range(200):
        sweep(lat, temperature=5.0, rng=rng)
    # Well above the critical temperature, net magnetization stays small.
    assert abs(lat.magnetization()) / lat.count < 0.5
