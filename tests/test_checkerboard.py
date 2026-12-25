import numpy as np
import pytest

from ising.lattice import random
from ising.metropolis import checkerboard_sweep


def test_checkerboard_preserves_valid_spins() -> None:
    rng = np.random.default_rng(0)
    lat = random(16, rng)
    checkerboard_sweep(lat, 2.3, rng)
    assert lat.spins.shape == (16, 16)
    assert set(np.unique(lat.spins).tolist()) <= {-1, 1}


def test_checkerboard_temperature_guard() -> None:
    lat = random(8, np.random.default_rng(0))
    with pytest.raises(ValueError):
        checkerboard_sweep(lat, 0.0, np.random.default_rng(0))


def test_checkerboard_changes_the_lattice() -> None:
    rng = np.random.default_rng(1)
    lat = random(16, rng)
    before = lat.spins.copy()
    for _ in range(5):
        checkerboard_sweep(lat, 2.5, rng)
    assert not np.array_equal(before, lat.spins)


def test_checkerboard_orders_at_low_temperature() -> None:
    rng = np.random.default_rng(3)
    lat = random(16, rng)
    for _ in range(200):
        checkerboard_sweep(lat, 1.0, rng)
    assert abs(lat.magnetization()) / lat.count > 0.8


def test_checkerboard_stays_disordered_at_high_temperature() -> None:
    rng = np.random.default_rng(5)
    lat = random(16, rng)
    for _ in range(200):
        checkerboard_sweep(lat, 5.0, rng)
    assert abs(lat.magnetization()) / lat.count < 0.5
