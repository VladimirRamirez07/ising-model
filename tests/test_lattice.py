import numpy as np

from ising.constants import J
from ising.lattice import Lattice, ordered, random


def test_ordered_is_ground_state() -> None:
    size = 4
    lat = ordered(size)
    # All spins up: M = N, and E = -2 J N (two bonds per site, periodic BCs).
    assert lat.magnetization() == size * size
    assert lat.energy() == -2.0 * J * size * size


def test_ordered_down_has_same_energy_opposite_magnetization() -> None:
    lat = ordered(4, value=-1)
    assert lat.magnetization() == -16
    assert lat.energy() == -2.0 * J * 16


def test_single_site_energy_formula() -> None:
    # A 2x2 block of all-up spins: E = -2 J N = -8.
    lat = ordered(2)
    assert lat.energy() == -8.0


def test_random_is_reproducible_and_valid() -> None:
    a = random(8, np.random.default_rng(123))
    b = random(8, np.random.default_rng(123))
    assert np.array_equal(a.spins, b.spins)
    assert a.size == 8
    assert a.count == 64
    assert set(np.unique(a.spins).tolist()) <= {-1, 1}


def test_invalid_lattices_raise() -> None:
    import pytest

    with pytest.raises(ValueError):
        Lattice(np.array([[1, 0], [1, 1]]))  # 0 is not a valid spin
    with pytest.raises(ValueError):
        Lattice(np.array([1, -1, 1, -1]))  # not 2D
    with pytest.raises(ValueError):
        Lattice(np.ones((2, 3), dtype=np.int8))  # not square
