import numpy as np

from ising.constants import K_B
from ising.observables import Measurement, simulate, specific_heat, susceptibility


def test_specific_heat_formula() -> None:
    energies = np.array([-8.0, -12.0])  # mean -10, variance 4
    c = specific_heat(energies, temperature=2.0, n_spins=16)
    assert np.isclose(c, 4.0 / (K_B * 2.0**2 * 16))


def test_susceptibility_formula() -> None:
    mags = np.array([4.0, 6.0])  # mean 5, variance 1
    chi = susceptibility(mags, temperature=2.0, n_spins=16)
    assert np.isclose(chi, 1.0 / (K_B * 2.0 * 16))


def test_constant_samples_give_zero_fluctuation_observables() -> None:
    constant = np.full(50, -32.0)
    assert specific_heat(constant, 2.0, 16) == 0.0
    assert susceptibility(np.full(50, 16.0), 2.0, 16) == 0.0


def test_simulate_low_temperature_is_ordered() -> None:
    rng = np.random.default_rng(3)
    m = simulate(8, 1.0, rng, equilibration_sweeps=300, measurement_sweeps=300)
    assert isinstance(m, Measurement)
    assert m.magnetization_per_spin > 0.8  # ordered
    assert -2.0 <= m.energy_per_spin <= 0.0  # physical range
    assert m.specific_heat >= 0.0
    assert m.susceptibility >= 0.0


def test_simulate_high_temperature_is_disordered() -> None:
    rng = np.random.default_rng(4)
    m = simulate(8, 5.0, rng, equilibration_sweeps=300, measurement_sweeps=300)
    assert m.magnetization_per_spin < 0.5  # disordered
    assert m.energy_per_spin > -1.5  # higher energy than the ordered phase


def test_invalid_start_raises() -> None:
    import pytest

    with pytest.raises(ValueError):
        simulate(4, 2.0, np.random.default_rng(0), start="sideways")
