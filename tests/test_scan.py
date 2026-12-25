import numpy as np
import pytest

from ising.observables import Measurement
from ising.scan import critical_temperature_estimate, temperature_scan


def _measurement(temperature: float, specific_heat: float, susceptibility: float) -> Measurement:
    return Measurement(
        temperature=temperature,
        size=8,
        energy_per_spin=0.0,
        magnetization_per_spin=0.0,
        specific_heat=specific_heat,
        susceptibility=susceptibility,
    )


def test_estimate_picks_specific_heat_peak() -> None:
    ms = [
        _measurement(1.5, 0.2, 0.1),
        _measurement(2.3, 1.0, 0.3),  # specific-heat peak
        _measurement(3.0, 0.4, 0.9),  # susceptibility peak
    ]
    assert critical_temperature_estimate(ms, "specific_heat") == 2.3
    assert critical_temperature_estimate(ms, "susceptibility") == 3.0


def test_estimate_validates_input() -> None:
    with pytest.raises(ValueError):
        critical_temperature_estimate([])
    with pytest.raises(ValueError):
        critical_temperature_estimate([_measurement(2.0, 1.0, 1.0)], observable="energy")


def test_temperature_scan_runs_each_temperature() -> None:
    rng = np.random.default_rng(1)
    temps = [1.5, 2.5, 3.5]
    results = temperature_scan(6, temps, rng, equilibration_sweeps=20, measurement_sweeps=20)
    assert [m.temperature for m in results] == temps
    assert all(m.size == 6 for m in results)


def test_scan_locates_transition_near_onsager() -> None:
    rng = np.random.default_rng(42)
    temps = np.linspace(1.6, 3.4, 10)
    results = temperature_scan(8, temps, rng, equilibration_sweeps=300, measurement_sweeps=300)
    tc = critical_temperature_estimate(results, "susceptibility")
    # Finite size and short runs broaden and shift the peak, so allow a window
    # around the exact value T_c ~= 2.269.
    assert 1.9 < tc < 2.9
