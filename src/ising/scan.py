"""Temperature scans: run the simulation across a range of temperatures and
locate the critical point from the peak of a fluctuation observable."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from .observables import Measurement, simulate

_OBSERVABLE_KEYS = {
    "specific_heat": lambda m: m.specific_heat,
    "susceptibility": lambda m: m.susceptibility,
}


def temperature_scan(
    size: int,
    temperatures: Iterable[float],
    rng: np.random.Generator,
    *,
    equilibration_sweeps: int = 1000,
    measurement_sweeps: int = 2000,
    start: str = "random",
) -> list[Measurement]:
    """Run the simulation at each temperature and return the measurements, in order."""
    return [
        simulate(
            size,
            float(temperature),
            rng,
            equilibration_sweeps=equilibration_sweeps,
            measurement_sweeps=measurement_sweeps,
            start=start,
        )
        for temperature in temperatures
    ]


def critical_temperature_estimate(
    measurements: Sequence[Measurement],
    observable: str = "specific_heat",
) -> float:
    """Estimate the critical temperature as the temperature where the given
    fluctuation observable peaks."""
    if not measurements:
        raise ValueError("measurements is empty")
    if observable not in _OBSERVABLE_KEYS:
        raise ValueError(f"observable must be one of {sorted(_OBSERVABLE_KEYS)}")
    key = _OBSERVABLE_KEYS[observable]
    return max(measurements, key=key).temperature
