import math

from ising.constants import CRITICAL_TEMPERATURE, K_B, J


def test_reduced_unit_defaults() -> None:
    assert J == 1.0
    assert K_B == 1.0


def test_critical_temperature_matches_onsager() -> None:
    expected = 2.0 / math.log(1.0 + math.sqrt(2.0))
    assert math.isclose(CRITICAL_TEMPERATURE, expected)
    # Sanity: the well-known value is approximately 2.269.
    assert 2.26 < CRITICAL_TEMPERATURE < 2.28
