from ising.lattice import ordered
from ising.observables import Measurement
from ising.plots import plot_lattices, plot_observables


def _measurements() -> list[Measurement]:
    return [
        Measurement(
            t,
            8,
            energy_per_spin=-1.5,
            magnetization_per_spin=0.9,
            specific_heat=0.3,
            susceptibility=0.2,
        )
        for t in (1.5, 2.0, 2.5, 3.0)
    ]


def test_plot_observables_writes_a_file(tmp_path) -> None:
    out = tmp_path / "observables.png"
    plot_observables(_measurements(), out)
    assert out.exists() and out.stat().st_size > 0


def test_plot_lattices_writes_a_file(tmp_path) -> None:
    out = tmp_path / "lattices.png"
    plot_lattices([("ordered", ordered(8)), ("down", ordered(8, value=-1))], out)
    assert out.exists() and out.stat().st_size > 0
