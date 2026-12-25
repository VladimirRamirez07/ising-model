"""Plotting helpers (Matplotlib) for the simulation results: the observables as a
function of temperature, and snapshots of the spin lattice. A non-interactive
backend is used so figures can be rendered headlessly and saved to files."""

from __future__ import annotations

import os
from collections.abc import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from .constants import CRITICAL_TEMPERATURE  # noqa: E402
from .lattice import Lattice  # noqa: E402
from .observables import Measurement  # noqa: E402

StrPath = str | os.PathLike[str]


def plot_observables(
    measurements: Sequence[Measurement],
    path: StrPath,
    *,
    critical_temperature: float = CRITICAL_TEMPERATURE,
) -> None:
    """Save a 2x2 figure of magnetization, energy, specific heat and
    susceptibility versus temperature, with the critical temperature marked."""
    temperatures = [m.temperature for m in measurements]
    panels = [
        ("Magnetization per spin", [m.magnetization_per_spin for m in measurements]),
        ("Energy per spin", [m.energy_per_spin for m in measurements]),
        ("Specific heat", [m.specific_heat for m in measurements]),
        ("Susceptibility", [m.susceptibility for m in measurements]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, (label, values) in zip(axes.flat, panels, strict=True):
        ax.plot(temperatures, values, "o-", color="#1f77b4", markersize=4)
        ax.axvline(
            critical_temperature,
            color="#d62728",
            linestyle="--",
            linewidth=1,
            label=f"T_c = {critical_temperature:.3f}",
        )
        ax.set_xlabel("Temperature (J/k_B)")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.legend()
    fig.suptitle("2D Ising model: observables vs temperature")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_lattices(
    lattices: Sequence[tuple[str, Lattice]],
    path: StrPath,
) -> None:
    """Save a row of labelled lattice snapshots (black = +1, white = -1)."""
    fig, axes = plt.subplots(1, len(lattices), figsize=(4 * len(lattices), 4))
    axes_list = axes if len(lattices) > 1 else [axes]
    for ax, (title, lattice) in zip(axes_list, lattices, strict=True):
        ax.imshow(lattice.spins, cmap="binary", vmin=-1, vmax=1, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
