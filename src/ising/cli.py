"""Command-line interface: run a temperature scan, estimate the critical point,
and save the figures. Parameters are configurable and runs are reproducible via
a seed."""

from __future__ import annotations

import argparse
import os

import numpy as np

from .constants import CRITICAL_TEMPERATURE
from .lattice import random
from .metropolis import checkerboard_sweep
from .plots import plot_lattices, plot_observables
from .scan import critical_temperature_estimate, temperature_scan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ising",
        description="2D Ising model Monte Carlo simulation.",
    )
    parser.add_argument("--size", type=int, default=16, help="lattice side length L")
    parser.add_argument("--tmin", type=float, default=1.5, help="minimum temperature")
    parser.add_argument("--tmax", type=float, default=3.5, help="maximum temperature")
    parser.add_argument("--steps", type=int, default=21, help="number of temperatures")
    parser.add_argument("--equilibration", type=int, default=500, help="equilibration sweeps")
    parser.add_argument("--measurement", type=int, default=800, help="measurement sweeps")
    parser.add_argument(
        "--seed", type=int, default=None, help="random seed (for reproducible runs)"
    )
    parser.add_argument("--output", default="results", help="output directory for figures")
    parser.add_argument("--snapshots", action="store_true", help="also save lattice snapshots")
    return parser


def run(args: argparse.Namespace) -> None:
    os.makedirs(args.output, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    temperatures = np.linspace(args.tmin, args.tmax, args.steps)

    measurements = temperature_scan(
        args.size,
        temperatures,
        rng,
        equilibration_sweeps=args.equilibration,
        measurement_sweeps=args.measurement,
    )

    observables_path = os.path.join(args.output, "observables.png")
    plot_observables(measurements, observables_path)

    tc_heat = critical_temperature_estimate(measurements, "specific_heat")
    tc_chi = critical_temperature_estimate(measurements, "susceptibility")
    print(f"Scanned {args.steps} temperatures on a {args.size}x{args.size} lattice.")
    print(
        f"Estimated T_c: specific heat {tc_heat:.3f}, susceptibility {tc_chi:.3f} "
        f"(exact {CRITICAL_TEMPERATURE:.3f})."
    )
    print(f"Saved {observables_path}")

    if args.snapshots:
        snapshots = []
        labels = [
            (args.tmin, f"T = {args.tmin:g} (ordered)"),
            (round(CRITICAL_TEMPERATURE, 2), "T ~ Tc (critical)"),
            (args.tmax, f"T = {args.tmax:g} (disordered)"),
        ]
        for temperature, label in labels:
            srng = np.random.default_rng(args.seed)
            lattice = random(args.size, srng)
            for _ in range(args.equilibration):
                checkerboard_sweep(lattice, temperature, srng)
            snapshots.append((label, lattice))
        snapshots_path = os.path.join(args.output, "lattice-snapshots.png")
        plot_lattices(snapshots, snapshots_path)
        print(f"Saved {snapshots_path}")


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
