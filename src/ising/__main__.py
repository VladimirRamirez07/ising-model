"""Entry point: a placeholder until the simulation CLI is built."""

from ising.constants import CRITICAL_TEMPERATURE


def main() -> None:
    print(
        "2D Ising model (Monte Carlo). "
        f"Onsager critical temperature T_c = {CRITICAL_TEMPERATURE:.6f} (J/k_B)."
    )


if __name__ == "__main__":
    main()
