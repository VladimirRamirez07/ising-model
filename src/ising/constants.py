"""Physical and simulation constants for the 2D Ising model.

Units are reduced: energies are measured in units of the coupling constant J and
temperatures in units of J / k_B, so J = k_B = 1.
"""

import math

#: Ferromagnetic coupling constant (reduced units).
J: float = 1.0

#: Boltzmann constant (reduced units).
K_B: float = 1.0

#: Onsager's exact critical temperature for the 2D square-lattice Ising model,
#: T_c = 2 / ln(1 + sqrt(2)) ~= 2.269, in units of J / k_B. The simulation should
#: reproduce a phase transition near this value.
CRITICAL_TEMPERATURE: float = 2.0 / math.log(1.0 + math.sqrt(2.0))
