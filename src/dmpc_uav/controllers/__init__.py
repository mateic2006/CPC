"""Controller implementations.

* ``CentralizedMPC``     - one CasADi NLP that controls every agent jointly,
  used as the ground-truth oracle for the slalom scenario.
* ``DistributedMPC``     - per-agent Jacobi sweep with frozen-snapshot
  formation cost.
* ``ADMMDistributedMPC`` - per-agent ADMM coordination on neighbour positions.

All controllers conform to the ``StepController`` protocol in
:mod:`dmpc_uav.simulation.runner`.
"""

from __future__ import annotations

from dmpc_uav.controllers.mpc_centralized import CentralizedMPC
from dmpc_uav.controllers.mpc_dmpc import ADMMDistributedMPC, DistributedMPC

__all__ = ["ADMMDistributedMPC", "CentralizedMPC", "DistributedMPC"]
