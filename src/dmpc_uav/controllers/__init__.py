"""Controller implementations.

Planned contents:

* ``NominalController``    - baseline tracking controller without coupling
  (single-agent reference).
* ``CentralizedMPC``       - one CasADi NLP that controls every agent jointly,
  used as the ground-truth oracle.
* ``DistributedMPC``       - per-agent MPC instances coordinated through one of
  the schemes (sequential, parallel, ADMM).

All controllers share a common ``solve(state, neighbors, tube)`` interface so
the simulation loop is agnostic to the chosen scheme.
"""

from __future__ import annotations

from dmpc_uav.controllers.centralized import CentralizedMPC
from dmpc_uav.controllers.distributed import DistributedMPC
from dmpc_uav.controllers.nominal import NominalController

__all__ = ["CentralizedMPC", "DistributedMPC", "NominalController"]
