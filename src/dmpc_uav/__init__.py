"""DMPC for multi-rotor UAV formations with virtual tube constraints.

Top-level package. Submodules:

* :mod:`dmpc_uav.dynamics`     - UAV dynamic models.
* :mod:`dmpc_uav.controllers`  - centralized MPC, DMPC, nominal controllers.
* :mod:`dmpc_uav.tube`         - virtual tube generation and constraints.
* :mod:`dmpc_uav.simulation`   - simulation loop and scenarios.
* :mod:`dmpc_uav.viz`          - animations and static plots.
* :mod:`dmpc_uav.metrics`      - logging and KPI computation.
* :mod:`dmpc_uav.config`       - YAML configuration loader with pydantic validation.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
