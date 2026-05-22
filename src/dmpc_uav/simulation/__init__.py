"""Closed-loop simulation harness.

Planned contents:

* ``Scenario``     - bundles config, initial conditions, controller factory.
* ``Simulator``    - runs a closed-loop simulation, logs trajectories and
  diagnostics, returns a :class:`SimulationResult`.
* ``SimulationResult`` - container with time, states, inputs, slacks, solver
  stats, ready to be consumed by ``viz`` and ``metrics``.
"""

from __future__ import annotations

from dmpc_uav.simulation.runner import SimulationLog, SimulationRunner, StepController
from dmpc_uav.simulation.scenario import Scenario
from dmpc_uav.simulation.simulator import SimulationResult, Simulator

__all__ = [
    "Scenario",
    "SimulationLog",
    "SimulationResult",
    "SimulationRunner",
    "Simulator",
    "StepController",
]
