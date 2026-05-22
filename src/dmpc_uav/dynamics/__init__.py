"""UAV dynamic models.

Planned contents:

* ``DoubleIntegrator3D``   - 3D double-integrator surrogate used by the MPC.
* ``MultiRotorDynamics``   - higher-fidelity multi-rotor model for closed-loop
  simulation (position, velocity, attitude, body rates).
* ``discretize(model, dt)``- helper to obtain a discrete-time form via
  zero-order hold or Runge-Kutta integration.

The MPC layer talks to dynamics through a small interface exposing
``step(x, u)`` and ``linearize(x_ref, u_ref)`` so that controllers can be
swapped without touching the simulation loop.
"""

from __future__ import annotations

from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.dynamics.multirotor import MultiRotorDynamics

__all__ = ["DoubleIntegrator3D", "MultiRotorDynamics"]
