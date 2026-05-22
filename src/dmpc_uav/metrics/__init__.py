"""Logging and KPI computation.

Planned KPIs:

* ``tracking_error``   - RMS deviation from the centerline.
* ``formation_error``  - RMS deviation from the desired relative positions.
* ``min_pair_distance``- minimum inter-agent distance over the run.
* ``tube_violation``   - cumulative time spent outside the tube.
* ``solver_time``      - per-step solver wall-clock statistics.
* ``communication``    - bytes / messages exchanged in the DMPC scheme.
"""

from __future__ import annotations

from dmpc_uav.metrics.kpi import compute_kpis
from dmpc_uav.metrics.logger import RunLogger

__all__ = ["RunLogger", "compute_kpis"]
