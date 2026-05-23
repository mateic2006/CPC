"""Visualization utilities.

Public API:

* :class:`Animator2D` / :class:`Animator3D`  — formation animation.
* :func:`plot_tracking_error`, :func:`plot_inter_agent_distances`,
  :func:`plot_tube_violations`, :func:`plot_solve_times`,
  :func:`plot_predictions_disagreement`,
  :func:`plot_formation_deviation` — static report plots.
"""

from __future__ import annotations

from dmpc_uav.viz.animator_2d import Animator2D
from dmpc_uav.viz.animator_3d import Animator3D
from dmpc_uav.viz.multi_animator import make_side_by_side_2d, make_side_by_side_3d
from dmpc_uav.viz.plots import (
    plot_formation_deviation,
    plot_inter_agent_distances,
    plot_predictions_disagreement,
    plot_solve_times,
    plot_tracking_error,
    plot_tube_violations,
)

__all__ = [
    "Animator2D",
    "Animator3D",
    "make_side_by_side_2d",
    "make_side_by_side_3d",
    "plot_formation_deviation",
    "plot_inter_agent_distances",
    "plot_predictions_disagreement",
    "plot_solve_times",
    "plot_tracking_error",
    "plot_tube_violations",
]
