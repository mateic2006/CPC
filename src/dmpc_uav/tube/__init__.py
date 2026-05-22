"""Virtual tube generation and constraints.

A virtual tube is a connected region of free space around a reference path
inside which the formation is allowed to evolve. Public API:

* :class:`ReferencePath` - abstract parametric path interface.
* :class:`LinePath`, :class:`CircularPath`, :class:`WaypointPath` - concrete paths.
* :class:`VirtualTube` - wraps a ``ReferencePath`` plus a radius profile and a
  nominal traversal speed.
"""

from __future__ import annotations

from dmpc_uav.tube.path import (
    CircularPath,
    LinePath,
    ReferencePath,
    WaypointPath,
)
from dmpc_uav.tube.radius_profile import (
    Strangulation,
    multi_gaussian_strangulation,
)
from dmpc_uav.tube.virtual_tube import VirtualTube

__all__ = [
    "CircularPath",
    "LinePath",
    "ReferencePath",
    "Strangulation",
    "VirtualTube",
    "WaypointPath",
    "multi_gaussian_strangulation",
]
