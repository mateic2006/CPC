"""Virtual tube around a reference path.

The tube is the time-parameterized set

    T(t) = { p in R^3 : || p - center(t) || <= radius(t) }

where ``center(t) = path.position(v_nominal * t)`` and the radius is either
constant or a callable ``s -> r(s)``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dmpc_uav.tube.path import ReferencePath


class VirtualTube:
    """Connected free-space corridor around a parametric reference path."""

    def __init__(
        self,
        path: ReferencePath,
        radius: float | Callable[[float], float],
        v_nominal: float = 1.0,
    ) -> None:
        """Build the tube.

        Args:
            path: Reference centerline.
            radius: Constant tube radius, or a callable ``r(s)`` of arc-length.
            v_nominal: Nominal speed along the path (m/s).
        """
        if v_nominal <= 0:
            raise ValueError(f"v_nominal must be positive, got {v_nominal}")
        if isinstance(radius, (int, float)):
            if radius <= 0:
                raise ValueError(f"radius must be positive, got {radius}")
            r_const = float(radius)

            def _const_radius(_s: float, _r: float = r_const) -> float:
                return _r

            self._radius_fn: Callable[[float], float] = _const_radius
        else:
            self._radius_fn = radius
        self.path: ReferencePath = path
        self.v_nominal: float = float(v_nominal)

    def s_of_t(self, t: float) -> float:
        """Return the arc-length corresponding to time ``t`` (with periodic wrap)."""
        s = self.v_nominal * float(t)
        length = self.path.total_length()
        if self.path.is_periodic:
            return s % length
        return float(np.clip(s, 0.0, length))

    def center(self, t: float) -> NDArray[np.float64]:
        """Tube center at time ``t``."""
        return self.path.position(self.s_of_t(t))

    def radius(self, t: float) -> float:
        """Tube radius at time ``t``."""
        return float(self._radius_fn(self.s_of_t(t)))

    def is_inside(self, p: ArrayLike, t: float) -> bool:
        """Return ``True`` iff ``p`` lies inside the tube at time ``t``."""
        pt = np.asarray(p, dtype=np.float64).reshape(3)
        return bool(np.linalg.norm(pt - self.center(t)) <= self.radius(t))

    def closest_point_on_path(
        self, p: ArrayLike
    ) -> tuple[float, NDArray[np.float64]]:
        """Project ``p`` onto the underlying reference path."""
        return self.path.project(p)

    def center_trajectory(
        self, t0: float, dt: float, n_points: int
    ) -> NDArray[np.float64]:
        """Return ``(3, n_points)`` of tube centers at times ``t0 + k*dt``."""
        out = np.zeros((3, n_points), dtype=np.float64)
        for k in range(n_points):
            out[:, k] = self.center(t0 + k * dt)
        return out

    def radius_trajectory(
        self, t0: float, dt: float, n_points: int
    ) -> NDArray[np.float64]:
        """Return ``(n_points,)`` of tube radii at times ``t0 + k*dt``."""
        out = np.zeros(n_points, dtype=np.float64)
        for k in range(n_points):
            out[k] = self.radius(t0 + k * dt)
        return out
