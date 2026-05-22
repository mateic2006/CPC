"""Parametric reference paths for the virtual tube centerline.

Each path exposes the same arc-length-parameterized interface so the tube and
controller code stays geometry-agnostic:

* ``position(s)``  - 3D position at arc-length ``s``
* ``tangent(s)``   - unit tangent at ``s``
* ``total_length()`` - total arc-length ``L``
* ``is_periodic``  - whether ``s`` wraps modulo ``L`` (e.g. circle)
* ``project(p)``   - closest point on the path to ``p``, returning ``(s, p)``
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import ArrayLike, NDArray


class ReferencePath(ABC):
    """Abstract reference path parameterized by arc length."""

    is_periodic: bool = False

    @abstractmethod
    def position(self, s: float) -> NDArray[np.float64]:
        """Return the 3D position at arc-length ``s`` (auto-clamped or wrapped)."""

    @abstractmethod
    def tangent(self, s: float) -> NDArray[np.float64]:
        """Return the unit tangent at arc-length ``s``."""

    @abstractmethod
    def total_length(self) -> float:
        """Return the total arc-length of the path."""

    @abstractmethod
    def project(self, p: ArrayLike) -> tuple[float, NDArray[np.float64]]:
        """Return ``(s, p_closest)`` for the closest point on the path to ``p``."""

    def _normalize_s(self, s: float) -> float:
        length = self.total_length()
        if self.is_periodic:
            return float(s) % length
        return float(np.clip(s, 0.0, length))


class LinePath(ReferencePath):
    """Straight segment from ``start`` to ``end``."""

    is_periodic: bool = False

    def __init__(self, start: ArrayLike, end: ArrayLike) -> None:
        self.start: NDArray[np.float64] = np.asarray(start, dtype=np.float64).reshape(3)
        self.end: NDArray[np.float64] = np.asarray(end, dtype=np.float64).reshape(3)
        delta = self.end - self.start
        length = float(np.linalg.norm(delta))
        if length < 1e-12:
            raise ValueError("LinePath start and end must be distinct")
        self._length: float = length
        self._tangent: NDArray[np.float64] = delta / length

    def position(self, s: float) -> NDArray[np.float64]:
        s_clamped = self._normalize_s(s)
        return self.start + s_clamped * self._tangent

    def tangent(self, s: float) -> NDArray[np.float64]:
        return self._tangent.copy()

    def total_length(self) -> float:
        return self._length

    def project(self, p: ArrayLike) -> tuple[float, NDArray[np.float64]]:
        pt = np.asarray(p, dtype=np.float64).reshape(3)
        s = float(np.dot(pt - self.start, self._tangent))
        s = float(np.clip(s, 0.0, self._length))
        return s, self.start + s * self._tangent


class CircularPath(ReferencePath):
    """Circle of given radius, lying in the plane orthogonal to ``normal``."""

    is_periodic: bool = True

    def __init__(
        self,
        center: ArrayLike,
        radius: float,
        normal: ArrayLike = (0.0, 0.0, 1.0),
    ) -> None:
        if radius <= 0:
            raise ValueError(f"radius must be positive, got {radius}")
        self.center: NDArray[np.float64] = np.asarray(center, dtype=np.float64).reshape(3)
        self.radius: float = float(radius)
        n = np.asarray(normal, dtype=np.float64).reshape(3)
        n_norm = float(np.linalg.norm(n))
        if n_norm < 1e-12:
            raise ValueError("normal must be non-zero")
        self.normal: NDArray[np.float64] = n / n_norm
        # Orthonormal frame (e1, e2) spanning the circle plane.
        ref = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(self.normal, ref))) > 0.9:
            ref = np.array([0.0, 1.0, 0.0])
        e1 = ref - np.dot(ref, self.normal) * self.normal
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(self.normal, e1)
        self._e1: NDArray[np.float64] = e1
        self._e2: NDArray[np.float64] = e2
        self._length: float = 2.0 * np.pi * self.radius

    def _theta(self, s: float) -> float:
        return self._normalize_s(s) / self.radius

    def position(self, s: float) -> NDArray[np.float64]:
        theta = self._theta(s)
        out = self.center + self.radius * (np.cos(theta) * self._e1 + np.sin(theta) * self._e2)
        return np.asarray(out, dtype=np.float64)

    def tangent(self, s: float) -> NDArray[np.float64]:
        theta = self._theta(s)
        out = -np.sin(theta) * self._e1 + np.cos(theta) * self._e2
        return np.asarray(out, dtype=np.float64)

    def total_length(self) -> float:
        return self._length

    def project(self, p: ArrayLike) -> tuple[float, NDArray[np.float64]]:
        pt = np.asarray(p, dtype=np.float64).reshape(3)
        rel = pt - self.center
        rel_in_plane = rel - np.dot(rel, self.normal) * self.normal
        norm = float(np.linalg.norm(rel_in_plane))
        if norm < 1e-12:
            theta = 0.0
        else:
            x = float(np.dot(rel_in_plane, self._e1))
            y = float(np.dot(rel_in_plane, self._e2))
            theta = float(np.arctan2(y, x))
            if theta < 0:
                theta += 2.0 * np.pi
        s = theta * self.radius
        return s, self.position(s)


class WaypointPath(ReferencePath):
    """Piecewise-linear path through a list of waypoints."""

    is_periodic: bool = False

    def __init__(self, waypoints: ArrayLike) -> None:
        wps = np.asarray(waypoints, dtype=np.float64)
        if wps.ndim != 2 or wps.shape[1] != 3 or wps.shape[0] < 2:
            raise ValueError(
                f"waypoints must have shape (M>=2, 3), got {wps.shape}"
            )
        self.waypoints: NDArray[np.float64] = wps
        deltas = np.diff(wps, axis=0)
        seg_lengths = np.linalg.norm(deltas, axis=1)
        if np.any(seg_lengths < 1e-12):
            raise ValueError("consecutive waypoints must be distinct")
        self._seg_lengths: NDArray[np.float64] = seg_lengths
        self._cum_length: NDArray[np.float64] = np.concatenate(
            [[0.0], np.cumsum(seg_lengths)]
        )
        self._tangents: NDArray[np.float64] = deltas / seg_lengths[:, None]
        self._length: float = float(self._cum_length[-1])

    def _segment_for(self, s: float) -> int:
        s_clamped = self._normalize_s(s)
        if s_clamped >= self._length:
            return len(self._seg_lengths) - 1
        idx = int(np.searchsorted(self._cum_length, s_clamped, side="right") - 1)
        return max(0, min(idx, len(self._seg_lengths) - 1))

    def position(self, s: float) -> NDArray[np.float64]:
        s_clamped = self._normalize_s(s)
        i = self._segment_for(s_clamped)
        local = s_clamped - self._cum_length[i]
        out = self.waypoints[i] + local * self._tangents[i]
        return np.asarray(out, dtype=np.float64)

    def tangent(self, s: float) -> NDArray[np.float64]:
        i = self._segment_for(s)
        return np.asarray(self._tangents[i].copy(), dtype=np.float64)

    def total_length(self) -> float:
        return self._length

    def project(self, p: ArrayLike) -> tuple[float, NDArray[np.float64]]:
        pt = np.asarray(p, dtype=np.float64).reshape(3)
        best_dist2 = np.inf
        best_s = 0.0
        best_pt: NDArray[np.float64] = self.waypoints[0]
        for i in range(len(self._seg_lengths)):
            a = self.waypoints[i]
            t = self._tangents[i]
            local = float(np.dot(pt - a, t))
            local = float(np.clip(local, 0.0, self._seg_lengths[i]))
            cand = a + local * t
            d2 = float(np.dot(cand - pt, cand - pt))
            if d2 < best_dist2:
                best_dist2 = d2
                best_s = float(self._cum_length[i] + local)
                best_pt = cand
        return best_s, best_pt
