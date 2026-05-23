"""Tests for the _classify_fallback helper."""

from __future__ import annotations

import numpy as np

from dmpc_uav.controllers.mpc_dmpc import _classify_fallback


def _trivial_pred(p: tuple[float, float, float], N: int = 5) -> np.ndarray:
    """Build an (6, N+1) prediction tensor with constant position and zero velocity."""
    x = np.zeros((6, N + 1), dtype=np.float64)
    x[0, :] = p[0]
    x[1, :] = p[1]
    x[2, :] = p[2]
    return x


class TestClassifyFallback:
    def test_safe_when_inside_tube_and_apart(self) -> None:
        N = 5
        x_pred = _trivial_pred((0.0, 0.0, 0.0), N)
        p_tube = np.zeros((3, N + 1))           # centerline at origin
        r_tube = np.full(N + 1, 1.5)
        neighbors = _trivial_pred((2.0, 0.0, 0.0), N)[None, 0:3, :]  # (1, 3, N+1)
        assert _classify_fallback(x_pred, p_tube, r_tube, neighbors, d_safe=0.6) is False

    def test_unsafe_when_tube_excursion(self) -> None:
        N = 5
        x_pred = _trivial_pred((2.0, 0.0, 0.0), N)   # 2 m from centerline
        p_tube = np.zeros((3, N + 1))
        r_tube = np.full(N + 1, 1.5)                  # tube radius 1.5 → excursion
        neighbors = _trivial_pred((10.0, 0.0, 0.0), N)[None, 0:3, :]
        assert _classify_fallback(x_pred, p_tube, r_tube, neighbors, d_safe=0.1) is True

    def test_unsafe_when_collision_breach(self) -> None:
        N = 5
        x_pred = _trivial_pred((0.0, 0.0, 0.0), N)
        p_tube = np.zeros((3, N + 1))
        r_tube = np.full(N + 1, 1.5)
        # Neighbor at 0.4 m — closer than d_safe=0.6 → breach.
        neighbors = _trivial_pred((0.4, 0.0, 0.0), N)[None, 0:3, :]
        assert _classify_fallback(x_pred, p_tube, r_tube, neighbors, d_safe=0.6) is True

    def test_safe_with_no_neighbors(self) -> None:
        N = 5
        x_pred = _trivial_pred((0.5, 0.0, 0.0), N)
        p_tube = np.zeros((3, N + 1))
        r_tube = np.full(N + 1, 1.5)
        neighbors = np.zeros((0, 3, N + 1), dtype=np.float64)   # no neighbors
        assert _classify_fallback(x_pred, p_tube, r_tube, neighbors, d_safe=0.6) is False

    def test_tolerance_absorbs_numeric_noise(self) -> None:
        N = 5
        # Position at exactly the tube boundary + tiny noise.
        x_pred = _trivial_pred((1.5 + 1e-6, 0.0, 0.0), N)
        p_tube = np.zeros((3, N + 1))
        r_tube = np.full(N + 1, 1.5)
        neighbors = np.zeros((0, 3, N + 1), dtype=np.float64)
        # tol=1e-4 → noise of 1e-6 absorbed → safe.
        assert _classify_fallback(x_pred, p_tube, r_tube, neighbors, d_safe=0.6) is False

    def test_excursion_at_a_single_k_is_enough(self) -> None:
        N = 5
        x_pred = _trivial_pred((0.0, 0.0, 0.0), N)
        # Move position k=3 outside the tube.
        x_pred[0, 3] = 5.0
        p_tube = np.zeros((3, N + 1))
        r_tube = np.full(N + 1, 1.5)
        neighbors = np.zeros((0, 3, N + 1), dtype=np.float64)
        assert _classify_fallback(x_pred, p_tube, r_tube, neighbors, d_safe=0.6) is True
