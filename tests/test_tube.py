"""Tests for ``ReferencePath``, ``VirtualTube`` and ``TubeMPC``."""

from __future__ import annotations

import numpy as np
import pytest

from dmpc_uav.controllers.mpc_tube import TubeMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.tube import CircularPath, LinePath, VirtualTube, WaypointPath


class TestLinePath:
    def test_endpoints(self) -> None:
        start = np.array([0.0, 0.0, 0.0])
        end = np.array([1.0, 2.0, 2.0])
        path = LinePath(start, end)
        np.testing.assert_allclose(path.position(0.0), start)
        np.testing.assert_allclose(path.position(path.total_length()), end)

    def test_total_length(self) -> None:
        path = LinePath([0, 0, 0], [3, 4, 0])
        assert path.total_length() == pytest.approx(5.0)

    def test_tangent_is_unit(self) -> None:
        path = LinePath([0, 0, 0], [1, 1, 1])
        t = path.tangent(0.5)
        assert np.linalg.norm(t) == pytest.approx(1.0)

    def test_clamping(self) -> None:
        path = LinePath([0, 0, 0], [10, 0, 0])
        np.testing.assert_allclose(path.position(-5.0), [0.0, 0.0, 0.0])
        np.testing.assert_allclose(path.position(50.0), [10.0, 0.0, 0.0])

    def test_project(self) -> None:
        path = LinePath([0, 0, 0], [10, 0, 0])
        s, p = path.project([3.0, 4.0, 0.0])
        assert s == pytest.approx(3.0)
        np.testing.assert_allclose(p, [3.0, 0.0, 0.0])


class TestCircularPath:
    def test_total_length(self) -> None:
        path = CircularPath([0, 0, 0], radius=2.0)
        assert path.total_length() == pytest.approx(2.0 * np.pi * 2.0)

    def test_position_on_xy_plane(self) -> None:
        path = CircularPath([0, 0, 1.0], radius=1.0)
        np.testing.assert_allclose(path.position(0.0), [1.0, 0.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(
            path.position(np.pi / 2), [0.0, 1.0, 1.0], atol=1e-12
        )

    def test_periodic_wrap(self) -> None:
        path = CircularPath([0, 0, 0], radius=1.0)
        p0 = path.position(0.0)
        p_full = path.position(2.0 * np.pi)
        np.testing.assert_allclose(p0, p_full, atol=1e-12)

    def test_tangent_orthogonal_to_radius(self) -> None:
        path = CircularPath([0, 0, 0], radius=2.0)
        s = 1.5
        rad_dir = path.position(s) - path.center
        t = path.tangent(s)
        assert abs(float(np.dot(rad_dir, t))) < 1e-12

    def test_project(self) -> None:
        path = CircularPath([0, 0, 0], radius=1.0)
        _, p = path.project([3.0, 0.0, 0.0])
        np.testing.assert_allclose(p, [1.0, 0.0, 0.0], atol=1e-12)


class TestWaypointPath:
    def test_endpoints_and_length(self) -> None:
        wps = np.array([[0, 0, 0], [3, 0, 0], [3, 4, 0]])
        path = WaypointPath(wps)
        assert path.total_length() == pytest.approx(7.0)
        np.testing.assert_allclose(path.position(0.0), [0, 0, 0])
        np.testing.assert_allclose(path.position(3.0), [3, 0, 0])
        np.testing.assert_allclose(path.position(7.0), [3, 4, 0])

    def test_project_on_segment(self) -> None:
        path = WaypointPath([[0, 0, 0], [10, 0, 0], [10, 10, 0]])
        s, p = path.project([5.0, 1.0, 0.0])
        assert s == pytest.approx(5.0)
        np.testing.assert_allclose(p, [5.0, 0.0, 0.0])


class TestVirtualTube:
    def _circle_tube(self, r_tube: float = 1.0) -> VirtualTube:
        path = CircularPath([0, 0, 0], radius=2.0)
        return VirtualTube(path, radius=r_tube, v_nominal=2.0)

    def test_inside_close_point(self) -> None:
        tube = self._circle_tube(r_tube=1.0)
        center0 = tube.center(0.0)
        p_inside = center0 + np.array([0.5, 0.0, 0.0])  # distance 0.5 < r_tube
        assert tube.is_inside(p_inside, 0.0) is True

    def test_outside_far_point(self) -> None:
        tube = self._circle_tube(r_tube=1.0)
        center0 = tube.center(0.0)
        p_outside = center0 + np.array([2.0, 0.0, 0.0])  # distance 2.0 > r_tube
        assert tube.is_inside(p_outside, 0.0) is False

    def test_center_moves_with_time(self) -> None:
        tube = self._circle_tube()
        c0 = tube.center(0.0)
        c1 = tube.center(0.5)
        assert np.linalg.norm(c1 - c0) > 0.01

    def test_radius_constant(self) -> None:
        tube = self._circle_tube(r_tube=0.7)
        assert tube.radius(0.0) == pytest.approx(0.7)
        assert tube.radius(5.0) == pytest.approx(0.7)

    def test_radius_callable(self) -> None:
        path = LinePath([0, 0, 0], [10, 0, 0])
        tube = VirtualTube(path, radius=lambda s: 0.2 + 0.05 * s, v_nominal=1.0)
        assert tube.radius(0.0) == pytest.approx(0.2)
        assert tube.radius(2.0) == pytest.approx(0.3)

    def test_closest_point_on_path(self) -> None:
        tube = self._circle_tube()
        s, p = tube.closest_point_on_path([3.0, 0.0, 0.0])
        np.testing.assert_allclose(p, [2.0, 0.0, 0.0], atol=1e-12)
        assert s == pytest.approx(0.0)

    def test_invalid_v_nominal_raises(self) -> None:
        path = LinePath([0, 0, 0], [1, 0, 0])
        with pytest.raises(ValueError):
            VirtualTube(path, radius=0.1, v_nominal=0.0)


class TestRadiusTrajectory:
    def test_constant_radius_returns_constant_vector(self) -> None:
        path = LinePath([0.0, 0.0, 0.0], [10.0, 0.0, 0.0])
        tube = VirtualTube(path=path, radius=1.5, v_nominal=1.0)
        out = tube.radius_trajectory(t0=0.0, dt=0.1, n_points=11)
        assert out.shape == (11,)
        np.testing.assert_allclose(out, 1.5)

    def test_varying_radius_has_dip_at_strangulation(self) -> None:
        from dmpc_uav.tube.radius_profile import Strangulation, multi_gaussian_strangulation

        path = LinePath([0.0, 0.0, 0.0], [10.0, 0.0, 0.0])
        r_fn = multi_gaussian_strangulation(
            r_max=1.5,
            strangulations=[Strangulation(s_center=5.0, r_min=0.4, sigma=0.7)],
            d_safe_floor=0.3,
        )
        tube = VirtualTube(path=path, radius=r_fn, v_nominal=1.0)
        # 51 samples at dt=0.1 from t=0 to t=5.0 -> s in [0, 5]; dip near the end.
        out = tube.radius_trajectory(t0=0.0, dt=0.1, n_points=51)
        assert out.shape == (51,)
        assert np.isclose(out[-1], 0.4, atol=1e-6)   # at s=5.0
        assert np.isclose(out[0], 1.5, atol=1e-4)    # 7 sigma away

    def test_radius_trajectory_clamped_after_path_end(self) -> None:
        path = LinePath([0.0, 0.0, 0.0], [2.0, 0.0, 0.0])  # length = 2 m
        tube = VirtualTube(path=path, radius=1.5, v_nominal=1.0)
        out = tube.radius_trajectory(t0=5.0, dt=0.1, n_points=10)
        # After path end, s_of_t clamps to total_length; radius stays at r_max.
        np.testing.assert_allclose(out, 1.5)


class TestTubeMPC:
    @pytest.fixture
    def setup(
        self,
    ) -> tuple[TubeMPC, DoubleIntegrator3D, VirtualTube, float]:
        dt = 0.05
        dyn = DoubleIntegrator3D()
        path = CircularPath([0, 0, 2.0], radius=2.0)
        tube = VirtualTube(path, radius=0.5, v_nominal=2.0)
        mpc = TubeMPC(
            dynamics=dyn,
            dt=dt,
            N=20,
            Q=np.array([10.0, 10.0, 10.0, 1.0, 1.0, 1.0]),
            R=np.array([0.1, 0.1, 0.1]),
            Q_terminal=np.array([50.0, 50.0, 50.0, 5.0, 5.0, 5.0]),
            u_min=np.array([-4.0, -4.0, -4.0]),
            u_max=np.array([4.0, 4.0, 4.0]),
            r_tube=0.5,
            slack_penalty=1e3,
        )
        return mpc, dyn, tube, dt

    @staticmethod
    def _xref_window(tube: VirtualTube, t0: float, dt: float, n: int) -> np.ndarray:
        ref = np.zeros((6, n))
        for k in range(n):
            t = t0 + k * dt
            ref[0:3, k] = tube.center(t)
            ref[3:6, k] = tube.path.tangent(tube.s_of_t(t)) * tube.v_nominal
        return ref

    def test_slack_zero_when_inside_tube(
        self,
        setup: tuple[TubeMPC, DoubleIntegrator3D, VirtualTube, float],
    ) -> None:
        mpc, dyn, tube, dt = setup
        center0 = tube.center(0.0)
        x = np.zeros(6)
        x[0:3] = center0  # exactly on the tube center
        x[3:6] = tube.path.tangent(0.0) * tube.v_nominal  # match nominal velocity
        for step in range(40):
            t_k = step * dt
            ptube = tube.center_trajectory(t_k, dt, mpc.N + 1)
            xref = self._xref_window(tube, t_k, dt, mpc.N + 1)
            _, _, eps = mpc.solve_with_tube(x, xref, ptube)
            assert np.max(eps) < 1e-3, f"slack non-zero inside tube at step {step}: {eps}"
            u = mpc._u_prev[:, 0]  # type: ignore[index]
            x = dyn.step(x, u, dt)

    def test_converges_inside_tube_when_starting_outside(
        self,
        setup: tuple[TubeMPC, DoubleIntegrator3D, VirtualTube, float],
    ) -> None:
        mpc, dyn, tube, dt = setup
        x = np.array([3.0, 0.0, 2.0, 0.0, 0.0, 0.0])  # 1 m off tube center (>0.5)
        n_steps = 80
        entered_at: int | None = None
        for step in range(n_steps):
            t_k = step * dt
            ptube = tube.center_trajectory(t_k, dt, mpc.N + 1)
            xref = self._xref_window(tube, t_k, dt, mpc.N + 1)
            u, _, _ = mpc.solve_with_tube(x, xref, ptube)
            x = dyn.step(x, u, dt)
            t_next = t_k + dt
            dist = float(np.linalg.norm(x[0:3] - tube.center(t_next)))
            if entered_at is None:
                if dist <= tube.radius(t_next):
                    entered_at = step + 1
            else:
                assert dist <= tube.radius(t_next) + 0.05, (
                    f"left tube at step {step}: dist={dist:.3f}, "
                    f"r_tube={tube.radius(t_next):.3f}"
                )
        assert entered_at is not None, "agent never entered the tube within 4s"

    def test_initial_slack_matches_violation(
        self,
        setup: tuple[TubeMPC, DoubleIntegrator3D, VirtualTube, float],
    ) -> None:
        mpc, _, tube, dt = setup
        x = np.array([3.0, 0.0, 2.0, 0.0, 0.0, 0.0])
        ptube = tube.center_trajectory(0.0, dt, mpc.N + 1)
        xref = self._xref_window(tube, 0.0, dt, mpc.N + 1)
        _, _, eps = mpc.solve_with_tube(x, xref, ptube)
        violation = np.linalg.norm(x[0:3] - tube.center(0.0)) - tube.radius(0.0)
        assert eps[0] == pytest.approx(violation, abs=1e-3)
