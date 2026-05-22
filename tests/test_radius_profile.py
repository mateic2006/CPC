"""Tests for tube radius profiles."""

from __future__ import annotations

import math

import pytest

from dmpc_uav.tube.radius_profile import Strangulation, multi_gaussian_strangulation


class TestStrangulation:
    def test_valid_construction(self) -> None:
        s = Strangulation(s_center=5.0, r_min=0.5, sigma=0.7)
        assert s.s_center == 5.0
        assert s.r_min == 0.5
        assert s.sigma == 0.7

    def test_sigma_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="sigma"):
            Strangulation(s_center=0.0, r_min=0.5, sigma=0.0)
        with pytest.raises(ValueError, match="sigma"):
            Strangulation(s_center=0.0, r_min=0.5, sigma=-1.0)

    def test_r_min_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="r_min"):
            Strangulation(s_center=0.0, r_min=0.0, sigma=0.5)


class TestMultiGaussianStrangulation:
    def test_no_strangulations_returns_r_max(self) -> None:
        r_fn = multi_gaussian_strangulation(r_max=1.5, strangulations=[], d_safe_floor=0.3)
        for s in (0.0, 5.0, 10.0):
            assert r_fn(s) == 1.5

    def test_single_gaussian_peak_at_center(self) -> None:
        r_fn = multi_gaussian_strangulation(
            r_max=1.5,
            strangulations=[Strangulation(s_center=5.0, r_min=0.5, sigma=0.7)],
            d_safe_floor=0.3,
        )
        assert math.isclose(r_fn(5.0), 0.5, abs_tol=1e-9)

    def test_far_from_strangulation_returns_r_max(self) -> None:
        r_fn = multi_gaussian_strangulation(
            r_max=1.5,
            strangulations=[Strangulation(s_center=5.0, r_min=0.5, sigma=0.7)],
            d_safe_floor=0.3,
        )
        assert math.isclose(r_fn(5.0 + 5 * 0.7), 1.5, abs_tol=1e-4)
        assert math.isclose(r_fn(5.0 - 5 * 0.7), 1.5, abs_tol=1e-4)

    def test_multiple_non_overlapping_strangulations(self) -> None:
        r_fn = multi_gaussian_strangulation(
            r_max=1.5,
            strangulations=[
                Strangulation(s_center=3.5, r_min=0.5, sigma=0.7),
                Strangulation(s_center=8.0, r_min=0.4, sigma=0.7),
                Strangulation(s_center=12.5, r_min=0.5, sigma=0.7),
            ],
            d_safe_floor=0.3,
        )
        assert math.isclose(r_fn(3.5), 0.5, abs_tol=1e-3)
        assert math.isclose(r_fn(8.0), 0.4, abs_tol=1e-3)
        assert math.isclose(r_fn(12.5), 0.5, abs_tol=1e-3)
        # midpoints between centers should be near r_max
        assert math.isclose(r_fn(5.75), 1.5, abs_tol=1e-3)
        assert math.isclose(r_fn(10.25), 1.5, abs_tol=1e-3)

    def test_floor_clamp_when_dips_overlap(self) -> None:
        # Two coincident deep dips would push r below the floor without clamping.
        r_fn = multi_gaussian_strangulation(
            r_max=1.5,
            strangulations=[
                Strangulation(s_center=5.0, r_min=0.3, sigma=0.5),
                Strangulation(s_center=5.0, r_min=0.3, sigma=0.5),
            ],
            d_safe_floor=0.3,
        )
        # Without clamp: 1.5 - 2*1.2 = -0.9. With clamp: 0.3.
        assert r_fn(5.0) == 0.3

    def test_r_max_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="r_max"):
            multi_gaussian_strangulation(r_max=0.0, strangulations=[], d_safe_floor=0.3)
        with pytest.raises(ValueError, match="r_max"):
            multi_gaussian_strangulation(r_max=-1.0, strangulations=[], d_safe_floor=0.3)
