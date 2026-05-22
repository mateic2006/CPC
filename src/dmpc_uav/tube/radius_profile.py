"""Radius profiles for the virtual tube.

Provides callables ``r(s)`` of the arc-length parameter ``s``, suitable for
passing to :class:`VirtualTube` as the ``radius`` argument.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Strangulation:
    """A single Gaussian dip in the tube radius along arc-length.

    Attributes:
        s_center: Arc-length position where the dip reaches its minimum.
        r_min: Radius value at ``s_center``.
        sigma: Standard deviation (1-sigma width along arc-length).
    """

    s_center: float
    r_min: float
    sigma: float

    def __post_init__(self) -> None:
        if self.sigma <= 0:
            raise ValueError(f"sigma must be positive, got {self.sigma}")
        if self.r_min <= 0:
            raise ValueError(f"r_min must be positive, got {self.r_min}")


def multi_gaussian_strangulation(
    r_max: float,
    strangulations: list[Strangulation],
    d_safe_floor: float = 0.0,
) -> Callable[[float], float]:
    """Return ``r(s) = max(d_safe_floor, r_max - sum_k dip_k(s))``.

    Each dip is ``(r_max - r_min_k) * exp(-((s - s_center_k) / sigma_k)^2)``.

    Args:
        r_max: Nominal radius far from any strangulation. Must be positive.
        strangulations: Gaussian dips to subtract from ``r_max``.
        d_safe_floor: Lower bound on the resulting radius (clamp). Defaults to 0.

    Returns:
        Callable ``r_fn(s) -> float``.
    """
    if r_max <= 0:
        raise ValueError(f"r_max must be positive, got {r_max}")

    centers = [s.s_center for s in strangulations]
    depths = [r_max - s.r_min for s in strangulations]
    sigmas = [s.sigma for s in strangulations]

    def r_fn(s: float) -> float:
        dip_total = 0.0
        for c, d, sig in zip(centers, depths, sigmas, strict=True):
            dip_total += d * math.exp(-((s - c) / sig) ** 2)
        return max(d_safe_floor, r_max - dip_total)

    return r_fn
