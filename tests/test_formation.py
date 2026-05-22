"""Tests for relative formation offsets."""

from __future__ import annotations

import numpy as np

from dmpc_uav.simulation.formation import formation_offsets, relative_offsets


class TestRelativeOffsets:
    def test_shape_and_dtype(self) -> None:
        d = relative_offsets("v", n_agents=4, spacing=1.0)
        assert d.shape == (4, 4, 3)
        assert d.dtype == np.float64

    def test_skew_symmetric(self) -> None:
        d = relative_offsets("v", n_agents=4, spacing=1.0)
        np.testing.assert_allclose(d, -np.transpose(d, (1, 0, 2)), atol=1e-12)

    def test_diagonal_is_zero(self) -> None:
        d = relative_offsets("line", n_agents=4, spacing=1.5)
        for i in range(4):
            np.testing.assert_allclose(d[i, i], np.zeros(3), atol=1e-12)

    def test_matches_pairwise_differences(self) -> None:
        offs = formation_offsets("v", 4, spacing=1.0)
        d = relative_offsets("v", n_agents=4, spacing=1.0)
        for i in range(4):
            for j in range(4):
                np.testing.assert_allclose(d[i, j], offs[j] - offs[i], atol=1e-12)
