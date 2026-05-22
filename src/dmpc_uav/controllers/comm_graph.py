"""Communication graph for the distributed MPC scheme.

Two modes
---------
``static``
    A fixed adjacency matrix is supplied at construction; ``update`` is a
    no-op.

``dynamic``
    ``comm_radius`` is supplied at construction; ``update(positions)`` rebuilds
    the adjacency by thresholding pairwise distances.

The graph is undirected with no self-loops. ``neighbors(i)`` returns the
indices of agents currently connected to ``i``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


class CommunicationGraph:
    """Undirected communication graph over ``n_agents``."""

    def __init__(
        self,
        n_agents: int,
        comm_radius: float | None = None,
        adjacency: ArrayLike | None = None,
    ) -> None:
        if n_agents < 1:
            raise ValueError(f"n_agents must be >= 1, got {n_agents}")
        if comm_radius is None and adjacency is None:
            raise ValueError("either comm_radius or adjacency must be provided")
        if comm_radius is not None and adjacency is not None:
            raise ValueError("specify exactly one of comm_radius / adjacency")

        self.n_agents: int = n_agents
        self.comm_radius: float | None = (
            float(comm_radius) if comm_radius is not None else None
        )

        if adjacency is not None:
            adj = np.asarray(adjacency, dtype=bool)
            if adj.shape != (n_agents, n_agents):
                raise ValueError(
                    f"adjacency must be ({n_agents},{n_agents}), got {adj.shape}"
                )
            if not np.array_equal(adj, adj.T):
                raise ValueError("adjacency must be symmetric")
            np.fill_diagonal(adj, False)
            self._static: bool = True
            self._adj: NDArray[np.bool_] = adj.copy()
        else:
            self._static = False
            self._adj = np.zeros((n_agents, n_agents), dtype=bool)

    @property
    def is_static(self) -> bool:
        return self._static

    def update(self, positions: ArrayLike) -> None:
        """Recompute adjacency from current positions (dynamic mode only)."""
        if self._static:
            return
        pts = np.asarray(positions, dtype=np.float64)
        if pts.shape != (self.n_agents, 3):
            raise ValueError(
                f"positions must have shape ({self.n_agents}, 3), got {pts.shape}"
            )
        assert self.comm_radius is not None
        diff = pts[:, None, :] - pts[None, :, :]
        dist2 = np.einsum("ijk,ijk->ij", diff, diff)
        adj = dist2 <= self.comm_radius * self.comm_radius
        np.fill_diagonal(adj, False)
        self._adj = adj

    def neighbors(self, i: int) -> list[int]:
        if not 0 <= i < self.n_agents:
            raise IndexError(f"agent index {i} out of range")
        return [int(j) for j in np.flatnonzero(self._adj[i])]

    def adjacency(self) -> NDArray[np.bool_]:
        return self._adj.copy()

    def n_edges(self) -> int:
        return int(np.count_nonzero(self._adj) // 2)
