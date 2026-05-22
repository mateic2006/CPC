"""Configuration loading and validation.

This module is responsible for parsing YAML configuration files and validating
their contents using ``pydantic``. The resulting typed model is consumed by the
simulation, controllers, and visualization layers.

Planned contents:

* ``SimulationConfig``  - integration timestep, horizon, RNG seed.
* ``DynamicsConfig``    - per-agent mass and per-axis acceleration limits.
* ``MPCConfig``         - prediction horizon and stage / terminal weights.
* ``TubeConfig``        - virtual tube path and radius.
* ``FormationConfig``   - formation pattern, agent count, spacing.
* ``DMPCConfig``        - distributed scheme parameters.
* ``CollisionConfig``   - inter-agent safety distance.
* ``Config``            - aggregate root model.
* ``load_config(path)`` - parse YAML, return validated ``Config``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> Any:
    """Load and validate a YAML configuration file.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        Validated configuration model (pydantic).

    Raises:
        NotImplementedError: Until the config schema is implemented.
    """
    raise NotImplementedError("Config loader will be implemented in a later stage.")
