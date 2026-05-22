"""Stage 4 entry point: side-by-side comparison of all controllers.

Runs the nominal, centralized, and distributed scenarios from the same
configuration and reports the standard KPI table.
"""

from __future__ import annotations

import sys
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def main(config_path: Path = DEFAULT_CONFIG) -> int:
    """Run all three scenarios and emit a comparison report.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Process exit code (0 on success).
    """
    raise NotImplementedError("Comparison scenario not yet implemented.")


if __name__ == "__main__":
    sys.exit(main())
