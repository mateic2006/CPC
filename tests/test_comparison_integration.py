"""End-to-end test for Stage 4 (run_comparison.py)."""

from __future__ import annotations

import csv
import shutil
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "outputs" / "comparison"
SCRIPT = REPO_ROOT / "scripts" / "run_comparison.py"


@pytest.fixture(scope="module")
def comparison_run() -> dict[str, list[list[str]]]:
    """Run run_comparison.py once for the whole module."""
    if OUTPUT_DIR.exists():
        # On Windows under OneDrive, the directory itself may be locked
        # against removal. Empty its contents instead so the script can
        # repopulate it cleanly.
        for child in OUTPUT_DIR.iterdir():
            try:
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            except PermissionError:
                pass
    else:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["uv", "run", "python", str(SCRIPT)],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    if result.returncode not in (0, 1):
        raise AssertionError(
            f"run_comparison.py exited with unexpected code {result.returncode}.\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )
    csv_path = OUTPUT_DIR / "comparison_kpi.csv"
    if not csv_path.exists():
        raise AssertionError(
            f"comparison_kpi.csv was not written.\nstdout: {result.stdout}\nstderr: {result.stderr}"
        )
    rows: list[list[str]] = list(csv.reader(csv_path.open("r", encoding="utf-8")))
    return {"rows": rows, "stdout": result.stdout, "stderr": result.stderr}


@pytest.mark.slow
class TestStage4Integration:
    def test_csv_has_header_plus_three_rows(self, comparison_run) -> None:
        rows = comparison_run["rows"]
        assert len(rows) == 4, f"expected 1 header + 3 rows, got {len(rows)}"
        assert rows[0][0] == "label"
        assert {rows[1][0], rows[2][0], rows[3][0]} == {
            "centralized", "dmpc_jacobi", "dmpc_admm"
        }

    def test_centralized_has_empty_dmpc_fields(self, comparison_run) -> None:
        rows = comparison_run["rows"]
        header = rows[0]
        idx_fallback = header.index("fallback_count")
        idx_unsafe = header.index("fallback_unsafe_count")
        idx_admm = header.index("admm_iters_avg")
        for row in rows[1:]:
            if row[0] == "centralized":
                assert row[idx_fallback] == ""
                assert row[idx_unsafe] == ""
                assert row[idx_admm] == ""

    def test_admm_has_admm_iters(self, comparison_run) -> None:
        rows = comparison_run["rows"]
        header = rows[0]
        idx_admm = header.index("admm_iters_avg")
        for row in rows[1:]:
            if row[0] == "dmpc_admm":
                assert row[idx_admm] != "", "ADMM should report admm_iters_avg"

    def test_overlay_figure_exists(self, comparison_run) -> None:
        png = OUTPUT_DIR / "formation_deviation_overlay.png"
        assert png.exists()
        assert png.stat().st_size > 10_000, "overlay PNG looks empty"

    def test_animations_exist_when_ffmpeg_available(self, comparison_run) -> None:
        if shutil.which("ffmpeg") is None:
            pytest.skip("ffmpeg not available; animations cannot be generated")
        mp4_3d = OUTPUT_DIR / "animation_3way_3d.mp4"
        mp4_2d = OUTPUT_DIR / "animation_3way_2d.mp4"
        assert mp4_3d.exists(), "3D side-by-side animation missing"
        assert mp4_2d.exists(), "2D side-by-side animation missing"

    def test_admm_does_not_exceed_jacobi_max_dev_by_much(self, comparison_run) -> None:
        rows = comparison_run["rows"]
        header = rows[0]
        idx_max = header.index("formation_dev_max")
        admm_max = None
        jac_max = None
        for row in rows[1:]:
            if row[0] == "dmpc_admm":
                admm_max = float(row[idx_max])
            elif row[0] == "dmpc_jacobi":
                jac_max = float(row[idx_max])
        assert admm_max is not None
        assert jac_max is not None
        # ADMM may exceed Jacobi by up to 5% (tuning-sensitive).
        assert admm_max <= jac_max * 1.05, (
            f"ADMM max_dev {admm_max:.3f} > Jacobi {jac_max:.3f} * 1.05"
        )
