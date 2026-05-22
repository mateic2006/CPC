"""Smoke tests verifying the package imports and the skeleton is wired up."""

from __future__ import annotations

import importlib

import dmpc_uav


def test_package_has_version() -> None:
    assert isinstance(dmpc_uav.__version__, str)
    assert dmpc_uav.__version__.count(".") >= 2


def test_subpackages_importable() -> None:
    for name in (
        "dmpc_uav.controllers",
        "dmpc_uav.dynamics",
        "dmpc_uav.metrics",
        "dmpc_uav.simulation",
        "dmpc_uav.tube",
        "dmpc_uav.viz",
    ):
        assert importlib.import_module(name) is not None
