"""Shared pytest helpers for optional native runtimes (MuJoCo / NumPy)."""

from __future__ import annotations

from typing import Any

import pytest

from scene_factory.core.verifier import is_mujoco_available


def require_mujoco() -> Any:
    """Skip test cleanly when `mujoco` is uninstalled OR its native DLL cannot initialize."""
    if not is_mujoco_available():
        pytest.skip("MuJoCo native runtime is unavailable in this environment")
    import mujoco

    return mujoco
