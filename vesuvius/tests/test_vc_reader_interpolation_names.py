from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
from vc_reader import tifxyz

import vesuvius

# vc_reader tifxyz.Surface methods that take an interpolation name.
SURFACE_SAMPLING_METHODS = {"points_at", "resample", "resample_full"}


def _interpolation_names_passed_to_surface_sampling() -> list[tuple[str, str]]:
    package_dir = Path(vesuvius.__file__).parent
    found = []
    for path in sorted(package_dir.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if "interpolation" not in source:
            continue
        for node in ast.walk(ast.parse(source, filename=str(path))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in SURFACE_SAMPLING_METHODS
            ):
                for keyword in node.keywords:
                    if keyword.arg == "interpolation" and isinstance(keyword.value, ast.Constant):
                        found.append((f"{path.relative_to(package_dir)}:{node.lineno}", keyword.value.value))
    return found


def test_surface_sampling_calls_pass_interpolation_names_vc_reader_accepts() -> None:
    """vc_reader raises on an interpolation name it does not know, so a stale name only fails at runtime."""

    calls = _interpolation_names_passed_to_surface_sampling()
    assert calls, "found no vc_reader surface sampling call with an interpolation name"
    grid_y, grid_x = np.mgrid[0:4, 0:4].astype(np.float32)
    surface = tifxyz.Surface(np.stack([grid_x, grid_y, np.zeros_like(grid_x)], axis=-1))
    point = np.full((1, 1), 1.5, dtype=np.float32)
    rejected = []
    for location, name in calls:
        try:
            surface.points_at(point, point, interpolation=name)
        except ValueError as error:
            rejected.append(f"{location}: interpolation={name!r}: {error}")
    assert not rejected, "\n".join(rejected)
