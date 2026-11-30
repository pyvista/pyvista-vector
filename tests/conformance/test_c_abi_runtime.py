"""Runtime checks for the ctypes C ABI boundary, error mapping, and loader."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import pyvista as pv

import pyvista_vector as pvvec
from pyvista_vector import _capi


def test_library_path_and_abi_version() -> None:
    """Loaded library exists on disk and speaks ABI_VERSION."""
    lib_file = Path(pvvec.library_path())
    assert lib_file.exists()
    assert pvvec.ABI_VERSION == 1


def test_explicit_bad_library_env_fails_loudly(tmp_path: Path) -> None:
    """Setting PVVEC_LIBRARY to a bad file raises CoreUnavailableError at import/load."""
    fake = tmp_path / "not_a_shared_lib.so"
    fake.write_bytes(b"not an ELF or Mach-O binary")

    env = dict(os.environ)
    env["PVVEC_LIBRARY"] = str(fake)
    proc = subprocess.run(
        [sys.executable, "-c", "import pyvista_vector as pvvec; pvvec.library_path()"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "CoreUnavailableError" in proc.stderr
    assert str(fake) in proc.stderr


def test_closed_core_result_rejects_operations() -> None:
    """Using a CoreResult after close() raises ValueError."""
    sphere = pv.Sphere(theta_resolution=12, phi_resolution=12)
    pts = np.ascontiguousarray(sphere.points, dtype=np.float64)
    tris = np.ascontiguousarray(sphere.faces.reshape(-1, 4)[:, 1:], dtype=np.int32)
    opts = _capi.default_options()

    res = _capi.CoreResult(pts, tris, opts)
    res.close()
    res.close()  # idempotent
    with pytest.raises(ValueError, match="closed CoreResult"):
        res.summary()


def test_invalid_mesh_shapes_and_indices() -> None:
    """Malformed array shapes or out-of-range vertex indices are rejected cleanly."""
    opts = _capi.default_options()
    pts = np.zeros((4, 3), dtype=np.float64)
    pts[1] = [1.0, 0.0, 0.0]
    pts[2] = [0.0, 1.0, 0.0]
    pts[3] = [0.0, 0.0, 1.0]

    with pytest.raises(ValueError, match="points must have shape"):
        _capi.CoreResult(np.zeros((4, 2)), np.zeros((1, 3), dtype=np.int32), opts)

    with pytest.raises(ValueError, match="triangles must have shape"):
        _capi.CoreResult(pts, np.zeros((1, 4), dtype=np.int32), opts)

    bad_tris = np.array([[0, 1, 99]], dtype=np.int32)
    with pytest.raises(ValueError, match="invalid argument"):
        _capi.CoreResult(pts, bad_tris, opts)


def test_empty_viewport_error() -> None:
    """A camera pointing away from the mesh under perspective projection raises EmptyViewportError."""
    sphere = pv.Sphere(radius=0.5, center=(0.0, 0.0, 0.0))
    cam = pv.Camera()
    cam.position = (0.0, 0.0, 10.0)
    cam.focal_point = (0.0, 0.0, 20.0)  # looking away from sphere at origin
    cam.up = (0.0, 1.0, 0.0)
    cam.parallel_projection = False

    with pytest.raises(pvvec.EmptyViewportError):
        pvvec.render(sphere, camera_position=cam, projection="perspective")
