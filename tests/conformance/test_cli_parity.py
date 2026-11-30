"""Byte-for-byte parity between Python ctypes API and standalone C++ pvvec_cli."""

from __future__ import annotations

import os
from pathlib import Path
import struct
import subprocess

import numpy as np
import pytest
import pyvista as pv

from pyvista_vector import _capi


def _find_cli() -> Path | None:
    env_cli = os.environ.get("PVVEC_CLI")
    if env_cli and Path(env_cli).is_file():
        return Path(env_cli)
    root = Path(__file__).resolve().parents[2]
    for cand in sorted(root.glob("build/**/pvvec_cli*")) + sorted(root.glob("cpp/build*/**/pvvec_cli*")):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def test_cli_raw_fixture_matches_python_bytes(tmp_path: Path) -> None:
    """Standalone C++ CLI and Python bindings emit identical SVG and PDF bytes."""
    cli = _find_cli()
    if cli is None:
        pytest.skip("pvvec_cli binary not built in this environment")

    hills = pv.ParametricRandomHills(number_of_hills=8, u_res=40, v_res=40)
    tri = hills.triangulate()
    pts = np.ascontiguousarray(tri.points, dtype=np.float64)
    faces = np.ascontiguousarray(tri.faces.reshape(-1, 4)[:, 1:], dtype=np.int32)
    scalars = np.ascontiguousarray(pts[:, 2], dtype=np.float64)
    mask = np.ones(faces.shape[0], dtype=np.uint8)
    mask[: faces.shape[0] // 5] = 0

    bin_path = tmp_path / "hills.bin"
    with bin_path.open("wb") as fp:
        fp.write(b"PVVECM01")
        fp.write(struct.pack("<QQBBHi", pts.shape[0], faces.shape[0], 1, 1, 10, _capi.CMAP_VIRIDIS))
        fp.write(pts.tobytes())
        fp.write(faces.tobytes())
        fp.write(scalars.tobytes())
        fp.write(mask.tobytes())

    cli_svg = tmp_path / "cli.svg"
    cli_pdf = tmp_path / "cli.pdf"
    subprocess.run([str(cli), "raw", str(bin_path), str(cli_svg), str(cli_pdf), "2"], check=True)

    opts = _capi.default_options()
    opts.n_bands = 10
    opts.cmap = _capi.CMAP_VIRIDIS
    opts.n_threads = 1
    with _capi.CoreResult(pts, faces, opts, point_scalars=scalars, tri_mask=mask) as core:
        py_svg = core.svg_text().encode("utf-8")
        py_pdf = core.pdf_bytes()

    assert cli_svg.read_bytes() == py_svg
    assert cli_pdf.read_bytes() == py_pdf
