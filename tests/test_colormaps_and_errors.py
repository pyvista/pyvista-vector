"""Tests for colormap variants, validation errors, and convenience wrappers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

import pyvista_vector as pvvec
from pyvista_vector.colormaps import BUILTIN_CMAPS
from pyvista_vector.colormaps import resolve_cmap_spec
from pyvista_vector.datasets import prepare_surface


def test_all_builtin_and_array_colormaps() -> None:
    """Built-in palettes, float/uint8 RGB/RGBA arrays, and tuple lists resolve cleanly."""
    for name, code in BUILTIN_CMAPS.items():
        if code >= 0:
            cid, custom = resolve_cmap_spec(name, 8)
            assert cid == code
            assert custom is None

    arr_f = np.array([[0.0, 0.2, 0.8], [0.9, 0.9, 0.9], [0.8, 0.1, 0.1]], dtype=np.float64)
    cid, custom = resolve_cmap_spec(arr_f, 7)
    assert custom is not None
    assert custom.shape == (7, 4)

    arr_u8 = np.array([[10, 20, 30, 255], [200, 210, 220, 200]], dtype=np.uint8)
    _, custom2 = resolve_cmap_spec(arr_u8, 2)
    assert custom2 is not None
    assert custom2.shape == (2, 4)

    _, custom3 = resolve_cmap_spec(["#112233ff", (0.2, 0.5, 0.8), (200, 100, 50, 255)], 5)
    assert custom3 is not None
    assert custom3.shape == (5, 4)

    with pytest.raises(ValueError, match="invalid hex color"):
        resolve_cmap_spec(["#123"], 4)
    with pytest.raises(ValueError, match="colormap array must have shape"):
        resolve_cmap_spec(np.zeros((3, 2)), 4)
    with pytest.raises(ValueError, match="color entry must have"):
        resolve_cmap_spec([(1, 2)], 4)
    with pytest.raises(ValueError, match="cannot be empty"):
        resolve_cmap_spec([], 4)


def test_dataset_and_render_validation_errors(tmp_path: Path) -> None:
    """Invalid scalar names, bad array lengths, and unknown presets raise clear exceptions."""
    sphere = pv.Sphere(theta_resolution=12, phi_resolution=12)

    with pytest.raises(KeyError, match="not found"):
        prepare_surface(sphere, scalars="missing_array")

    with pytest.raises(KeyError, match="mask array"):
        prepare_surface(sphere, mask="missing_mask")

    with pytest.raises(ValueError, match="matches neither"):
        prepare_surface(sphere, scalars=np.zeros(5))

    with pytest.raises(ValueError, match="matches neither"):
        prepare_surface(sphere, mask=np.ones(5))

    # Point-associated mask + cell-length explicit scalars
    pt_mask = sphere.points[:, 2] >= 0.0
    cell_vals = np.arange(sphere.n_cells, dtype=np.float64)
    surf = prepare_surface(sphere, scalars=cell_vals, mask=pt_mask)
    assert surf.tri_scalars is not None
    assert surf.tri_mask is not None

    with pytest.raises(ValueError, match="component 5 out of bounds"):
        prepare_surface(sphere, scalars=np.zeros((sphere.n_points, 3)), component=5)

    with pytest.raises(ValueError, match="unknown camera preset"):
        pvvec.render(sphere, camera_position="bad_view")

    with pytest.raises(ValueError, match="projection must be"):
        pvvec.render(sphere, projection="fisheye")

    with pytest.raises(ValueError, match="RGBA color"):
        pvvec.render(sphere, background=[1.0, 0.5])

    svg_text = pvvec.render_svg(sphere, background=(250, 250, 252, 200))
    assert "fill-opacity=" in svg_text

    out_svg = pvvec.save_svg(sphere, tmp_path / "s.svg")
    out_pdf = pvvec.save_pdf(sphere, tmp_path / "s.pdf")
    assert out_svg.exists()
    assert out_pdf.exists()
