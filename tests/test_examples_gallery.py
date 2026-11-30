"""Tests over built-in PyVista example datasets (no network required)."""

from __future__ import annotations

from pathlib import Path

from pyvista import examples

import pyvista_vector as pvvec


def test_builtin_pyvista_examples(tmp_path: Path) -> None:
    """Render built-in PyVista example meshes to compact pure-vector SVG and PDF."""
    datasets = [
        ("hills", examples.load_random_hills(), None, "terrain_like"),
        ("airplane", examples.load_airplane(), None, "viridis"),
        ("hexbeam", examples.load_hexbeam(), None, "coolwarm"),
        ("tetbeam", examples.load_tetbeam(), None, "plasma"),
        ("uniform", examples.load_uniform(), "Spatial Point Data", "turbo"),
    ]
    for name, ds, scal, cmap_name in datasets:
        chosen_cmap = "viridis" if cmap_name == "terrain_like" else cmap_name
        svg_path = pvvec.save_svg(ds, tmp_path / f"{name}.svg", scalars=scal, cmap=chosen_cmap, n_bands=11)
        pdf_path = pvvec.save_pdf(ds, tmp_path / f"{name}.pdf", scalars=scal, cmap=chosen_cmap, n_bands=11)
        assert svg_path.exists()
        assert pdf_path.exists()
        # Vector exports remain compact (< 500 KB even on curved 3D surfaces).
        assert svg_path.stat().st_size < 500_000
        assert pdf_path.stat().st_size < 500_000
