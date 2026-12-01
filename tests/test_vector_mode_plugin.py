"""Tests for PyVista registry integration, pl.enable_vector_graphics, and mesh.plot."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import pyvista as pv

import pyvista_vector as pvvec

if TYPE_CHECKING:
    from pathlib import Path


def test_pyvista_registries_and_api_surface() -> None:
    """Verify vector_graphics registries are populated and global mode helpers do not exist."""
    pvvec.register()

    comp_names = [r.name for r in pv.registered_plotter_components()]
    assert "vector_graphics" in comp_names
    assert "enable_vector_graphics" in comp_names
    assert "disable_vector_graphics" in comp_names
    assert "vector" not in comp_names

    acc_names = [r.name for r in pv.registered_accessors()]
    assert "vector_graphics" in acc_names
    assert "vector" not in acc_names

    theme_names = [r.name for r in pv.registered_themes()]
    assert "vector_graphics" in theme_names
    assert "vector_graphics_paper" in theme_names

    jb_names = [r.name for r in pv.registered_jupyter_backends()]
    assert "vector_graphics" in jb_names

    writer_exts = [r.extension for r in pv.registered_writers()]
    assert ".svg" in writer_exts
    assert ".pdf" in writer_exts

    # Global/context-manager mode helpers were intentionally omitted
    for removed in ("enable_vector_mode", "disable_vector_mode", "vector_mode", "is_vector_mode_enabled"):
        assert not hasattr(pvvec, removed)


def test_mesh_plot_enable_vector_graphics() -> None:
    """Verify mesh.plot(enable_vector_graphics=True, vector_graphics_options={...})."""
    pvvec.register()
    sphere = pv.Sphere(theta_resolution=24, phi_resolution=24)
    sphere.point_data["z"] = sphere.points[:, 2]

    sig = inspect.signature(sphere.plot)
    assert "enable_vector_graphics" in sig.parameters
    assert "vector_graphics_options" in sig.parameters

    prior_style = pv.global_theme.interactor_style

    img_gl = sphere.plot(
        off_screen=True,
        window_size=[320, 240],
        scalars="z",
        cmap="viridis",
        return_img=True,
        enable_vector_graphics=False,
    )
    img_vg = sphere.plot(
        off_screen=True,
        window_size=[320, 240],
        scalars="z",
        cmap="viridis",
        return_img=True,
        enable_vector_graphics=True,
        vector_graphics_options={"preset": "paper", "n_bands": 9},
    )
    assert isinstance(img_gl, np.ndarray)
    assert isinstance(img_vg, np.ndarray)
    assert img_vg.shape[:2] == (240, 320)
    assert not np.array_equal(img_gl, img_vg)
    # Global theme is untouched
    assert pv.global_theme.interactor_style == prior_style

    # MultiBlock.plot and pv.plot also accept enable_vector_graphics
    mb = pv.MultiBlock([sphere])
    img_mb = mb.plot(
        off_screen=True,
        window_size=[280, 210],
        return_img=True,
        enable_vector_graphics=True,
        vector_graphics_options={"n_bands": 6},
    )
    assert isinstance(img_mb, np.ndarray)
    assert img_mb.shape[:2] == (210, 280)

    with pytest.raises(TypeError, match="vector_graphics_options must be a mapping"):
        sphere.plot(
            off_screen=True,
            enable_vector_graphics=True,
            vector_graphics_options=["not", "a", "dict"],  # type: ignore[arg-type]
        )


def test_dataset_accessor_and_writer_dispatch(tmp_path: Path) -> None:
    """Verify dataset.vector_graphics accessor and DataObject.save('.pdf'/'.svg') dispatch."""
    pvvec.register()
    sphere = pv.Sphere(theta_resolution=24, phi_resolution=24)
    sphere.point_data["z"] = sphere.points[:, 2]

    graphic = sphere.vector_graphics.render(preset="paper", n_bands=9, cmap="plasma")
    assert graphic.summary.n_bands == 9
    assert graphic.summary.n_shade_rings > 0
    rgba = graphic.to_rgba(240, 180)
    assert rgba.shape == (180, 240, 4)

    svg_p = sphere.vector_graphics.save_svg(tmp_path / "acc.svg", n_bands=8)
    pdf_p = sphere.vector_graphics.save_pdf(tmp_path / "acc.pdf", n_bands=8)
    assert svg_p.read_text(encoding="utf-8").startswith("<?xml")
    assert pdf_p.read_bytes().startswith(b"%PDF-1.4")

    fig, ax = plt.subplots(figsize=(3.0, 2.4))
    sphere.vector_graphics.to_axes(ax, n_bands=7)
    plt.close(fig)

    # Registered pyvista.writers dispatch via DataObject.save
    w_svg = tmp_path / "direct_writer.svg"
    w_pdf = tmp_path / "direct_writer.pdf"
    sphere.save(str(w_svg), cmap="viridis", n_bands=7)
    sphere.save(str(w_pdf), cmap="viridis", n_bands=7)
    assert w_svg.stat().st_size > 500
    assert w_pdf.read_bytes().startswith(b"%PDF-1.4")

    # Accessor plot helper delegates to pv.plot(..., enable_vector_graphics=True)
    img = sphere.vector_graphics.plot(
        off_screen=True,
        window_size=[320, 240],
        cmap="viridis",
        return_img=True,
        vector_graphics_options={"n_bands": 8},
    )
    assert isinstance(img, np.ndarray)
    assert img.shape[:2] == (240, 320)


def test_plotter_enable_disable_vector_graphics_and_export(tmp_path: Path) -> None:
    """Verify pl.enable_vector_graphics, pl.disable_vector_graphics, orbiting, and export."""
    pvvec.register()
    mesh = pv.ParametricTorus()
    mesh.point_data["height"] = mesh.points[:, 2] + 0.3 * mesh.points[:, 0]

    pl = pv.Plotter(off_screen=True, window_size=(360, 270))
    assert not pl.vector_graphics.enabled
    pl.add_mesh(mesh, scalars="height", cmap="turbo", scalar_bar_args={"title": "h"})
    pl.view_isometric()

    pl.enable_vector_graphics(preset="paper", n_bands=10)
    assert pl.vector_graphics.enabled

    shot_iso = pl.screenshot(return_img=True).copy()
    assert shot_iso.shape == (270, 360, 3)
    assert pl.vector_graphics.last_graphic is not None

    # Simulate interactive drag progressive grid -> release full-fidelity snap
    pl.vector_graphics._on_interaction_start()  # noqa: SLF001
    pl.camera.azimuth = 50.0
    pl.render()
    pl.vector_graphics._on_interaction_end()  # noqa: SLF001
    shot_orbited = pl.screenshot(return_img=True).copy()
    assert not np.array_equal(shot_iso, shot_orbited)

    # Live parameter update (band count + shading toggle)
    pl.vector_graphics.configure(n_bands=6, shade_bands=False)
    shot_flat6 = pl.screenshot(return_img=True).copy()
    assert not np.array_equal(shot_orbited, shot_flat6)

    # Toggle A/B visibility vs underlying OpenGL
    assert pl.vector_graphics.toggle() is False
    shot_gl = pl.screenshot(return_img=True).copy()
    assert not np.array_equal(shot_flat6, shot_gl)
    assert pl.vector_graphics.toggle() is True

    # WYSIWYG vector export & Jupyter backend from live Plotter
    out_pdf = pl.vector_graphics.save_pdf(tmp_path / "live_view.pdf")
    out_svg = pl.vector_graphics.save_svg(tmp_path / "live_view.svg")
    assert out_pdf.read_bytes().startswith(b"%PDF-1.4")
    assert "<svg" in out_svg.read_text(encoding="utf-8")

    fig, ax = plt.subplots(figsize=(3.0, 2.4))
    pl.vector_graphics.to_axes(ax)
    plt.close(fig)

    jb_svg = pvvec._plugin.show_vector_graphics_jupyter(pl)._repr_svg_()  # noqa: SLF001
    assert "<svg" in jb_svg

    # Explicit disable restores OpenGL view
    pl.disable_vector_graphics()
    assert not pl.vector_graphics.enabled
    shot_disabled = pl.screenshot(return_img=True).copy()
    assert np.array_equal(shot_gl, shot_disabled)

    pl.deep_clean()
    pl.close()


def test_per_plotter_themes_multi_actor_and_lifecycle(tmp_path: Path) -> None:
    """Verify per-Plotter themes, multi-actor transforms, empty plotters, and unregister."""
    pvvec.register()

    # Per-plotter theme activates vector_graphics_style without mutating global_theme
    paper_theme: str | pvvec.VectorGraphicsPaperTheme = (
        "vector_graphics_paper" if pv.version_info >= (0, 49) else pvvec.VectorGraphicsPaperTheme()
    )
    pl_paper = pv.Plotter(off_screen=True, window_size=(260, 200), theme=paper_theme)
    assert pl_paper.vector_graphics.enabled
    assert pl_paper.vector_graphics.options.get("font_family") == "serif"
    pl_paper.add_mesh(pv.Sphere())
    assert pl_paper.screenshot(return_img=True).shape == (200, 260, 3)
    pl_paper.close()

    # Empty plotter with enable_vector_graphics does not raise on render/screenshot
    pl_empty = pv.Plotter(off_screen=True, window_size=(240, 180))
    pl_empty.enable_vector_graphics(preset="cad")
    shot_empty = pl_empty.screenshot(return_img=True)
    assert shot_empty.shape == (180, 240, 3)
    pl_empty.close()

    # Multi-actor scene with user_matrix + solid-color fallback + window resize
    pl = pv.Plotter(off_screen=True, window_size=(300, 220))
    s1 = pv.Sphere(radius=0.5)
    s2 = pv.Cube()
    a1 = pl.add_mesh(s1, color="steelblue", show_edges=True)
    a2 = pl.add_mesh(s2, color="coral")
    mat = np.eye(4)
    mat[0, 3] = 1.6
    a2.user_matrix = mat
    assert a1 is not None

    pl.enable_vector_graphics(preset="cad", n_bands=8)
    assert pl.vector_graphics.enabled
    assert pl.vector_graphics.visible
    assert pl.vector_graphics.options["n_bands"] == 8
    s_cad = pl.screenshot(return_img=True).copy()
    assert s_cad.shape == (220, 300, 3)

    pl.window_size = (340, 240)
    pl.vector_graphics.configure(preset="flat", font_family="mono")
    s_resized = pl.screenshot(return_img=True).copy()
    assert s_resized.shape == (240, 340, 3)

    g_pres = pvvec.render(s1, preset="presentation", n_bands=6, font_family="serif")
    assert g_pres.summary.n_bands == 6
    assert (tmp_path / "slide.svg") == pl.vector_graphics.save(tmp_path / "slide.svg")
    pl.close()

    # unregister / register round-trip cleanly restores DataSet.plot and re-installs
    pvvec.unregister()
    assert "enable_vector_graphics" not in inspect.signature(pv.DataSet.plot).parameters
    pvvec.register()
    assert "enable_vector_graphics" in inspect.signature(pv.DataSet.plot).parameters
