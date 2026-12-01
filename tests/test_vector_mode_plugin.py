"""Tests for PyVista registry integration and real-time vectorized plotter mode."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

import pyvista_vector as pvvec

if TYPE_CHECKING:
    from pathlib import Path


def test_pyvista_registries_populated() -> None:
    """Verify every PyVista 0.48+ registry entry is populated after register()."""
    pvvec.register()

    comp_names = [r.name for r in pv.registered_plotter_components()]
    assert "vector" in comp_names

    acc_names = [r.name for r in pv.registered_accessors()]
    assert "vector" in acc_names

    theme_names = [r.name for r in pv.registered_themes()]
    assert "vector" in theme_names
    assert "vector_paper" in theme_names

    jb_names = [r.name for r in pv.registered_jupyter_backends()]
    assert "vector" in jb_names

    writer_exts = [r.extension for r in pv.registered_writers()]
    assert ".svg" in writer_exts
    assert ".pdf" in writer_exts


def test_dataset_accessor_and_writer_dispatch(tmp_path: Path) -> None:
    """Verify dataset.vector accessor and DataObject.save('.pdf'/'.svg') dispatch."""
    pvvec.register()
    sphere = pv.Sphere(theta_resolution=24, phi_resolution=24)
    sphere.point_data["z"] = sphere.points[:, 2]

    # Dataset accessor methods
    graphic = sphere.vector.render(preset="paper", n_bands=9, cmap="plasma")
    assert graphic.summary.n_bands == 9
    assert graphic.summary.n_shade_rings > 0
    rgba = graphic.to_rgba(240, 180)
    assert rgba.shape == (180, 240, 4)

    svg_p = sphere.vector.save_svg(tmp_path / "acc.svg", n_bands=8)
    pdf_p = sphere.vector.save_pdf(tmp_path / "acc.pdf", n_bands=8)
    assert svg_p.read_text(encoding="utf-8").startswith("<?xml")
    assert pdf_p.read_bytes().startswith(b"%PDF-1.4")

    fig, ax = plt.subplots(figsize=(3.0, 2.4))
    sphere.vector.to_axes(ax, n_bands=7)
    plt.close(fig)

    # Registered pyvista.writers dispatch via DataObject.save
    w_svg = tmp_path / "direct_writer.svg"
    w_pdf = tmp_path / "direct_writer.pdf"
    sphere.save(str(w_svg), cmap="viridis", n_bands=7)
    sphere.save(str(w_pdf), cmap="viridis", n_bands=7)
    assert w_svg.stat().st_size > 500
    assert w_pdf.read_bytes().startswith(b"%PDF-1.4")

    # Accessor one-call live vectorized plot
    img = sphere.vector.plot(
        off_screen=True,
        window_size=(320, 240),
        cmap="viridis",
        vector_options={"n_bands": 8},
        show_kwargs={"return_img": True},
    )
    assert isinstance(img, np.ndarray)
    assert img.shape[:2] == (240, 320)


def test_live_vector_mode_and_plotter_component(tmp_path: Path) -> None:
    """Verify global vector_mode, live Plotter orbiting, toggling, and export."""
    mesh = pv.ParametricTorus()
    mesh.point_data["height"] = mesh.points[:, 2] + 0.3 * mesh.points[:, 0]

    assert not pvvec.is_vector_mode_enabled()

    with pvvec.vector_mode(theme="vector_paper", n_bands=10):
        assert pvvec.is_vector_mode_enabled()

        # Any Plotter opened inside vector_mode automatically activates pl.vector!
        pl = pv.Plotter(off_screen=True, window_size=(360, 270))
        assert pl.vector.enabled
        pl.add_mesh(mesh, scalars="height", cmap="turbo", scalar_bar_args={"title": "h"})
        pl.view_isometric()

        shot_iso = pl.screenshot(return_img=True).copy()
        assert shot_iso.shape == (270, 360, 3)
        assert pl.vector.last_graphic is not None

        # Simulate interactive drag level-of-detail -> release crisp snap
        pl.vector._on_interaction_start()  # noqa: SLF001
        pl.camera.azimuth = 50.0
        pl.render()
        pl.vector._on_interaction_end()  # noqa: SLF001
        shot_orbited = pl.screenshot(return_img=True).copy()
        assert not np.array_equal(shot_iso, shot_orbited)

        # Live parameter update (band count + shading toggle)
        pl.vector.configure(n_bands=6, shade_bands=False)
        shot_flat6 = pl.screenshot(return_img=True).copy()
        assert not np.array_equal(shot_orbited, shot_flat6)

        # Toggle A/B visibility vs underlying OpenGL
        assert pl.vector.toggle() is False
        shot_gl = pl.screenshot(return_img=True).copy()
        assert not np.array_equal(shot_flat6, shot_gl)
        assert pl.vector.toggle() is True

        # WYSIWYG vector export & Jupyter backend from live Plotter
        out_pdf = pl.vector.save_pdf(tmp_path / "live_view.pdf")
        out_svg = pl.vector.save_svg(tmp_path / "live_view.svg")
        assert out_pdf.read_bytes().startswith(b"%PDF-1.4")
        assert "<svg" in out_svg.read_text(encoding="utf-8")

        fig, ax = plt.subplots(figsize=(3.0, 2.4))
        pl.vector.to_axes(ax)
        plt.close(fig)

        jb_svg = pvvec._plugin.show_vector_jupyter(pl)._repr_svg_()  # noqa: SLF001
        assert "<svg" in jb_svg

        pl.deep_clean()
        pl.close()

    assert not pvvec.is_vector_mode_enabled()


def test_multi_actor_transforms_presets_and_lifecycle(tmp_path: Path) -> None:
    """Verify multi-actor merging, user_matrix, solid actors, empty plotters, presets, and unregister."""
    # Empty plotter with vector enabled does not raise on render/screenshot
    pl_empty = pv.Plotter(off_screen=True, window_size=(240, 180))
    pl_empty.vector.enable(preset="cad")
    shot_empty = pl_empty.screenshot(return_img=True)
    assert shot_empty.shape == (180, 240, 3)
    pl_empty.close()

    # Multi-actor scene with user_matrix + solid-color fallback + window resize + disable()
    pl = pv.Plotter(off_screen=True, window_size=(300, 220))
    s1 = pv.Sphere(radius=0.5)
    s2 = pv.Cube()
    a1 = pl.add_mesh(s1, color="steelblue", show_edges=True)
    a2 = pl.add_mesh(s2, color="coral")
    mat = np.eye(4)
    mat[0, 3] = 1.6
    a2.user_matrix = mat
    assert a1 is not None

    pl.vector.enable(preset="cad", n_bands=8)
    assert pl.vector.enabled
    assert pl.vector.visible
    assert pl.vector.options["n_bands"] == 8
    s_cad = pl.screenshot(return_img=True).copy()
    assert s_cad.shape == (220, 300, 3)

    # Resize window + switch preset to flat -> presentation
    pl.window_size = (340, 240)
    pl.vector.configure(preset="flat", font_family="mono")
    s_resized = pl.screenshot(return_img=True).copy()
    assert s_resized.shape == (240, 340, 3)

    g_pres = pvvec.render(s1, preset="presentation", n_bands=6, font_family="serif")
    assert g_pres.summary.n_bands == 6
    assert (tmp_path / "slide.svg") == pl.vector.save(tmp_path / "slide.svg")

    pl.vector.disable()
    assert not pl.vector.enabled
    pl.close()

    # Global enable/disable + unregister/register round-trip
    pvvec.enable_vector_mode(theme="vector", n_bands=9)
    assert pvvec.is_vector_mode_enabled()
    pvvec.unregister()
    assert not pvvec.is_vector_mode_enabled()
    pvvec.register()
