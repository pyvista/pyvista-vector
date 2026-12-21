"""Unit tests for dataset adapters, colormaps, SVG/PDF serialization, and Matplotlib."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import pyvista as pv

import pyvista_vector as pvvec
from pyvista_vector.datasets import extract_plotter_scene
from pyvista_vector.render import render_prepared_surface


def test_polydata_svg_and_pdf_structure(tmp_path: Path) -> None:
    """SVG parses as valid XML with <clipPath> and O(n_bands) paths; PDF 1.4 has valid xref."""
    mesh = pv.ParametricTorus(u_res=48, v_res=24)
    mesh.point_data["wave"] = np.sin(2.0 * mesh.points[:, 0]) + mesh.points[:, 2]

    graphic = pvvec.render(
        mesh,
        scalars="wave",
        cmap="turbo",
        n_bands=11,
        title="Torus Wave",
        scalar_bar_title="Wave",
    )
    assert graphic.summary.n_bands == 11
    assert graphic.summary.n_silhouette_rings >= 2  # outer boundary + central hole
    assert graphic.summary.n_iso_rings >= 5

    svg_str = graphic._repr_svg_()
    root = ET.fromstring(svg_str)  # noqa: S314
    assert root.tag.endswith("svg")
    # Number of paths inside #pvvec-contours is bounded by n_bands + n_shade_bands + 1 isoline path.
    ns = {"svg": "http://www.w3.org/2000/svg"}
    contour_group = root.find(".//svg:g[@id='pvvec-contours']", ns)
    assert contour_group is not None
    paths = contour_group.findall("svg:path", ns)
    assert 2 <= len(paths) <= 11 + graphic.summary.n_shade_bands + 1

    svg_file = pvvec.save_vector(mesh, tmp_path / "torus.svg", scalars="wave", cmap="jet", n_bands=9)
    pdf_file = pvvec.save_vector(mesh, tmp_path / "torus.pdf", scalars="wave", cmap="jet", n_bands=9)
    assert svg_file.stat().st_size > 1000
    pdf_raw = pdf_file.read_bytes()
    assert pdf_raw.startswith(b"%PDF-1.4\n")
    assert b"W* n" in pdf_raw
    assert b"xref\n" in pdf_raw
    assert pdf_raw.endswith(b"%%EOF\n")

    with pytest.raises(ValueError, match="unsupported output extension"):
        graphic.save(tmp_path / "torus.png")


def test_unstructured_imagedata_multiblock_and_vectors() -> None:
    """Volumetric grids, MultiBlocks, cell scalars, vector norms, and masks all render cleanly."""
    # ImageData + cell scalars
    grid = pv.ImageData(dimensions=(12, 10, 8))
    centers = grid.cell_centers().points
    grid.cell_data["cell_z"] = centers[:, 2]
    g_img = pvvec.render(grid, scalars="cell_z", preference="cell", cmap="plasma", n_bands=8)
    assert g_img.summary.n_visible_triangles > 0

    # UnstructuredGrid + 3-component vector array + component selection + explicit mask
    ugrid = grid.cast_to_unstructured_grid()
    vecs = np.column_stack([ugrid.points[:, 0], 2.0 * ugrid.points[:, 1], 3.0 * ugrid.points[:, 2]])
    ugrid.point_data["disp"] = vecs
    cell_mask = np.arange(ugrid.n_cells) % 2 == 0

    g_mag = pvvec.render(ugrid, scalars="disp", mask=cell_mask, cmap="coolwarm")
    g_comp = pvvec.render(ugrid, scalars="disp", component=2, clim=(-5.0, 25.0), shade_bands=True)
    assert g_mag.summary.n_inactive_rings > 0
    assert g_comp.summary.clim_min == pytest.approx(-5.0)
    assert g_comp.summary.clim_max == pytest.approx(25.0)

    # MultiBlock
    s1 = pv.Sphere(center=(-1.0, 0.0, 0.0))
    s1.point_data["elev"] = s1.points[:, 2]
    s2 = pv.Cube(center=(1.2, 0.0, 0.0))
    s2.point_data["elev"] = s2.points[:, 2]
    mb = pv.MultiBlock([s1, None, s2])
    svg_mb = pvvec.render_svg(mb, scalars="elev", draw_mesh_edges=True, background="transparent")
    assert "pvvec-wireframe" in svg_mb


def test_camera_modes_and_custom_colormaps() -> None:
    """Preset views, tuple cameras, pv.Camera, perspective, and custom palettes work."""
    cone = pv.Cone(resolution=24)
    explicit_scalars = cone.points[:, 0] + cone.points[:, 2]

    for preset in ("iso", "xy", "xz", "yz", "yx", "zx", "zy"):
        g = pvvec.render(cone, scalars=explicit_scalars, camera_position=preset, n_bands=6)
        assert g.summary.n_iso_rings > 0

    # Direction 3-vector & (eye, focal, up) tuple
    g_dir = pvvec.render(cone, scalars=explicit_scalars, camera_position=(2.0, -1.5, 1.2))
    g_tup = pvvec.render(
        cone,
        scalars=explicit_scalars,
        camera_position=((3.0, 3.0, 2.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        projection="perspective",
        fov_deg=35.0,
        cmap=["#003f5c", "#bc5090", "#ffa600"],
        n_bands=7,
    )
    assert g_dir.summary.n_bands == 12
    assert g_tup.summary.n_bands == 7

    # Matplotlib colormap object and reversed string name
    g_mpl = pvvec.render(cone, scalars=explicit_scalars, cmap=mpl.colormaps["Spectral"], n_bands=9)
    g_rev = pvvec.render(cone, scalars=explicit_scalars, cmap="coolwarm_r", n_bands=9)
    assert len(g_mpl.bands) == 9
    assert len(g_rev.bands) == 9

    # pv.Camera parallel projection
    cam = pv.Camera()
    cam.position = (2.5, 2.5, 2.0)
    cam.focal_point = (0.0, 0.0, 0.0)
    cam.up = (0.0, 0.0, 1.0)
    cam.parallel_projection = True
    cam.parallel_scale = 0.8
    pdf_bytes = pvvec.render_pdf(cone, scalars=explicit_scalars, camera_position=cam)
    assert pdf_bytes.startswith(b"%PDF-1.4\n")


def test_matplotlib_axes_integration(tmp_path: Path) -> None:
    """add_to_axes populates a Matplotlib Axes with pure-vector clipped PathPatches."""
    hills = pv.ParametricRandomHills(number_of_hills=6, u_res=36, v_res=36)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.2))
    mappable1 = pvvec.add_to_axes(ax1, hills, cmap="viridis", n_bands=10)
    g2 = pvvec.render(hills, cmap="jet", n_bands=11, camera_position="xy", draw_scalar_bar=False)
    mappable2 = pvvec.add_to_axes(ax2, g2)
    fig.colorbar(mappable1, ax=ax1, fraction=0.046)
    fig.colorbar(mappable2, ax=ax2, fraction=0.046)
    out = tmp_path / "panel.pdf"
    fig.savefig(out)
    plt.close(fig)
    assert out.stat().st_size > 2000


@pytest.mark.parametrize("ghost_first", [False, True])
@pytest.mark.parametrize("cell", [False, True])
def test_mixed_actor_layers(*, ghost_first: bool, cell: bool) -> None:
    """A solid ghost has independent paint, even when it precedes the contour."""
    pl = pv.Plotter(off_screen=True)
    try:
        selected = pv.Plane(center=(0.5, 0, 0), i_resolution=1, j_resolution=2)
        if cell:
            selected.cell_data["result"] = [-0.5, 0.5]
        else:
            selected.point_data["result"] = selected.points[:, 1]
        ghost = pv.Plane(center=(-0.5, 0, 0), i_resolution=1, j_resolution=1)
        meshes = [selected, ghost]
        if ghost_first:
            meshes.reverse()
        for mesh in meshes:
            if mesh is ghost:
                actor = pl.add_mesh(mesh, color="grey", opacity=0.18)
            else:
                pl.add_mesh(mesh, scalars="result", show_scalar_bar=False)
        pl.view_xy()
        if cell:
            pl.enable_parallel_projection()
        cache = {}
        scene = extract_plotter_scene(pl, actor_cache=cache)
        assert scene is not None
        assert len(scene.surface.triangles) == 6
        assert scene.clim == (-0.5, 0.5)
        assert scene.surface.layers[int(ghost_first)].surface.scalar_name == "result"
        values = scene.surface.tri_scalars if cell else scene.surface.point_scalars
        expected = [-0.5, -0.5, 0.5, 0.5] if cell else selected.points[:, 1]
        np.testing.assert_array_equal(values[np.isfinite(values)], expected)
        graphic = render_prepared_surface(
            scene.surface,
            camera_position=pl.camera,
            exact_frustum=True,
            grid_size=(160, 120),
            draw_scalar_bar=False,
            shade_bands=False,
        )
        svg = graphic.to_svg()
        root = ET.fromstring(svg)  # noqa: S314
        groups = root.findall("{*}g")
        assert [g.get("opacity") for g in groups] == ["0.18", "1"]
        mode = "{http://www.inkscape.org/namespaces/inkscape}groupmode"
        assert all(g.get(mode) == "layer" for g in groups)
        assert {p.get("fill") for p in groups[0].findall(".//{*}path")} >= {"#808080"}
        assert len({p.get("fill") for p in groups[1].findall(".//{*}path")}) > 2
        ids = [e.attrib["id"] for e in root.iter() if "id" in e.attrib]
        assert len(ids) == len(set(ids))
        assert "<image" not in svg
        assert b"/ca 0.18" in graphic.to_pdf()
        actor.prop.opacity = 1.0
        solid = extract_plotter_scene(pl, actor_cache=cache)
        assert solid is not None
        assert scene.scene_token != solid.scene_token
        assert solid.surface.layers[int(not ghost_first)].opacity == 1
        np.testing.assert_array_equal(scene.lut_rgba, solid.lut_rgba)
    finally:
        pl.close()


def test_offscreen_contour_leaves_ghost_without_legend() -> None:
    """Panning a selected mesh out of frame must not label the ghost with its field."""
    pl = pv.Plotter(off_screen=True)
    try:
        mesh = pv.Plane(center=(100, 0, 0))
        mesh["stress"] = mesh.points[:, 1]
        pl.add_mesh(mesh, scalars="stress")
        pl.add_mesh(pv.Plane(), color="gray", opacity=0.18)
        pl.camera_position = [(0, 0, 4), (0, 0, 0), (0, 1, 0)]
        scene = extract_plotter_scene(pl)
        assert scene is not None
        graphic = render_prepared_surface(
            scene.surface, camera_position=pl.camera, exact_frustum=True, grid_size=(160, 120)
        )
        svg = graphic.to_svg()
        assert "#808080" in svg
        assert "pvvec-scalar-bar" not in svg
    finally:
        pl.close()
