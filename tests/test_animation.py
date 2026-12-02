"""Tests for pure-SMIL animated SVG mode shapes and multi-frame transient exports."""

from __future__ import annotations

from typing import TYPE_CHECKING
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import pyvista as pv
from pyvista import examples

import pyvista_vector as pvvec

if TYPE_CHECKING:
    from pathlib import Path


def test_animate_mode_shape_deduplication_and_pure_smil_structure(tmp_path: Path) -> None:
    """Verify harmonic symmetry deduplication, pure inline SMIL syntax, and zero JS/CSS/rasters."""
    beam = examples.load_hexbeam()
    pts = beam.points
    span = (pts[:, 2] - pts[:, 2].min()) / np.ptp(pts[:, 2])
    mode_vec = np.column_stack([span**2, 0.35 * (span**1.5), np.zeros(len(pts))])
    beam.point_data["Mode1"] = mode_vec

    anim = pvvec.animate_mode_shape(
        beam,
        "Mode1",
        modulate_scalars="signed",
        n_frames=16,
        duration=1.8,
        cmap="turbo",
        n_bands=9,
        title="Cantilever Hex Beam Mode 1 & <Test>",
        scalar_bar_title="u / u_max",
        frequency_hz=412.0,
        compact=True,
    )

    # 16 smooth playback frames use only 2*4 + 1 = 9 unique geometry states
    assert anim.n_playback_frames == 16
    assert anim.n_unique_states == 9
    assert anim.duration_s == pytest.approx(1.8)
    assert anim.size_bytes == len(anim.to_svg().encode("utf-8"))
    assert 0.0 < anim.size_kb < 90.0
    assert anim._repr_svg_() == anim.to_svg()
    assert "<svg " in anim._repr_html_()
    assert "<?xml" not in anim._repr_html_()
    assert "<?xml" not in repr(anim)

    svg_text = anim.to_svg()
    assert "<animate " in svg_text
    assert 'calcMode="discrete"' in svg_text
    assert "<script" not in svg_text.lower()
    assert "@keyframes" not in svg_text.lower()
    assert "<image" not in svg_text.lower()
    assert "xlink:href" not in svg_text.lower()
    assert "PURE-SMIL VECTOR" in svg_text
    assert "412Hz" in svg_text

    # Parse XML and validate monotonic keyTimes="0;...;1" on every <animate> element
    root = ET.fromstring(svg_text)  # noqa: S314
    ns = "{http://www.w3.org/2000/svg}"
    anim_nodes = list(root.iter(f"{ns}animate"))
    assert len(anim_nodes) >= 9
    for node in anim_nodes:
        kt_attr = node.attrib.get("keyTimes")
        if kt_attr is not None:
            kts = [float(x) for x in kt_attr.split(";")]
            assert kts[0] == pytest.approx(0.0)
            assert kts[-1] == pytest.approx(1.0)
            assert all(kts[i] <= kts[i + 1] for i in range(len(kts) - 1))

    out_path = anim.save(tmp_path / "beam_mode.svg")
    assert out_path.exists()
    assert out_path.read_text(encoding="utf-8") == svg_text

    with pytest.raises(ValueError, match=r"only writes '\.svg'"):
        anim.save(tmp_path / "beam_mode.pdf")


def test_animate_mode_shape_variants_and_accessor(tmp_path: Path) -> None:
    """Verify modulate_scalars modes, ndarray inputs, scientific colorbar ticks, and dataset accessor."""
    pvvec.register()
    cyl = pv.Cylinder(direction=(0, 0, 1), height=2.0, radius=0.3, resolution=24).triangulate()
    pts = cyl.points
    z_norm = (pts[:, 2] - pts[:, 2].min()) / np.ptp(pts[:, 2])
    mode_arr = np.column_stack([0.2 * (z_norm**2), np.zeros(len(pts)), np.zeros(len(pts))])
    # Large scalar range exercises scientific notation exponent header in _render_static_colorbar
    stress_pa = (z_norm**1.5) * 2.5e7

    anim_mag = pvvec.animate_mode_shape(
        cyl,
        mode_arr,
        scalars=stress_pa,
        modulate_scalars="magnitude",
        n_frames=8,
        camera_position=(1.1, -0.9, 0.7),
        compact=False,
        background=(248, 250, 252, 220),
    )
    assert anim_mag.n_playback_frames == 8
    assert anim_mag.n_unique_states == 5
    assert "\u00d710" in anim_mag.to_svg()

    anim_static = cyl.vector_graphics.animate_mode(
        mode_arr,
        modulate_scalars="static",
        n_frames=8,
        camera_position=[(3.0, 3.0, 2.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)],
        show_phase_hud=False,
        draw_scalar_bar=False,
    )
    assert anim_static.n_unique_states == 5
    assert "pvvec-smil-hud" not in anim_static.to_svg()
    assert "pvvec-anim-cbar" not in anim_static.to_svg()

    saved = cyl.vector_graphics.save_mode_animation(tmp_path / "cyl_mode.svg", mode_arr, n_frames=8)
    assert saved.exists()

    saved2 = pvvec.save_mode_animation(cyl, tmp_path / "cyl_mode2.svg", mode_arr, n_frames=8)
    assert saved2.exists()


def test_render_animated_svg_sequences_and_errors(tmp_path: Path) -> None:
    """Verify general multi-frame dataset / VectorGraphic sequences, masks, cameras, and validation."""
    s0 = pv.Sphere(theta_resolution=18, phi_resolution=18)
    s0.point_data["val"] = s0.points[:, 2]
    mask = s0.cell_centers().points[:, 0] > -0.15

    s1 = s0.copy(deep=True)
    s1.points = s0.points * 1.08
    s1.point_data["val"] = s0.points[:, 2] * 1.2

    # Custom ping-pong schedule + subtitle HUD + cell mask
    cam = pv.Camera()
    cam.position = (2.5, 2.5, 2.0)
    cam.focal_point = (0.0, 0.0, 0.0)
    cam.up = (0.0, 0.0, 1.0)
    cam.parallel_projection = True
    cam.parallel_scale = 0.8

    anim_ds = pvvec.render_animated_svg(
        [s0, s1],
        frame_schedule=[0, 1, 0],
        duration=1.2,
        scalars="val",
        mask=mask,
        camera_position=cam,
        subtitle="Transient step 0..2",
    )
    assert anim_ds.n_playback_frames == 3
    assert anim_ds.n_unique_states == 2
    assert "Transient step 0..2" in anim_ds.to_svg()
    assert "#e2e5ea" in anim_ds.to_svg()  # inactive mask fill

    # Pre-rendered VectorGraphic sequence
    g0 = pvvec.render(s0, scalars="val", n_bands=7)
    g1 = pvvec.render(s1, scalars="val", n_bands=7)
    out = pvvec.save_animated_svg([g0, g1], tmp_path / "vg_seq.svg", duration=1.0, show_phase_hud=False)
    assert out.exists()
    ET.fromstring(out.read_text(encoding="utf-8"))  # noqa: S314

    # Validation errors
    with pytest.raises(ValueError, match="at least one"):
        pvvec.render_animated_svg([])
    with pytest.raises(ValueError, match="duration must be positive"):
        pvvec.render_animated_svg([s0], duration=0.0)
    with pytest.raises(ValueError, match="frame_schedule"):
        pvvec.render_animated_svg([s0], frame_schedule=[2])
    with pytest.raises(ValueError, match="unknown preset"):
        pvvec.render_animated_svg([s0], preset="invalid")
    with pytest.raises(ValueError, match="unknown camera preset"):
        pvvec.render_animated_svg([s0], camera_position="bad_preset")
    with pytest.raises(ValueError, match="invalid camera_position"):
        pvvec.render_animated_svg([s0], camera_position=[1.0, 2.0])
    with pytest.raises(TypeError, match=r"expects a pyvista\.DataSet"):
        pvvec.animate_mode_shape("not_a_mesh", np.zeros((3, 3)))
    with pytest.raises(KeyError, match="not found"):
        pvvec.animate_mode_shape(s0, "missing_mode")
    with pytest.raises(ValueError, match="must have shape"):
        pvvec.animate_mode_shape(s0, np.zeros((3, 2)))
    with pytest.raises(ValueError, match="modulate_scalars"):
        pvvec.animate_mode_shape(s0, np.zeros((s0.n_points, 3)), modulate_scalars="bad")
