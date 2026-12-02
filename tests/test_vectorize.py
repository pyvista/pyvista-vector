"""Tests for physics- and topology-aware raster-to-SVG vectorization."""

from __future__ import annotations

from typing import TYPE_CHECKING
import xml.etree.ElementTree as ET

import matplotlib as mpl
import matplotlib.image as mpimg
import numpy as np
import pytest

import pyvista_vector as pvvec

if TYPE_CHECKING:
    from pathlib import Path


def _make_synthetic_shaded_colormap_raster(
    cmap_name: str = "turbo",
    h: int = 120,
    w: int = 150,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize an anti-aliased Phong-shaded 3D disk over a studio background."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cx, cy, rad = 0.5 * w, 0.5 * h, 0.37 * min(h, w)
    dx = (xx - cx) / rad
    dy = (yy - cy) / rad
    r2 = dx * dx + dy * dy

    # Smooth sub-pixel anti-aliased coverage across 1.5-px rim
    dist = np.sqrt(r2) * rad
    alpha = np.clip((rad + 0.75 - dist) / 1.5, 0.0, 1.0)
    inside = r2 < 1.0

    nz = np.sqrt(np.maximum(1.0 - r2, 0.0))
    # Continuous scalar field spanning [0.05, 0.95] across disk
    s_true = np.clip(0.50 + 0.34 * dx - 0.22 * dy + 0.08 * (dx * dy), 0.04, 0.96)

    # Studio key light + Phong specular highlight
    lx, ly, lz = -0.42, -0.38, 0.82
    ndotl = np.maximum(dx * lx + dy * ly + nz * lz, 0.0)
    kd_true = np.where(inside, 0.30 + 0.72 * ndotl, 1.0)
    ks_true = np.where(inside, 0.36 * (ndotl**18), 0.0)

    lut_rgb = np.asarray(mpl.colormaps[cmap_name](s_true))[..., :3]
    fg_rgb = np.clip(kd_true[..., None] * lut_rgb + ks_true[..., None], 0.0, 1.0)
    bg_rgb = np.full_like(fg_rgb, 0.97)
    comp = alpha[..., None] * fg_rgb + (1.0 - alpha[..., None]) * bg_rgb
    return (comp * 255.0).round().astype(np.uint8), s_true, inside


def _make_synthetic_cad_assembly_raster(h: int = 128, w: int = 160) -> np.ndarray:
    """Synthesize a multi-part shaded CAD assembly with linear ramps and dark feature creases."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.full((h, w, 3), 0.96, dtype=np.float64)

    # Part 1: Shaded anodized-blue rectangular base plate
    base = (yy >= 24) & (yy <= 104) & (xx >= 20) & (xx <= 140)
    shade_b = 0.58 + 0.38 * ((xx - 20.0) / 120.0) - 0.12 * ((yy - 24.0) / 80.0)
    img[base] = np.clip(shade_b[base, None] * np.array([0.16, 0.40, 0.92]), 0.0, 1.0)

    # Part 2: Brushed steel central boss cylinder
    r_boss = np.hypot(xx - 80.0, yy - 64.0)
    boss = r_boss <= 26.0
    shade_s = 0.65 + 0.25 * ((80.0 - xx) / 26.0)
    img[boss] = np.clip(shade_s[boss, None] * np.array([0.82, 0.85, 0.89]), 0.0, 1.0)

    # Part 3: Brass collar ring
    collar = (r_boss > 26.0) & (r_boss <= 36.0)
    shade_c = 0.62 + 0.32 * ((xx - 80.0) / 36.0)
    img[collar] = np.clip(shade_c[collar, None] * np.array([0.88, 0.48, 0.06]), 0.0, 1.0)

    # Crisp dark charcoal CAD feature creases (circle rim + vertical rib seam)
    rim_crease = np.abs(r_boss - 26.0) <= 0.85
    rib_crease = base & (r_boss > 38.0) & (np.abs(xx - 44.0) <= 0.8)
    img[rim_crease | rib_crease] = np.array([0.07, 0.09, 0.12])

    return (img * 255.0).round().astype(np.uint8)


def test_unmix_colormap_auto_detection_and_field_recovery() -> None:
    """Verify automatic colormap identification and scalar/lighting unmixing accuracy."""
    for target_cmap in ("turbo", "jet"):
        rgb_u8, s_true, inside = _make_synthetic_shaded_colormap_raster(target_cmap)
        unmix = pvvec.unmix_colormap_image(rgb_u8, cmap="auto")
        assert unmix.cmap_name == target_cmap
        assert unmix.residual_rmse < 0.03

        # Interior eroded away from boundary halo should correlate strongly with ground-truth scalar
        core = inside & (unmix.alpha > 0.95)
        corr = float(np.corrcoef(unmix.scalar[core].ravel(), s_true[core].ravel())[0, 1])
        assert corr > 0.96
        assert float(np.percentile(unmix.specular[core], 99)) > 0.05

    # Custom LUT array input
    custom_lut = (np.asarray(mpl.colormaps["viridis"](np.linspace(0.0, 1.0, 64))) * 255).astype(np.uint8)
    rgb_v, _, _ = _make_synthetic_shaded_colormap_raster("viridis")
    unmix_custom = pvvec.unmix_colormap_image(rgb_v, cmap=custom_lut)
    assert unmix_custom.cmap_name == "custom"
    assert unmix_custom.residual_rmse < 0.03


def test_vectorize_image_auto_dispatch_and_pure_vector_xml(tmp_path: Path) -> None:
    """Verify mode='auto' dispatches simulation plots to 'colormap' and CAD assemblies to 'cad'."""
    sim_u8, _, _ = _make_synthetic_shaded_colormap_raster("turbo")
    png_sim = tmp_path / "sim_input.png"
    mpimg.imsave(png_sim, sim_u8)

    vec_sim = pvvec.vectorize_image(
        png_sim,
        mode="auto",
        n_bands=12,
        draw_isolines=True,
        draw_creases=True,
        draw_silhouette=True,
    )
    assert vec_sim.mode_used == "colormap"
    assert vec_sim.detected_cmap == "turbo"
    assert vec_sim.width_px == 150
    assert vec_sim.height_px == 120
    assert vec_sim.n_regions >= 8
    assert vec_sim.size_bytes == len(vec_sim.to_svg().encode("utf-8"))
    assert vec_sim.size_kb > 0.5
    assert vec_sim._repr_svg_() == vec_sim.to_svg()
    assert "<svg " in vec_sim._repr_html_()
    assert "<?xml" not in vec_sim._repr_html_()
    assert "<?xml" not in repr(vec_sim)

    svg_sim = vec_sim.to_svg()
    assert "<image" not in svg_sim.lower()
    assert "clipPath" in svg_sim
    ET.fromstring(svg_sim)  # noqa: S314

    cad_u8 = _make_synthetic_cad_assembly_raster()
    vec_cad = pvvec.vectorize_image(cad_u8, mode="auto")
    assert vec_cad.mode_used == "cad"
    assert vec_cad.detected_cmap is None
    assert vec_cad.n_regions >= 3

    svg_cad = vec_cad.to_svg()
    assert "<linearGradient" in svg_cad
    assert "<image" not in svg_cad.lower()
    ET.fromstring(svg_cad)  # noqa: S314

    saved = pvvec.save_vectorized_image(cad_u8, tmp_path / "cad_out.svg", mode="cad")
    assert saved.is_file()
    assert saved.read_text(encoding="utf-8") == svg_cad


def test_vectorize_image_rgba_fullbleed_and_validation(tmp_path: Path) -> None:
    """Cover explicit RGBA alpha, grayscale, full-bleed background=False, and error paths."""
    # Grayscale 2D float image in [0..255] scale with detect_background=False
    yy, xx = np.mgrid[0:64, 0:80].astype(np.float64)
    gray_255 = 40.0 + 180.0 * (xx / 80.0)
    v_gray = pvvec.vectorize_image(
        gray_255,
        mode="cad",
        detect_background=False,
        keep_background=False,
        draw_silhouette=False,
    )
    assert v_gray.mode_used == "cad"
    assert "<rect " not in v_gray.to_svg()
    ET.fromstring(v_gray.to_svg())  # noqa: S314

    # Explicit RGBA with transparent border
    rgba = np.zeros((64, 64, 4), dtype=np.float64)
    mask = np.hypot(yy[:64, :64] - 32.0, xx[:64, :64] - 32.0) < 20.0
    rgba[mask, 0] = 0.2
    rgba[mask, 1] = 0.5
    rgba[mask, 2] = 0.9
    rgba[mask, 3] = 1.0
    v_rgba = pvvec.vectorize_image(rgba, mode="auto", cmap="coolwarm", n_bands=6)
    assert v_rgba.mode_used == "colormap"
    assert v_rgba.detected_cmap == "coolwarm"

    with pytest.raises(FileNotFoundError, match="image file not found"):
        pvvec.vectorize_image(tmp_path / "missing.png")

    with pytest.raises(TypeError, match="unsupported image input type"):
        pvvec.vectorize_image(12345)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="expected \\(H, W, 3\\) or \\(H, W, 4\\)"):
        pvvec.vectorize_image(np.zeros((16, 16, 2)))

    with pytest.raises(ValueError, match="mode must be 'auto'"):
        pvvec.vectorize_image(rgba, mode="invalid")

    with pytest.raises(ValueError, match="expects a '\\.svg' path"):
        v_rgba.save(tmp_path / "wrong.pdf")
