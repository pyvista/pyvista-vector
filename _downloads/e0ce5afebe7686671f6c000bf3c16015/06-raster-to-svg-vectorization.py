"""
Raster-to-SVG Vectorization for Simulation & CAD Screenshots
============================================================

When the original 3D mesh is unavailable—such as legacy report figures,
commercial FEA/CFD viewport captures, or shaded CAD screenshots—:func:`pyvista_vector.vectorize_image`
reconstructs compact, 100% pure-vector SVGs via two domain-specific pipelines
unified behind ``mode="auto"``:

1. **Intrinsic Colormap + Phong Lighting Unmixing** (``mode="colormap"``):
   Inverts ``c_srgb(x, y) ≈ k_d(x, y) * cmap(s(x, y)) + k_s(x, y) * 1`` in closed
   form across scientific colormaps (automatically identifying ``turbo``, ``jet``,
   ``viridis``, ``coolwarm``, etc.) to separate the continuous physical scalar
   field from 3D diffuse shadows and white specular highlights before extracting
   watertight iso-bands and translucent lighting glazes in C++17.
2. **Piecewise-Affine OKLab RAG + Shared Cubic-Bezier Gradients** (``mode="cad"``):
   De-fringes anti-aliased silhouettes, separates narrow dark CAD feature creases
   via Zhang-Suen skeletonization, merges regions on an ``OKLab`` Region
   Adjacency Graph (RAG) using ``O(1)`` affine-plane sufficient statistics, and
   emits shared watertight cubic-Bezier regions filled with native SVG 1.1
   ``<linearGradient>`` ramps.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from pyvista import examples

import pyvista_vector as pvvec

###############################################################################
# Direction 1: Unmixing & Vectorizing a Shaded 3D Simulation Screenshot
# ---------------------------------------------------------------------
# Render a standard OpenGL Phong-shaded ``jet`` screenshot into a flat RGB pixel
# array (discarding the 3D mesh) and let :func:`pyvista_vector.unmix_colormap_image`
# recover the colormap, underlying scalar field, diffuse shading, and specular
# highlights automatically:

blade = examples.download_turbine_blade().extract_surface(algorithm="dataset_surface")
pts = blade.points
span = (pts[:, 2] - pts[:, 2].min()) / np.ptp(pts[:, 2])
chord = (pts[:, 0] - pts[:, 0].min()) / np.ptp(pts[:, 0])
blade["Mach"] = 0.35 + 0.85 * span * (0.55 + 0.45 * np.sin(np.pi * chord))

pl = pv.Plotter(off_screen=True, window_size=(620, 500))
pl.set_background("#f8fafc")
pl.add_mesh(
    blade,
    scalars="Mach",
    cmap="jet",
    smooth_shading=True,
    specular=0.42,
    specular_power=32,
    show_scalar_bar=False,
)
pl.view_isometric()
pl.camera.azimuth = -35
pl.camera.elevation = 18
pl.camera.zoom(1.38)
sim_rgb = np.asarray(pl.screenshot(return_img=True))
pv.close_all()

unmix = pvvec.unmix_colormap_image(sim_rgb, cmap="auto")
fg = unmix.alpha >= 0.5  # noqa: PLR2004

fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.4))
axes[0].imshow(sim_rgb)
axes[0].set_title("Input Raster PNG")
axes[1].imshow(np.where(fg, unmix.scalar, np.nan), cmap=unmix.cmap_name, vmin=0.0, vmax=1.0)
axes[1].set_title(f"Unmixed Scalar ({unmix.cmap_name!r})")
axes[2].imshow(np.where(fg, unmix.diffuse, np.nan), cmap="gray", vmin=0.15, vmax=1.10)
axes[2].set_title("Diffuse Shading $k_d(x, y)$")
axes[3].imshow(np.where(fg, unmix.specular, np.nan), cmap="magma", vmin=0.0, vmax=0.45)
axes[3].set_title("Specular Glaze $k_s(x, y)$")
for ax in axes:
    ax.axis("off")
fig.tight_layout()

###############################################################################
# Vectorizing the flat ``sim_rgb`` pixel array with ``mode="auto"`` automatically
# selects ``mode="colormap"`` and ``cmap="jet"``, emitting a standalone pure-vector
# SVG with smooth cubic-Bezier iso-bands and separated translucent 3D lighting glazes:

vec_sim = pvvec.vectorize_image(sim_rgb, mode="auto", n_bands=16)
print(
    f"Simulation SVG: mode={vec_sim.mode_used!r}, cmap={vec_sim.detected_cmap!r}, "
    f"regions={vec_sim.n_regions}, size={vec_sim.size_kb:.1f} KB"
)
vec_sim

###############################################################################
# Direction 2: Multi-Part Shaded CAD Assembly -> ``<linearGradient>`` SVG
# -----------------------------------------------------------------------
# Capture an OpenGL Phong-shaded multi-part mechanical bearing assembly with
# anodized aluminum, brass, brushed steel, and dark feature edges, then pass the
# flat raster screenshot to :func:`pyvista_vector.vectorize_image`:

pl_cad = pv.Plotter(off_screen=True, window_size=(640, 460))
pl_cad.set_background("#f8fafc")

flange = pv.Cylinder(center=(0, 0, 0), direction=(0, 0, 1), radius=2.1, height=0.48, resolution=96).triangulate()
boss = pv.Cylinder(center=(0, 0, 0.48), direction=(0, 0, 1), radius=1.22, height=0.82, resolution=96).triangulate()
base_plate = pv.Box(bounds=(-2.35, 2.35, -2.25, -1.35, -0.32, 0.24)).triangulate()
for part in (flange, boss, base_plate):
    pl_cad.add_mesh(
        part.compute_normals(auto_orient_normals=True, split_vertices=True, feature_angle=35.0),
        color="#2563eb",
        smooth_shading=True,
        specular=0.38,
        specular_power=26,
    )
    pl_cad.add_mesh(part.extract_feature_edges(feature_angle=35.0), color="#0f172a", line_width=1.5)

collar = pv.Cylinder(center=(0, 0, 0.98), direction=(0, 0, 1), radius=0.88, height=0.28, resolution=96).triangulate()
pl_cad.add_mesh(
    collar.compute_normals(auto_orient_normals=True, split_vertices=True, feature_angle=35.0),
    color="#d97706",
    smooth_shading=True,
    specular=0.52,
)
pl_cad.add_mesh(collar.extract_feature_edges(feature_angle=35.0), color="#1e293b", line_width=1.4)

shaft = pv.Cylinder(center=(0, 0, 1.45), direction=(0, 0, 1), radius=0.54, height=1.35, resolution=96).triangulate()
pl_cad.add_mesh(
    shaft.compute_normals(auto_orient_normals=True, split_vertices=True, feature_angle=35.0),
    color="#cbd5e1",
    smooth_shading=True,
    specular=0.60,
)
pl_cad.add_mesh(shaft.extract_feature_edges(feature_angle=35.0), color="#1e293b", line_width=1.4)

for k in range(6):
    ang = math.radians(30.0 + 60.0 * k)
    bolt = pv.Cylinder(
        center=(1.68 * math.cos(ang), 1.68 * math.sin(ang), 0.34),
        direction=(0, 0, 1),
        radius=0.19,
        height=0.22,
        resolution=24,
    ).triangulate()
    pl_cad.add_mesh(bolt, color="#334155", smooth_shading=True, specular=0.35)

pl_cad.view_isometric()
pl_cad.camera.azimuth = 32
pl_cad.camera.elevation = 24
pl_cad.camera.zoom(1.30)
cad_rgb = np.asarray(pl_cad.screenshot(return_img=True))
pv.close_all()

vec_cad = pvvec.vectorize_image(cad_rgb, mode="auto")
print(f"CAD Assembly SVG: mode={vec_cad.mode_used!r}, regions={vec_cad.n_regions}, size={vec_cad.size_kb:.1f} KB")
vec_cad
