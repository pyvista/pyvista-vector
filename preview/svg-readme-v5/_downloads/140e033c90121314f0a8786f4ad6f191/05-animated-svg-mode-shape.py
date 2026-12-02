"""
Animated Pure-SMIL SVG Mode Shapes
==================================

``pyvista-vector`` can export structural vibration mode shapes and transient 3D
dataset sequences to compact **pure-SMIL animated SVGs** that loop natively in
GitHub READMEs, Sphinx documentation, Jupyter notebooks, and modern web
browsers without JavaScript, CSS ``@keyframes``, or embedded bitmaps.

To keep multi-frame 3D vector animations lightweight (typically ``50-95 KB``,
well under GitHub's ~200 KB proxy ceiling), :func:`pyvista_vector.animate_mode_shape`
combines:

1. **Harmonic symmetry deduplication** (``sin(pi - theta) == sin(theta)``),
   representing ``16`` smooth oscillation frames with only ``9`` unique C++
   vector contour states.
2. **Telescoping fixed-point relative SVG paths** (``M x0 y0 l dx dy ... Z``),
   shrinking path text ~3x with zero cumulative rounding drift.
3. **Locked envelope frustum + shared static colorbar & pure-SMIL phase HUD**
   following the inline ``<animate>`` patterns of `svg-motion-cookbook
   <https://github.com/WaterTian/svg-motion-cookbook>`_.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from pyvista import examples

import pyvista_vector as pvvec

###############################################################################
# Synthesize a coupled first-flapwise-bending / first-torsion (1F/1T) vibration
# mode shape directly on the full 199,034-triangle cooled gas-turbine blade CAD
# surface mesh (producing an ~87 KB animated SVG in ~1 second):

blade = examples.download_turbine_blade()
pts = blade.points
z_min, z_ptp = float(pts[:, 2].min()), float(np.ptp(pts[:, 2]))
u_span = np.clip(((pts[:, 2] - z_min) / z_ptp - 0.30) / 0.70, 0.0, 1.0)

xy = pts[:, :2] - pts[:, :2].mean(axis=0)
_, eigvecs = np.linalg.eigh((xy.T @ xy) / len(xy))
e_thick, e_chord = eigvecs[:, 0], eigvecs[:, 1]
chord = (xy @ e_chord) / max(float(np.ptp(xy @ e_chord)), 1e-9)

bend = u_span**1.85
twist = (u_span**1.30) * chord * 1.15
disp_xy = np.outer(bend + twist, e_thick) - np.outer(0.28 * (u_span**1.5) * chord, e_chord)
disp_z = -0.10 * (u_span**2.0) * z_ptp / max(float(np.ptp(pts[:, 0])), 1.0)
mode_vec = np.column_stack([disp_xy[:, 0], disp_xy[:, 1], disp_z])

blade.point_data["Mode_1F1T"] = mode_vec
signed_defl = (bend + 0.85 * twist) / float(np.max(np.abs(bend + 0.85 * twist)))
blade.point_data["Coupled Mode"] = signed_defl
peak_scale = 0.16 * z_ptp / float(np.max(np.linalg.norm(mode_vec, axis=1)))

###############################################################################
# First, plot four discrete harmonic phase snapshots onto Matplotlib ``Axes``
# using :func:`pyvista_vector.add_to_axes`:

fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.2))
mappable = None
for ax, deg in zip(axes, (0, 45, 90, 270), strict=True):
    amp = float(np.sin(np.deg2rad(deg)))
    frame_mesh = blade.copy(deep=True)
    frame_mesh.points = blade.points + (peak_scale * amp) * mode_vec
    frame_mesh.point_data["Phase Deflection"] = amp * signed_defl
    mappable = pvvec.add_to_axes(
        ax,
        frame_mesh,
        scalars="Phase Deflection",
        cmap="turbo",
        clim=(-1.0, 1.0),
        n_bands=13,
        camera_position=(1.15, 0.95, 0.62),
    )
    ax.set_title(f"$\\varphi = {deg}^\\circ$ ({amp:+.2f})", fontsize=9.5, fontweight="bold")

if mappable is not None:
    fig.colorbar(mappable, ax=list(axes), fraction=0.018, pad=0.02, label="$u / u_0$")
plt.show()

###############################################################################
# Now generate the standalone pure-SMIL animated SVG with
# :func:`pyvista_vector.animate_mode_shape` (also available via the PyVista
# accessor ``blade.vector_graphics.animate_mode(...)``). Returning ``anim`` as
# the final expression displays the live looping vector animation directly in
# Jupyter and Sphinx-Gallery via ``_repr_svg_()`` / ``_repr_html_()``:

anim = pvvec.animate_mode_shape(
    blade,
    "Mode_1F1T",
    scalars="Coupled Mode",
    modulate_scalars="signed",
    cmap="turbo",
    n_bands=13,
    n_frames=16,
    duration=2.2,
    scale=peak_scale,
    camera_position=(1.15, 0.95, 0.62),
    width_pt=560.0,
    height_pt=395.0,
    grid_size=(460, 340),
    simplify_tol_pt=0.42,
    title="Coupled 1F/1T Mode Shape (199k Tris, Pure-SMIL Vector Animation)",
    scalar_bar_title="u / u_0",
    frequency_hz=1854.0,
    compact=True,
)
print(
    f"Animated SVG: {anim.n_playback_frames} playback frames from "
    f"{anim.n_unique_states} unique vector states ({anim.size_kb:.1f} KB)"
)
anim
