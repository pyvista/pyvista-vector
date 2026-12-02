"""
PyVista Example Dataset Gallery
-------------------------------

Render 3D aerospace structural FEA, cooled gas-turbine blades, LiDAR terrain,
and stress-concentration meshes from ``pyvista.examples`` into crisp
multi-panel vector publication figures.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from pyvista import examples

import pyvista_vector as pvvec

###############################################################################
# Prepare four representative engineering and scientific meshes from
# ``pyvista.examples`` and assemble a four-panel pure-vector figure via
# :func:`pyvista_vector.add_to_axes`:

aero = examples.download_aero_bracket()
aero.point_data["Stress (MPa)"] = aero.point_data["von Mises stress"] * 1e-6

blade = examples.download_turbine_blade()
pts = blade.points
z_span = (pts[:, 2] - pts[:, 2].min()) / np.ptp(pts[:, 2])
x_chord = (pts[:, 0] - pts[:, 0].mean()) / np.ptp(pts[:, 0])
blade.point_data["Mode Shape"] = (z_span**1.8) * (0.75 + 0.65 * np.sin(2.4 * x_chord))

datasets = [
    ("Aero Bracket FEA (117k cells)", aero, "Stress (MPa)", "turbo", "iso", True),
    ("Cooled Turbine Blade (199k tris)", blade, "Mode Shape", "jet", "iso", True),
    ("Mount St. Helens LiDAR", examples.download_st_helens().warp_by_scalar(), "Elevation", "terrain", "iso", True),
    ("FEA Notch Stress", examples.download_notch_stress(), None, "coolwarm", "xy", False),
]

fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.8))
for ax, (label, ds, scal, cmap_name, view, shade) in zip(axes.ravel(), datasets, strict=True):
    mappable = pvvec.add_to_axes(
        ax,
        ds,
        scalars=scal,
        cmap=cmap_name,
        n_bands=12,
        camera_position=view,
        shade_bands=shade,
    )
    ax.set_title(label, fontsize=10, fontweight="bold")
    fig.colorbar(mappable, ax=ax, fraction=0.042, pad=0.02)

fig.tight_layout()
plt.show()
