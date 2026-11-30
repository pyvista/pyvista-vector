"""
PyVista Example Dataset Gallery
-------------------------------

Render classic 3D terrain, structural FEA, biomedical, and geometric meshes
from ``pyvista.examples`` into crisp multi-panel vector publication figures.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from pyvista import examples

import pyvista_vector as pvvec

###############################################################################
# Combine :func:`pyvista_vector.add_to_axes` with ``pyvista.examples`` datasets
# to assemble a four-panel pure-vector figure:

datasets = [
    ("Mount St. Helens", examples.download_st_helens().warp_by_scalar(), "turbo", "iso"),
    ("Notch Stress (FEA)", examples.download_notch_stress(), "jet", "xy"),
    ("Stanford Bunny", examples.download_bunny(), "viridis", "xy"),
    ("Hex Beam Mesh", examples.load_hexbeam(), "coolwarm", "iso"),
]

fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.8))
for ax, (label, ds, cmap_name, view) in zip(axes.ravel(), datasets, strict=True):
    mappable = pvvec.add_to_axes(
        ax, ds, cmap=cmap_name, n_bands=11, camera_position=view, shade_bands=(label == "Stanford Bunny")
    )
    ax.set_title(label, fontsize=10, fontweight="bold")
    fig.colorbar(mappable, ax=ax, fraction=0.042, pad=0.02)

fig.tight_layout()
plt.show()
