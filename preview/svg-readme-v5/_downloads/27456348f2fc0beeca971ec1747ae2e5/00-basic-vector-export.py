"""
Basic Pure-Vector SVG & PDF Export
----------------------------------

Export 3D PyVista structural FEA and surface meshes to compact, standalone
pure-vector ``.svg`` and ``.pdf`` files using :func:`pyvista_vector.render`.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
from pyvista import examples

import pyvista_vector as pvvec

###############################################################################
# Load the 117,292-element 3D aerospace bracket finite-element mesh and render
# a 12-band pure-vector von Mises stress contour plot directly from the
# zero-dependency C++17 core:

bracket = examples.download_aero_bracket()
bracket.point_data["Stress (MPa)"] = bracket.point_data["von Mises stress"] * 1e-6

graphic = pvvec.render(
    bracket,
    preset="paper",
    scalars="Stress (MPa)",
    cmap="turbo",
    n_bands=12,
    camera_position="iso",
    title="Aerospace Bracket FEA (von Mises Stress)",
    scalar_bar_title="MPa",
)
print(graphic.summary)

###############################################################################
# Save both ``.svg`` and ``.pdf`` vector files without Matplotlib or GL2PS:

with tempfile.TemporaryDirectory() as tmp:
    svg_path = graphic.save(Path(tmp) / "aero_bracket_stress.svg")
    pdf_path = graphic.save(Path(tmp) / "aero_bracket_stress.pdf")
    print(f"SVG size: {svg_path.stat().st_size / 1024:.1f} KB")
    print(f"PDF size: {pdf_path.stat().st_size / 1024:.1f} KB")

###############################################################################
# Preview the exact standalone vector composition via ``graphic.to_rgba()``
# (or inline in Jupyter via ``graphic._repr_svg_()``):

fig, ax = plt.subplots(figsize=(7.2, 5.2))
ax.imshow(graphic.to_rgba(960, 700))
ax.set_axis_off()
fig.tight_layout(pad=0.1)
plt.show()
