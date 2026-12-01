"""
Basic Pure-Vector SVG & PDF Export
----------------------------------

Export 3D PyVista structural FEA and surface meshes to compact, standalone
pure-vector ``.svg`` and ``.pdf`` files using :func:`pyvista_vector.render`.
"""

from __future__ import annotations

from pathlib import Path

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

svg_path = graphic.save(Path("aero_bracket_stress.svg"))
pdf_path = graphic.save(Path("aero_bracket_stress.pdf"))
print(f"SVG size: {svg_path.stat().st_size / 1024:.1f} KB")
print(f"PDF size: {pdf_path.stat().st_size / 1024:.1f} KB")

###############################################################################
# In Jupyter notebooks or Sphinx-Gallery, evaluating ``graphic`` renders inline
# via ``_repr_svg_()``:

graphic
